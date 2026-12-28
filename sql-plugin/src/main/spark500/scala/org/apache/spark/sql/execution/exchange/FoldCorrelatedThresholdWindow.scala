/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*** spark-rapids-shim-json-lines
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.execution.exchange

import scala.collection.mutable

import com.nvidia.spark.rapids.ParquetFooterStatsRule

import org.apache.spark.sql.catalyst.expressions.{Left => _, Right => _, _}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Average,
  Complete, Max, Min, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint,
  LogicalPlan, Project, Repartition, Window}
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types.{DateType, IntegralType}

/**
 * Fuses decorrelated scalar-threshold self-joins of the form:
 * {{{
 *   Fact (filtered by Dims)
 *   INNER JOIN (
 *     SELECT fk, expr(AVG|MIN|MAX|SUM(m)) AS thr
 *     FROM SameFact (filtered by same Dims)
 *     GROUP BY fk
 *   ) sub
 *   ON Fact.fk = sub.fk AND cmp(Fact.m, sub.thr)
 * }}}
 * into a single scan of `Fact` computing `WindowExpression` over `PARTITION BY fk`,
 * eliminating the duplicate fact scan and intermediate broadcast/shuffle join.
 */
private[sql] object FoldCorrelatedThresholdWindow extends PredicateHelper {

  private final case class DimNode(
      id: Int,
      parent: Either[Attribute, (Int, Attribute)],
      dimLr: LogicalRelation,
      dimFs: HadoopFsRelation,
      rawPk: Attribute,
      requireUnique: Boolean,
      dimPreds: Seq[Expression],
      bloomFks: Seq[Attribute] = Nil)

  private final case class FactChain(
      factLr: LogicalRelation,
      factFs: HadoopFsRelation,
      factPreds: Seq[Expression],
      dimNodes: Vector[DimNode],
      outToSource: Map[ExprId, Either[Attribute, (Int, Attribute)]],
      outToRawFact: Map[ExprId, Attribute],
      rawFactToOut: Map[ExprId, Attribute],
      preAggMeasureKind: Map[ExprId, Class[_]] = Map.empty) {

    def dimLookups: Seq[(Attribute, LogicalPlan)] = buildDimLookups(freshInstances = false)

    def freshDimLookups: Seq[(Attribute, LogicalPlan)] = buildDimLookups(freshInstances = true)

    def verifyAllUniqueRequirements(): Boolean = {
      val bloomsCovered = dimNodes.forall { n =>
        n.bloomFks.forall { bfk =>
          dimNodes.exists { ch =>
            ch.parent match {
              case Right((pid, pfk)) => pid == n.id && pfk.exprId == bfk.exprId
              case _ => false
            }
          }
        }
      }
      bloomsCovered && dimNodes.forall { n =>
        !n.requireUnique || ParquetFooterStatsRule.lookupVerifiedUniqueColumn(n.dimFs, n.rawPk.name)
      }
    }

    private def buildDimLookups(freshInstances: Boolean): Seq[(Attribute, LogicalPlan)] = {
      def buildSubtree(node: DimNode): (LogicalPlan, Attribute) = {
        val (lrUse, remap) = if (freshInstances) {
          val fresh = node.dimLr.newInstance()
          val m = node.dimLr.output.map(_.exprId).zip(fresh.output).toMap
          (fresh, m)
        } else {
          (node.dimLr, Map.empty[ExprId, Attribute])
        }
        def mapAttr(e: Expression): Expression =
          if (remap.isEmpty) e
          else e.transform {
            case a: Attribute if remap.contains(a.exprId) =>
              remap(a.exprId).withNullability(a.nullable)
          }
        val pkUse = remap.getOrElse(node.rawPk.exprId, node.rawPk)
        val nonTrivial = node.dimPreds.map(mapAttr).filterNot {
          case IsNotNull(a: Attribute) => a.exprId == pkUse.exprId
          case _ => false
        }
        val baseCond = (IsNotNull(pkUse) +: nonTrivial).reduceLeft(And)
        val children = dimNodes.filter { ch =>
          ch.parent match {
            case Right((pid, _)) => pid == node.id
            case _ => false
          }
        }
        val childParentFks = children.map { ch =>
          val orig = ch.parent.toOption.get._2
          remap.getOrElse(orig.exprId, orig)
        }
        val neededCols = (Seq(pkUse) ++ childParentFks)
          .foldLeft(Vector.empty[Attribute]) { (acc, a) =>
            if (acc.exists(_.exprId == a.exprId)) acc else acc :+ a
          }
        val basePlan: LogicalPlan = Project(neededCols, Filter(baseCond, lrUse))
        val withChildren = children.foldLeft(basePlan) { (acc, ch) =>
          val parentFkOrig = ch.parent.toOption.get._2
          val parentFkUse = remap.getOrElse(parentFkOrig.exprId, parentFkOrig)
          val (chPlan, chPk) = buildSubtree(ch)
          Join(acc, chPlan, LeftSemi, Some(EqualTo(parentFkUse, chPk)), JoinHint.NONE)
        }
        (Project(Seq(pkUse), withChildren), pkUse)
      }

      dimNodes.flatMap { n =>
        n.parent match {
          case Left(rawFactFk) =>
            val (plan, _) = buildSubtree(n)
            Some((rawFactFk, plan))
          case Right(_) =>
            None
        }
      }
    }
  }

  private final case class SplitLookupLeft(
      semiLeft: LogicalPlan,
      factSide: LogicalPlan,
      factKeyAttr: Attribute,
      dimKeyAttr: Attribute,
      dimSide: LogicalPlan,
      outerProjCols: Option[Seq[NamedExpression]])

  private def isIntegralOrDate(e: Expression): Boolean =
    e.dataType.isInstanceOf[IntegralType] || e.dataType == DateType

  private def safePureExpr(e: Expression): Boolean =
    e.deterministic && !SubqueryExpression.hasSubquery(e)

  private def isPureColumnProj(cols: Seq[NamedExpression]): Boolean = cols.forall {
    case _: Attribute | Alias(_: Attribute, _) => true
    case _ => false
  }

  private def stripImpliedRuntimeBloomFilters(
      cond: Expression): Option[(Expression, Seq[Attribute])] = {
    val bloomAttrs = mutable.ArrayBuffer.empty[Attribute]
    val kept = mutable.ArrayBuffer.empty[Expression]
    var ok = true
    splitConjunctivePredicates(cond).foreach {
      case BloomFilterMightContain(_: ScalarSubquery, XxHash64(Seq(fk: Attribute), _)) =>
        bloomAttrs += fk
      case other if safePureExpr(other) =>
        kept += other
      case _ =>
        ok = false
    }
    if (!ok) None
    else Some((if (kept.isEmpty) Literal.TrueLiteral else kept.reduceLeft(And), bloomAttrs.toSeq))
  }

  private final case class ExtractedDimSubtree(
      rootLr: LogicalRelation,
      rootFs: HadoopFsRelation,
      rawPk: Attribute,
      requireUnique: Boolean,
      rootPreds: Seq[Expression],
      rootBloomFks: Seq[Attribute],
      outToRootRaw: Map[ExprId, Attribute],
      subNodes: Vector[(Either[Attribute, (Int, Attribute)],
        LogicalRelation, HadoopFsRelation, Attribute, Boolean, Seq[Expression], Seq[Attribute])],
      outToSub: Map[ExprId, (Int, Attribute)])

  private def extractDimSubtree(
      dimSide: LogicalPlan,
      dimKey: Attribute,
      requireUnique: Boolean): Option[ExtractedDimSubtree] = {
    def walk(p: LogicalPlan): Option[ExtractedDimSubtree] = p match {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation
              if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                 fs.partitionSchema.isEmpty &&
                 fs.location.rootPaths.nonEmpty =>
            val idMap = lr.output.map(a => a.exprId -> a).toMap
            Some(ExtractedDimSubtree(
              lr, fs, lr.output.head, requireUnique, Nil, Nil, idMap, Vector.empty, Map.empty))
          case _ => None
        }
      case Filter(rawCond, child) =>
        stripImpliedRuntimeBloomFilters(rawCond).flatMap { case (cond, bloomFks) =>
          walk(child).flatMap { st =>
            val conj = if (cond == Literal.TrueLiteral) Nil else splitConjunctivePredicates(cond)
            var nextRootPreds = st.rootPreds
            var nextRootBlooms = st.rootBloomFks
            var nextSubNodes = st.subNodes
            var ok = true
            bloomFks.foreach { bfk =>
              if (ok) {
                st.outToRootRaw.get(bfk.exprId) match {
                  case Some(rawBfk) => nextRootBlooms = nextRootBlooms :+ rawBfk
                  case None =>
                    st.outToSub.get(bfk.exprId) match {
                      case Some((sid, rawSubBfk)) =>
                        val cur = nextSubNodes(sid)
                        nextSubNodes = nextSubNodes.updated(
                          sid,
                          (cur._1, cur._2, cur._3, cur._4, cur._5, cur._6, cur._7 :+ rawSubBfk))
                      case None => ok = false
                    }
                }
              }
            }
            conj.foreach { c =>
              if (ok) {
                if (c.references.nonEmpty &&
                    c.references.forall(a => st.outToRootRaw.contains(a.exprId))) {
                  val mapped = c.transform {
                    case a: Attribute if st.outToRootRaw.contains(a.exprId) =>
                      st.outToRootRaw(a.exprId)
                  }
                  nextRootPreds = nextRootPreds :+ mapped
                } else {
                  val subIds = c.references.toSeq.flatMap(a => st.outToSub.get(a.exprId).map(_._1))
                  if (subIds.size == c.references.size && subIds.distinct.size == 1) {
                    val sid = subIds.head
                    val mapped = c.transform {
                      case a: Attribute if st.outToSub.contains(a.exprId) =>
                        st.outToSub(a.exprId)._2
                    }
                    val cur = nextSubNodes(sid)
                    nextSubNodes = nextSubNodes.updated(
                      sid, (cur._1, cur._2, cur._3, cur._4, cur._5, cur._6 :+ mapped, cur._7))
                  } else {
                    ok = false
                  }
                }
              }
            }
            if (ok) {
              Some(st.copy(
                rootPreds = nextRootPreds,
                rootBloomFks = nextRootBlooms,
                subNodes = nextSubNodes))
            } else None
          }
        }
      case Repartition(_, false, child) =>
        walk(child)
      case Project(cols, child) if isPureColumnProj(cols) =>
        walk(child).map { st =>
          val nextRoot = mutable.HashMap.empty[ExprId, Attribute]
          val nextSub = mutable.HashMap.empty[ExprId, (Int, Attribute)]
          cols.foreach {
            case a: Attribute =>
              st.outToRootRaw.get(a.exprId).foreach(r => nextRoot.put(a.exprId, r))
              st.outToSub.get(a.exprId).foreach(s => nextSub.put(a.exprId, s))
            case al @ Alias(a: Attribute, _) =>
              st.outToRootRaw.get(a.exprId).foreach(r => nextRoot.put(al.exprId, r))
              st.outToSub.get(a.exprId).foreach(s => nextSub.put(al.exprId, s))
            case _ =>
          }
          st.copy(outToRootRaw = nextRoot.toMap, outToSub = nextSub.toMap)
        }
      case Join(dl, dr, jKind @ (Inner | LeftSemi),
          Some(EqualTo(k1: Attribute, k2: Attribute)), JoinHint.NONE)
          if k1.dataType == k2.dataType =>
        def tryJoin(mainSide: LogicalPlan, subSide: LogicalPlan): Option[ExtractedDimSubtree] = {
          val (mKeyOpt, sKeyOpt) =
            if (mainSide.outputSet.contains(k1) && subSide.outputSet.contains(k2)) {
              (Some(k1), Some(k2))
            } else if (mainSide.outputSet.contains(k2) && subSide.outputSet.contains(k1)) {
              (Some(k2), Some(k1))
            } else {
              (None, None)
            }
          for {
            mKey <- mKeyOpt
            sKey <- sKeyOpt
            if mainSide.outputSet.contains(dimKey)
            mainSt <- walk(mainSide)
            parentRef <- mainSt.outToRootRaw.get(mKey.exprId).map(Left(_))
              .orElse(mainSt.outToSub.get(mKey.exprId).map(Right(_)))
            subSt <- extractDimSubtree(subSide, sKey, requireUnique = (jKind == Inner))
          } yield {
            val baseIdx = mainSt.subNodes.length
            val rootEntry = (
              parentRef, subSt.rootLr, subSt.rootFs, subSt.rawPk,
              subSt.requireUnique, subSt.rootPreds, subSt.rootBloomFks)
            val rebasedChildren = subSt.subNodes.map {
              case (Left(rAttr), lr, fs, pk, reqU, ps, bfs) =>
                (Right((baseIdx, rAttr)), lr, fs, pk, reqU, ps, bfs)
              case (Right((oldIdx, rAttr)), lr, fs, pk, reqU, ps, bfs) =>
                (Right((baseIdx + 1 + oldIdx, rAttr)), lr, fs, pk, reqU, ps, bfs)
            }
            val extraSubMap = if (jKind == Inner) {
              val fromSubRoot = subSt.outToRootRaw.map { case (eid, rAttr) =>
                eid -> ((baseIdx, rAttr))
              }
              val fromSubChildren = subSt.outToSub.map { case (eid, (oldIdx, rAttr)) =>
                eid -> ((baseIdx + 1 + oldIdx, rAttr))
              }
              mainSt.outToSub ++ fromSubRoot ++ fromSubChildren
            } else {
              mainSt.outToSub
            }
            mainSt.copy(
              subNodes = (mainSt.subNodes :+ rootEntry) ++ rebasedChildren,
              outToSub = extraSubMap)
          }
        }
        if (jKind == LeftSemi) tryJoin(dl, dr)
        else tryJoin(dl, dr).orElse(tryJoin(dr, dl))
      case _ => None
    }

    walk(dimSide).flatMap { st =>
      st.outToRootRaw.get(dimKey.exprId).map { rawPk =>
        st.copy(rawPk = rawPk, requireUnique = requireUnique)
      }
    }
  }

  private def extractDimKeyPlan(
      dimSide: LogicalPlan,
      dimKey: Attribute,
      requireUnique: Boolean): Option[LogicalPlan] =
    extractDimSubtree(dimSide, dimKey, requireUnique).flatMap { st =>
      val dummyFc = FactChain(
        st.rootLr, st.rootFs, Nil,
        DimNode(0, Left(st.rawPk), st.rootLr, st.rootFs, st.rawPk,
          st.requireUnique, st.rootPreds, st.rootBloomFks) +:
          st.subNodes.zipWithIndex.map {
            case ((Left(a), lr, fs, pk, reqU, ps, bfs), idx) =>
              DimNode(idx + 1, Right((0, a)), lr, fs, pk, reqU, ps, bfs)
            case ((Right((pIdx, a)), lr, fs, pk, reqU, ps, bfs), idx) =>
              DimNode(idx + 1, Right((pIdx + 1, a)), lr, fs, pk, reqU, ps, bfs)
          },
        Map.empty, Map.empty, Map.empty)
      if (!dummyFc.verifyAllUniqueRequirements()) None
      else Some(dummyFc.dimLookups.head._2)
    }

  private def extractFactChain(plan: LogicalPlan): Option[FactChain] = plan match {
    case lr: LogicalRelation =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.partitionSchema.isEmpty &&
               fs.location.rootPaths.nonEmpty =>
          val m = lr.output.map(a => a.exprId -> a).toMap
          val src = lr.output.map { a =>
            a.exprId -> (Left(a): Either[Attribute, (Int, Attribute)])
          }.toMap
          Some(FactChain(lr, fs, Nil, Vector.empty, src, m, m))
        case _ => None
      }
    case Filter(rawCond, child) =>
      stripImpliedRuntimeBloomFilters(rawCond).flatMap { case (cond, bloomFks) =>
      extractFactChain(child).flatMap { fc =>
        val conj = if (cond == Literal.TrueLiteral) Nil else splitConjunctivePredicates(cond)
        var nextFactPreds = fc.factPreds
        var nextDimNodes = fc.dimNodes
        var ok = true
        bloomFks.foreach { bfk =>
          if (ok) {
            fc.outToSource.get(bfk.exprId) match {
              case Some(Left(_)) =>
              case Some(Right((did, rawDimFk))) =>
                val cur = nextDimNodes(did)
                nextDimNodes = nextDimNodes.updated(
                  did, cur.copy(bloomFks = cur.bloomFks :+ rawDimFk))
              case None => ok = false
            }
          }
        }
        conj.foreach { c =>
          if (ok) {
            if (c.references.forall(a => fc.outToRawFact.contains(a.exprId))) {
              val mapped = c.transform {
                case a: Attribute if fc.outToRawFact.contains(a.exprId) =>
                  fc.outToRawFact(a.exprId)
              }
              nextFactPreds = nextFactPreds :+ mapped
            } else {
              val dimRefs = c.references.toSeq.flatMap { a =>
                fc.outToSource.get(a.exprId).flatMap(_.toOption)
              }
              if (dimRefs.size == c.references.size && dimRefs.map(_._1).distinct.size == 1) {
                val did = dimRefs.head._1
                val mapped = c.transform {
                  case a: Attribute =>
                    fc.outToSource.get(a.exprId) match {
                      case Some(Right((_, rawDimAttr))) => rawDimAttr
                      case _ => a
                    }
                }
                val cur = nextDimNodes(did)
                nextDimNodes = nextDimNodes.updated(
                  did, cur.copy(dimPreds = cur.dimPreds :+ mapped))
              } else {
                ok = false
              }
            }
          }
        }
        if (ok) Some(fc.copy(factPreds = nextFactPreds, dimNodes = nextDimNodes)) else None
      }
      }
    case Project(cols, child) if isPureColumnProj(cols) =>
      extractFactChain(child).map { fc =>
        val nextOutToRaw = mutable.HashMap.empty[ExprId, Attribute]
        val nextRawToOut = mutable.HashMap.empty[ExprId, Attribute]
        val nextOutToSrc = mutable.HashMap.empty[ExprId, Either[Attribute, (Int, Attribute)]]
        val nextPreAgg = mutable.HashMap.empty[ExprId, Class[_]]
        cols.foreach {
          case a: Attribute =>
            fc.outToSource.get(a.exprId).foreach(s => nextOutToSrc.put(a.exprId, s))
            fc.preAggMeasureKind.get(a.exprId).foreach(k => nextPreAgg.put(a.exprId, k))
            fc.outToRawFact.get(a.exprId).foreach { raw =>
              nextOutToRaw.put(a.exprId, raw)
              if (!fc.preAggMeasureKind.contains(a.exprId)) {
                nextRawToOut.getOrElseUpdate(raw.exprId, a)
              }
            }
          case al @ Alias(a: Attribute, _) =>
            fc.outToSource.get(a.exprId).foreach(s => nextOutToSrc.put(al.exprId, s))
            fc.preAggMeasureKind.get(a.exprId).foreach(k => nextPreAgg.put(al.exprId, k))
            fc.outToRawFact.get(a.exprId).foreach { raw =>
              nextOutToRaw.put(al.exprId, raw)
              if (!fc.preAggMeasureKind.contains(a.exprId)) {
                nextRawToOut.getOrElseUpdate(raw.exprId, al.toAttribute)
              }
            }
          case _ =>
        }
        fc.copy(
          outToSource = nextOutToSrc.toMap,
          outToRawFact = nextOutToRaw.toMap,
          rawFactToOut = nextRawToOut.toMap,
          preAggMeasureKind = nextPreAgg.toMap)
      }
    case Aggregate(groupExprs, aggExprs, child, _)
        if groupExprs.nonEmpty && groupExprs.forall(_.isInstanceOf[Attribute]) =>
      extractFactChain(child).flatMap { fc =>
        val gAttrs = groupExprs.map(_.asInstanceOf[Attribute])
        if (!gAttrs.forall(a =>
            fc.outToRawFact.contains(a.exprId) && !fc.preAggMeasureKind.contains(a.exprId))) {
          None
        } else {
          val nextOutToRaw = mutable.HashMap.empty[ExprId, Attribute]
          val nextRawToOut = mutable.HashMap.empty[ExprId, Attribute]
          val nextOutToSrc = mutable.HashMap.empty[ExprId, Either[Attribute, (Int, Attribute)]]
          val nextPreAgg = mutable.HashMap.empty[ExprId, Class[_]]
          var ok = true
          aggExprs.foreach {
            case a: Attribute if gAttrs.exists(_.exprId == a.exprId) =>
              fc.outToSource.get(a.exprId).foreach(s => nextOutToSrc.put(a.exprId, s))
              fc.outToRawFact.get(a.exprId).foreach { raw =>
                nextOutToRaw.put(a.exprId, raw)
                nextRawToOut.getOrElseUpdate(raw.exprId, a)
              }
            case al @ Alias(ae: AggregateExpression, _)
                if ae.mode == Complete && !ae.isDistinct && ae.filter.isEmpty &&
                   ae.references.size == 1 &&
                   (ae.aggregateFunction.isInstanceOf[Min] ||
                    ae.aggregateFunction.isInstanceOf[Max]) =>
              val mIn = ae.references.head
              fc.outToRawFact.get(mIn.exprId) match {
                case Some(rawM)
                    if fc.preAggMeasureKind.get(mIn.exprId)
                      .forall(_ == ae.aggregateFunction.getClass) =>
                  nextOutToRaw.put(al.exprId, rawM)
                  nextOutToSrc.put(al.exprId, Left(rawM))
                  nextPreAgg.put(al.exprId, ae.aggregateFunction.getClass)
                case _ => ok = false
              }
            case _ => ok = false
          }
          if (ok) {
            Some(fc.copy(
              outToSource = nextOutToSrc.toMap,
              outToRawFact = nextOutToRaw.toMap,
              rawFactToOut = nextRawToOut.toMap,
              preAggMeasureKind = nextPreAgg.toMap))
          } else None
        }
      }
    case Join(l, r, kind @ (Inner | LeftSemi),
        Some(EqualTo(k1: Attribute, k2: Attribute)), JoinHint.NONE)
        if k1.dataType == k2.dataType =>
      def trySides(factSide: LogicalPlan, dimSide: LogicalPlan): Option[FactChain] = {
        val (fKeyOpt, dKeyOpt) =
          if (factSide.outputSet.contains(k1) && dimSide.outputSet.contains(k2)) {
            (Some(k1), Some(k2))
          } else if (factSide.outputSet.contains(k2) && dimSide.outputSet.contains(k1)) {
            (Some(k2), Some(k1))
          } else {
            (None, None)
          }
        for {
          fKey <- fKeyOpt
          dKey <- dKeyOpt
          fc <- extractFactChain(factSide)
          parentRef <- fc.outToSource.get(fKey.exprId)
          dimSt <- extractDimSubtree(dimSide, dKey, requireUnique = kind == Inner)
        } yield {
          val rootId = fc.dimNodes.length
          val rootNode = DimNode(
            rootId, parentRef, dimSt.rootLr, dimSt.rootFs, dimSt.rawPk,
            dimSt.requireUnique, dimSt.rootPreds, dimSt.rootBloomFks)
          val childNodes = dimSt.subNodes.zipWithIndex.map {
            case ((Left(rAttr), lr, fs, pk, reqU, ps, bfs), idx) =>
              DimNode(rootId + 1 + idx, Right((rootId, rAttr)), lr, fs, pk, reqU, ps, bfs)
            case ((Right((pIdx, rAttr)), lr, fs, pk, reqU, ps, bfs), idx) =>
              DimNode(
                rootId + 1 + idx, Right((rootId + 1 + pIdx, rAttr)), lr, fs, pk, reqU, ps, bfs)
          }
          val extraOutToRaw = (kind, parentRef) match {
            case (Inner, Left(rawFk)) => fc.outToRawFact + (dKey.exprId -> rawFk)
            case _ => fc.outToRawFact
          }
          val extraRawToOut = (kind, parentRef) match {
            case (Inner, Left(rawFk)) if !fc.rawFactToOut.contains(rawFk.exprId) =>
              fc.rawFactToOut + (rawFk.exprId -> dKey)
            case _ => fc.rawFactToOut
          }
          val extraOutToSrc = if (kind == Inner) {
            val fromRoot = dimSt.outToRootRaw.map { case (eid, rAttr) =>
              if (eid == dKey.exprId && parentRef.isLeft) eid -> parentRef
              else eid -> Right((rootId, rAttr))
            }
            val fromSub = dimSt.outToSub.map { case (eid, (sIdx, rAttr)) =>
              eid -> Right((rootId + 1 + sIdx, rAttr))
            }
            fc.outToSource ++ fromRoot ++ fromSub
          } else {
            fc.outToSource
          }
          fc.copy(
            dimNodes = (fc.dimNodes :+ rootNode) ++ childNodes,
            outToSource = extraOutToSrc,
            outToRawFact = extraOutToRaw,
            rawFactToOut = extraRawToOut)
        }
      }
      if (kind == LeftSemi) {
        trySides(l, r)
      } else if (l.stats.sizeInBytes >= r.stats.sizeInBytes) {
        trySides(l, r).orElse(trySides(r, l))
      } else {
        trySides(r, l).orElse(trySides(l, r))
      }
    case _ => None
  }

  /**
   * When `left` has a top-level `Inner` equijoin against a dimension table whose PK is not
   * statically proven unique (e.g. a 200M-row dimension exceeding `MAX_DENSE_PK_ROWS`, or a
   * non-unique lookup), split it into `LeftSemi` before the `Window` (preserving exact 1x
   * fact multiplicity for `AVG`/`MIN`/`MAX`/`SUM`) and re-apply the `Inner` join after filtering.
   */
  private def trySplitUnverifiedTopInnerLookup(left: LogicalPlan): Option[SplitLookupLeft] = {
    val (outerColsOpt, joinNodeOpt) = left match {
      case Project(cols, j: Join) if isPureColumnProj(cols) => (Some(cols), Some(j))
      case j: Join => (None, Some(j))
      case _ => (None, None)
    }
    joinNodeOpt.flatMap {
      case Join(l, r, Inner, Some(EqualTo(k1: Attribute, k2: Attribute)), JoinHint.NONE)
          if k1.dataType == k2.dataType =>
        def attempt(factSide: LogicalPlan, dimSide: LogicalPlan): Option[SplitLookupLeft] = {
          val (fKeyOpt, dKeyOpt) =
            if (factSide.outputSet.contains(k1) && dimSide.outputSet.contains(k2)) {
              (Some(k1), Some(k2))
            } else if (factSide.outputSet.contains(k2) && dimSide.outputSet.contains(k1)) {
              (Some(k2), Some(k1))
            } else {
              (None, None)
            }
          for {
            fKey <- fKeyOpt
            dKey <- dKeyOpt
            _ <- extractFactChain(factSide)
            _ <- extractDimKeyPlan(dimSide, dKey, requireUnique = false)
          } yield {
            val partSemiProj = Project(Seq(dKey), dimSide)
            val semi = factSide match {
              case outerSemi @ Join(innerFact, _, LeftSemi, _, JoinHint.NONE)
                  if innerFact.outputSet.contains(fKey) =>
                outerSemi.copy(left = Join(
                  innerFact, partSemiProj, LeftSemi, Some(EqualTo(fKey, dKey)), JoinHint.NONE))
              case _ =>
                Join(factSide, partSemiProj, LeftSemi, Some(EqualTo(fKey, dKey)), JoinHint.NONE)
            }
            SplitLookupLeft(semi, factSide, fKey, dKey, dimSide, outerColsOpt)
          }
        }
        if (l.stats.sizeInBytes >= r.stats.sizeInBytes) {
          attempt(l, r).orElse(attempt(r, l))
        } else {
          attempt(r, l).orElse(attempt(l, r))
        }
      case _ => None
    }
  }

  private def isNullRejectingOn(preds: Seq[Expression], target: Attribute): Boolean = {
    def nullPreservingOfTarget(x: Expression): Boolean = x match {
      case a: Attribute => a.exprId == target.exprId
      case Cast(ch, _, _, _) => nullPreservingOfTarget(ch)
      case KnownFloatingPointNormalized(ch) => nullPreservingOfTarget(ch)
      case org.apache.spark.sql.catalyst.optimizer.NormalizeNaNAndZero(ch) =>
        nullPreservingOfTarget(ch)
      case _ => false
    }
    def rejects(e: Expression): Boolean = e match {
      case IsNotNull(x) => nullPreservingOfTarget(x)
      case b: BinaryComparison => b.children.exists(nullPreservingOfTarget)
      case And(l, r) => rejects(l) || rejects(r)
      case _ => false
    }
    preds.exists(rejects)
  }

  private def extractSummary(right: LogicalPlan): Option[(Option[Expression], Aggregate,
      Attribute, Attribute, Alias, AggregateExpression, Attribute)] = {
    val (havingOpt, aggOpt) = right match {
      case Filter(cond, a: Aggregate) if safePureExpr(cond) => (Some(cond), Some(a))
      case a: Aggregate => (None, Some(a))
      case _ => (None, None)
    }
    for {
      agg <- aggOpt
      if agg.groupingExpressions.size == 1 && agg.aggregateExpressions.size == 2
      rGroupKey <- agg.groupingExpressions.headOption.collect {
        case a: Attribute if isIntegralOrDate(a) => a
      }
      keyOutNe <- agg.aggregateExpressions.find {
        case a: Attribute => a.exprId == rGroupKey.exprId
        case Alias(a: Attribute, _) => a.exprId == rGroupKey.exprId
        case _ => false
      }
      thrAlias <- agg.aggregateExpressions.filterNot(_ eq keyOutNe).collectFirst {
        case al: Alias if safePureExpr(al.child) => al
      }
      aggExprs = thrAlias.child.collect { case ae: AggregateExpression => ae }
      if aggExprs.size == 1
      aggExpr = aggExprs.head
      if aggExpr.mode == Complete && !aggExpr.isDistinct && aggExpr.filter.isEmpty
      if (aggExpr.aggregateFunction match {
        case _: Average | _: Min | _: Max | _: Sum => true
        case _ => false
      })
      if aggExpr.references.size == 1
      rMeasureIn = aggExpr.references.head
      if (thrAlias.child.references -- Seq(rGroupKey, rMeasureIn)).isEmpty
    } yield (havingOpt, agg, rGroupKey, keyOutNe.toAttribute, thrAlias, aggExpr, rMeasureIn)
  }

  private def pushOuterUniqueDimSemiIntoLeft(plan: LogicalPlan): LogicalPlan = plan.transformUp {
    case outerProj @ Project(outerCols,
        Join(innerNode, dimSide, Inner, Some(EqualTo(k1: Attribute, k2: Attribute)),
          JoinHint.NONE))
        if k1.dataType == k2.dataType &&
           outerCols.forall(_.references.intersect(dimSide.outputSet).isEmpty) =>
      val (innerSideKeyOpt, dimKeyOpt) =
        if (innerNode.outputSet.contains(k1) && dimSide.outputSet.contains(k2)) {
          (Some(k1), Some(k2))
        } else if (innerNode.outputSet.contains(k2) && dimSide.outputSet.contains(k1)) {
          (Some(k2), Some(k1))
        } else {
          (None, None)
        }
      (for {
        iKey <- innerSideKeyOpt
        dKey <- dimKeyOpt
        _ <- extractDimKeyPlan(dimSide, dKey, requireUnique = true)
        rewrittenInner <- innerNode match {
          case p @ Project(pCols, j @ Join(left, right, Inner, jCond, JoinHint.NONE))
              if extractSummary(right).isDefined && pCols.forall(_.isInstanceOf[Attribute]) &&
                 left.outputSet.contains(iKey) =>
            val semi = Join(left, dimSide, LeftSemi, Some(EqualTo(iKey, dKey)), JoinHint.NONE)
            Some(p.copy(child = j.copy(left = semi, condition = jCond)))
          case j @ Join(left, right, Inner, jCond, JoinHint.NONE)
              if extractSummary(right).isDefined && left.outputSet.contains(iKey) =>
            val semi = Join(left, dimSide, LeftSemi, Some(EqualTo(iKey, dKey)), JoinHint.NONE)
            Some(j.copy(left = semi, condition = jCond))
          case _ => None
        }
      } yield outerProj.copy(child = rewrittenInner)).getOrElse(outerProj)
  }

  /**
   * When verified-unique PK dimension equijoins sit ABOVE `coreJoin = Join(left, right)`
   * (where `right` is the correlated summary aggregate) because their non-key payload columns
   * are projected in the outer `SELECT` (as in TPC-H Q2: `(part JOIN partsupp) JOIN sub`
   * followed by `JOIN supplier JOIN nation JOIN region`), push a fresh-ExprId `LeftSemi`
   * copy of those constrained dimensions into `left`'s fact chain so `tryFoldJoin` can fold
   * `coreJoin` into a single `Window` scan while keeping the outer `Inner` joins intact to
   * supply payload attributes on the small filtered output.
   */
  /**
   * CBO can reorder `(dim JOIN fact) JOIN summary` into `(dim JOIN summary) JOIN fact` when `dim`
   * is small. Reassociate such an inner join pair back to `(dim JOIN fact) JOIN summary` for
   * folding; because this is only used inside `locateCore` / `tryFoldReassociated`, CBO's join
   * order is preserved untouched whenever folding does not apply.
   */
  private def reassociateDimSummaryJoin(j: Join): Option[LogicalPlan] = {
    def attempt(midSide: LogicalPlan, factSide: LogicalPlan): Option[LogicalPlan] = {
      val (midColsOpt, innerJoinOpt) = midSide match {
        case Project(cols, ij: Join) if isPureColumnProj(cols) => (Some(cols), Some(ij))
        case ij: Join => (None, Some(ij))
        case _ => (None, None)
      }
      for {
        Join(il, ir, Inner, Some(EqualTo(ik1: Attribute, ik2: Attribute)), JoinHint.NONE) <-
          innerJoinOpt
        (dimSide, sumSide, dimKey, sumKey) <-
          if (extractSummary(ir).isDefined && il.outputSet.contains(ik1) &&
              ir.outputSet.contains(ik2)) {
            Some((il, ir, ik1, ik2))
          } else if (extractSummary(ir).isDefined && il.outputSet.contains(ik2) &&
              ir.outputSet.contains(ik1)) {
            Some((il, ir, ik2, ik1))
          } else if (extractSummary(il).isDefined && ir.outputSet.contains(ik1) &&
              il.outputSet.contains(ik2)) {
            Some((ir, il, ik1, ik2))
          } else if (extractSummary(il).isDefined && ir.outputSet.contains(ik2) &&
              il.outputSet.contains(ik1)) {
            Some((ir, il, ik2, ik1))
          } else {
            None
          }
        outerCond <- j.condition
        conj = splitConjunctivePredicates(outerCond)
        if conj.forall(safePureExpr)
        aliasToOrig = midColsOpt.getOrElse(Nil).collect {
          case a: Attribute => a.exprId -> a
          case al @ Alias(a: Attribute, _) => al.exprId -> a
        }.toMap
        dimFactEqs = conj.collect {
          case eq @ EqualTo(a: Attribute, b: Attribute)
              if aliasToOrig.getOrElse(a.exprId, a).exprId == dimKey.exprId &&
                 factSide.outputSet.contains(b) =>
            (eq, b)
          case eq @ EqualTo(a: Attribute, b: Attribute)
              if aliasToOrig.getOrElse(b.exprId, b).exprId == dimKey.exprId &&
                 factSide.outputSet.contains(a) =>
            (eq, a)
        }
        if dimFactEqs.size == 1
        (dfEq, factKey) = dimFactEqs.head
        rest = conj.filterNot(_ eq dfEq).map(_.transform {
          case a: Attribute if aliasToOrig.contains(a.exprId) => aliasToOrig(a.exprId)
        })
        if rest.nonEmpty
      } yield {
        val newLeft = Join(
          dimSide, factSide, Inner, Some(EqualTo(dimKey, factKey)), JoinHint.NONE)
        val newCoreCond = (EqualTo(dimKey, sumKey) +: rest).reduceLeft(And)
        val newCore = Join(newLeft, sumSide, Inner, Some(newCoreCond), JoinHint.NONE)
        val origToNew = midColsOpt.getOrElse(Nil).collect {
          case al @ Alias(a: Attribute, _) =>
            al.exprId -> Alias(a, al.name)(
              exprId = al.exprId,
              qualifier = al.qualifier,
              explicitMetadata = al.explicitMetadata)
        }.toMap
        val outCols: Seq[NamedExpression] = j.output.map { outAttr =>
          origToNew.getOrElse(outAttr.exprId, outAttr)
        }
        Project(outCols, newCore)
      }
    }

    j match {
      case Join(l, r, Inner, Some(_), JoinHint.NONE) if j.duplicateResolved =>
        attempt(l, r).orElse(attempt(r, l))
      case _ => None
    }
  }

  private def tryFoldSpineWithOuterUniqueDims(root: LogicalPlan): Option[LogicalPlan] = {
    def locateCore(
        node: LogicalPlan)
      : Option[(Join, LogicalPlan => LogicalPlan, LogicalPlan => LogicalPlan)] =
      node match {
        case j @ Join(_, right, Inner, Some(_), JoinHint.NONE)
            if j.duplicateResolved && extractSummary(right).isDefined =>
          if (tryFoldJoin(j).isDefined) None
          else Some((j, identity[LogicalPlan], identity[LogicalPlan]))
        case j: Join if reassociateDimSummaryJoin(j).isDefined =>
          locateCore(reassociateDimSummaryJoin(j).get)
        case p @ Project(cols, child) if isPureColumnProj(cols) =>
          locateCore(child).flatMap { case (core, substLeft, rebuild) =>
            val keptOnCore =
              cols.filter(ne => ne.references.subsetOf(substLeft(core.left).outputSet))
            if (keptOnCore.isEmpty) None
            else Some((
              core,
              (l: LogicalPlan) => {
                val sub = substLeft(l)
                Project(cols.filter(_.references.subsetOf(sub.outputSet)), sub)
              },
              (r: LogicalPlan) => p.copy(child = rebuild(r))))
          }
        case f @ Filter(cond, child) if safePureExpr(cond) =>
          locateCore(child).flatMap { case (core, substLeft, rebuild) =>
            val subTree = substLeft(core.left)
            if (!cond.references.subsetOf(subTree.outputSet)) None
            else Some((
              core,
              l => Filter(cond, substLeft(l)),
              r => f.copy(child = rebuild(r))))
          }
        case j @ Join(jl, jr, Inner, Some(eq @ EqualTo(k1: Attribute, k2: Attribute)),
            JoinHint.NONE)
            if k1.dataType == k2.dataType =>
          val inLeft = locateCore(jl).flatMap { case (core, substL, rebuildL) =>
            val subL = substL(core.left)
            if (eq.references.subsetOf(subL.outputSet ++ jr.outputSet)) {
              Some((
                core,
                (l: LogicalPlan) => Join(substL(l), jr, Inner, Some(eq), JoinHint.NONE),
                (r: LogicalPlan) => j.copy(left = rebuildL(r))))
            } else None
          }
          inLeft.orElse {
            locateCore(jr).flatMap { case (core, substR, rebuildR) =>
              val subR = substR(core.left)
              if (eq.references.subsetOf(jl.outputSet ++ subR.outputSet)) {
                Some((
                  core,
                  (l: LogicalPlan) => Join(jl, substR(l), Inner, Some(eq), JoinHint.NONE),
                  (r: LogicalPlan) => j.copy(right = rebuildR(r))))
              } else None
            }
          }
        case _ => None
      }

    def attachFreshSemisAboveScan(
        factSide: LogicalPlan,
        factChain: FactChain,
        extraSemis: Seq[(Attribute, LogicalPlan)]): Option[LogicalPlan] = {
      val resolved = extraSemis.flatMap { case (rawFk, semiPlan) =>
        factChain.rawFactToOut.get(rawFk.exprId).map(outFk => (outFk, semiPlan))
      }
      if (resolved.size != extraSemis.size) {
        None
      } else {
        Some(resolved.foldLeft(factSide) { case (acc, (outFk, semiPlan)) =>
          Join(acc, semiPlan, LeftSemi, Some(EqualTo(outFk, semiPlan.output.head)), JoinHint.NONE)
        })
      }
    }

    for {
      (coreJoin, substLeft, rebuildOuter) <- locateCore(root)
      if (substLeft(coreJoin.left) ne coreJoin.left)
      splitOpt = trySplitUnverifiedTopInnerLookup(coreJoin.left)
      baseLeft = splitOpt.map(_.semiLeft).getOrElse(coreJoin.left)
      innerChain <- extractFactChain(baseLeft)
      outerChain <- extractFactChain(substLeft(baseLeft))
      existingDims = innerChain.dimLookups.map(d => (d._1.exprId, d._2))
      addedFresh = outerChain.freshDimLookups.filterNot { case (fk, plan) =>
        existingDims.exists(ed => sameDimLookup(ed, (fk.exprId, plan)))
      }
      if addedFresh.nonEmpty
      if outerChain.verifyAllUniqueRequirements()
      augmentedLeft <- splitOpt match {
        case Some(sp) =>
          attachFreshSemisAboveScan(sp.factSide, innerChain, addedFresh).map { withSemisOnFact =>
            val rebuiltJoin = Join(
              withSemisOnFact, sp.dimSide, Inner,
              Some(EqualTo(sp.factKeyAttr, sp.dimKeyAttr)), JoinHint.NONE)
            sp.outerProjCols.map(Project(_, rebuiltJoin)).getOrElse(rebuiltJoin)
          }
        case None =>
          attachFreshSemisAboveScan(coreJoin.left, innerChain, addedFresh)
      }
      foldedCore <- tryFoldJoin(coreJoin.copy(left = augmentedLeft))
    } yield rebuildOuter(foldedCore)
  }

  private def sameDimLookup(
      a: (ExprId, LogicalPlan),
      b: (ExprId, LogicalPlan)): Boolean =
    a._1 == b._1 && a._2.sameResult(b._2)

  private def tryFoldJoin(j: Join): Option[LogicalPlan] = j match {
    case Join(left, right, Inner, Some(cond), JoinHint.NONE) if j.duplicateResolved =>
      val (effectiveLeftOpt, splitOpt) = extractFactChain(left) match {
        case Some(fc) if fc.verifyAllUniqueRequirements() => (Some((left, fc)), None)
        case _ =>
          trySplitUnverifiedTopInnerLookup(left) match {
            case Some(sp) =>
              extractFactChain(sp.semiLeft).map(fc => ((sp.semiLeft, fc), Some(sp))) match {
                case Some((pair, s)) => (Some(pair), s)
                case None => (None, None)
              }
            case None => (None, None)
          }
      }
      for {
        (winChild, leftChain) <- effectiveLeftOpt
        (havingOpt, agg, rGroupKey, rGroupOut, thrAlias, aggExpr, rMeasureIn) <-
          extractSummary(right)
        rightChain <- extractFactChain(agg.child)
        if leftChain.factFs.location.rootPaths.map(_.toString).sorted ==
             rightChain.factFs.location.rootPaths.map(_.toString).sorted &&
           leftChain.factLr.output.length == rightChain.factLr.output.length
        rRawToLRaw = rightChain.factLr.output.map(_.exprId)
          .zip(leftChain.factLr.output).toMap
        rRawGroupKey <- rightChain.outToRawFact.get(rGroupKey.exprId)
        if !rightChain.preAggMeasureKind.contains(rGroupKey.exprId) &&
           leftChain.preAggMeasureKind.isEmpty
        lRawGroupKey <- rRawToLRaw.get(rRawGroupKey.exprId)
        if splitOpt.forall(sp =>
          leftChain.outToRawFact.get(sp.factKeyAttr.exprId).exists(_.exprId == lRawGroupKey.exprId))
        rRawMeasure <- rightChain.outToRawFact.get(rMeasureIn.exprId)
        if rightChain.preAggMeasureKind.get(rMeasureIn.exprId)
             .forall(_ == aggExpr.aggregateFunction.getClass)
        lRawMeasure <- rRawToLRaw.get(rRawMeasure.exprId)
        lMeasureOut <- leftChain.rawFactToOut.get(lRawMeasure.exprId)
        outerAliasToInner = splitOpt.flatMap(_.outerProjCols).getOrElse(Nil).collect {
          case a: Attribute => a.exprId -> a
          case al @ Alias(a: Attribute, _) => al.exprId -> a
        }.toMap
        resolveLeftEqToRaw = (attr: Attribute) => {
          val base = outerAliasToInner.getOrElse(attr.exprId, attr)
          splitOpt match {
            case Some(sp) if base.exprId == sp.dimKeyAttr.exprId =>
              leftChain.outToRawFact.get(sp.factKeyAttr.exprId)
            case _ =>
              leftChain.outToRawFact.get(base.exprId)
          }
        }
        conjuncts = splitConjunctivePredicates(cond)
        if conjuncts.forall(safePureExpr)
        eqMatches = conjuncts.collect {
          case eq @ EqualTo(a: Attribute, b: Attribute)
              if a.exprId == rGroupOut.exprId &&
                 resolveLeftEqToRaw(b).exists(_.exprId == lRawGroupKey.exprId) =>
            (eq, b)
          case eq @ EqualTo(a: Attribute, b: Attribute)
              if b.exprId == rGroupOut.exprId &&
                 resolveLeftEqToRaw(a).exists(_.exprId == lRawGroupKey.exprId) =>
            (eq, a)
        }
        if eqMatches.size == 1
        (eqPred, origLeftEqAttr) = eqMatches.head
        winPartAttr <- splitOpt match {
          case Some(sp) => Some(sp.factKeyAttr)
          case None => Some(origLeftEqAttr)
        }
        residuals = conjuncts.filterNot(_ eq eqPred)
        if residuals.nonEmpty
        rewrittenResidualsOpt <- {
          val mapped = residuals.map(_.transform {
            case a: Attribute if a.exprId == rGroupOut.exprId => winPartAttr
            case a: Attribute if outerAliasToInner.contains(a.exprId) =>
              val inner = outerAliasToInner(a.exprId)
              if (splitOpt.exists(_.dimKeyAttr.exprId == inner.exprId)) winPartAttr else inner
            case a: Attribute if splitOpt.exists(_.dimKeyAttr.exprId == a.exprId) => winPartAttr
          })
          val allowed = winChild.outputSet + thrAlias.toAttribute
          if (mapped.forall(_.references.subsetOf(allowed))) Some(mapped) else None
        }
        mappedRightFactPreds = rightChain.factPreds.map(_.transform {
          case a: Attribute if rRawToLRaw.contains(a.exprId) => rRawToLRaw(a.exprId)
        }).filterNot {
          case IsNotNull(a: Attribute) => a.exprId == lRawGroupKey.exprId
          case _ => false
        }
        leftFactPreds = leftChain.factPreds.filterNot {
          case IsNotNull(a: Attribute) => a.exprId == lRawGroupKey.exprId
          case _ => false
        }
        if mappedRightFactPreds.forall(rp => leftFactPreds.exists(_.semanticEquals(rp)))
        extraLeftFactPreds = leftFactPreds.filterNot(lp =>
          mappedRightFactPreds.exists(_.semanticEquals(lp)))
        if extraLeftFactPreds.forall { ep =>
          ep.references.subsetOf(AttributeSet(Seq(lRawGroupKey))) ||
            (ep match {
              case IsNotNull(a: Attribute) if a.exprId == lRawMeasure.exprId =>
                isNullRejectingOn(rewrittenResidualsOpt, lMeasureOut)
              case _ => false
            })
        }
        mappedRightDims = rightChain.dimLookups.map { case (rFk, cDim) =>
          (rRawToLRaw(rFk.exprId).exprId, cDim)
        }
        leftDims = leftChain.dimLookups.map { case (lFk, cDim) =>
          (lFk.exprId, cDim)
        }
        if mappedRightDims.forall(rd => leftDims.exists(ld => sameDimLookup(ld, rd)))
        extraLeftDims = leftDims.filterNot(ld =>
          mappedRightDims.exists(rd => sameDimLookup(ld, rd)))
        if extraLeftDims.forall(_._1 == lRawGroupKey.exprId)
        if leftChain.verifyAllUniqueRequirements() && rightChain.verifyAllUniqueRequirements()
      } yield {
        val mappedAggExpr = aggExpr.transform {
          case a: Attribute if a.exprId == rMeasureIn.exprId => lMeasureOut
        }.asInstanceOf[AggregateExpression]
        val frame = SpecifiedWindowFrame(RowFrame, UnboundedPreceding, UnboundedFollowing)
        val winSpec = WindowSpecDefinition(Seq(winPartAttr), Nil, frame)
        val winAlias = Alias(WindowExpression(mappedAggExpr, winSpec), "_corr_threshold_win")()
        val winPlan = Window(Seq(winAlias), Seq(winPartAttr), Nil, winChild)
        val mappedThrBody = thrAlias.child.transformDown {
          case ae: AggregateExpression if ae eq aggExpr => winAlias.toAttribute
          case a: Attribute if a.exprId == rGroupKey.exprId => winPartAttr
        }
        val thrProj = Alias(mappedThrBody, thrAlias.name)(
          exprId = thrAlias.exprId,
          qualifier = thrAlias.qualifier,
          explicitMetadata = thrAlias.explicitMetadata)
        val withThr = Project(winChild.output :+ thrProj, winPlan)
        val mappedHaving = havingOpt.toSeq.map(_.transform {
          case a: Attribute if a.exprId == rGroupOut.exprId => winPartAttr
        })
        val filterPreds = Seq(IsNotNull(winPartAttr)) ++ mappedHaving ++ rewrittenResidualsOpt
        val filtered = Filter(filterPreds.reduceLeft(And), withThr)
        splitOpt match {
          case None =>
            val outProj = j.output.map { a =>
              if (a.exprId == rGroupOut.exprId) {
                Alias(winPartAttr, a.name)(
                  exprId = a.exprId,
                  qualifier = a.qualifier,
                  explicitMetadata = Some(a.metadata))
              } else {
                a
              }
            }
            Project(outProj, filtered)
          case Some(sp) =>
            val rejoined = Join(
              filtered,
              sp.dimSide,
              Inner,
              Some(EqualTo(sp.factKeyAttr, sp.dimKeyAttr)),
              JoinHint.NONE)
            val leftOutExprs: Seq[NamedExpression] =
              sp.outerProjCols.getOrElse(left.output)
            val rightOutExprs: Seq[NamedExpression] = right.output.map { a =>
              if (a.exprId == rGroupOut.exprId) {
                Alias(sp.dimKeyAttr, a.name)(
                  exprId = a.exprId,
                  qualifier = a.qualifier,
                  explicitMetadata = Some(a.metadata))
              } else {
                a
              }
            }
            Project(leftOutExprs ++ rightOutExprs, rejoined)
        }
      }
    case _ => None
  }

  def apply(plan: LogicalPlan): LogicalPlan = {
    val prepared = pushOuterUniqueDimSemiIntoLeft(plan)
    val spineFolded = prepared.transformDown {
      case p @ (_: Project | _: Join | _: Filter) =>
        tryFoldSpineWithOuterUniqueDims(p).getOrElse(p)
    }
    spineFolded.transformUp {
      case j: Join =>
        tryFoldJoin(j).orElse {
          reassociateDimSummaryJoin(j).flatMap {
            case Project(cols, core: Join) => tryFoldJoin(core).map(Project(cols, _))
            case _ => None
          }
        }.getOrElse(j)
    }
  }
}
