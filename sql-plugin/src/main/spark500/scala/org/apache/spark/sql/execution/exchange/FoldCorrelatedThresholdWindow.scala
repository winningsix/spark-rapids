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

import com.nvidia.spark.rapids.ParquetFooterStatsRule

import org.apache.spark.sql.catalyst.expressions._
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

  private final case class FactChain(
      factLr: LogicalRelation,
      factFs: HadoopFsRelation,
      factPreds: Seq[Expression],
      dimLookups: Seq[(Attribute, LogicalPlan)],
      outToRawFact: Map[ExprId, Attribute],
      rawFactToOut: Map[ExprId, Attribute])

  private final case class SplitLookupLeft(
      semiLeft: LogicalPlan,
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

  private def extractDimKeyPlan(
      dimSide: LogicalPlan,
      dimKey: Attribute,
      requireUnique: Boolean): Option[LogicalPlan] = {
    def walk(
        p: LogicalPlan,
        preds: Seq[Expression]): Option[(LogicalRelation, HadoopFsRelation,
          Map[ExprId, Attribute], Seq[Expression])] = p match {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation
              if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                 fs.partitionSchema.isEmpty &&
                 fs.location.rootPaths.nonEmpty =>
            val idMap = lr.output.map(a => a.exprId -> a).toMap
            Some((lr, fs, idMap, preds))
          case _ => None
        }
      case Filter(cond, child) if safePureExpr(cond) =>
        walk(child, preds).flatMap { case (lr, fs, childMap, accPreds) =>
          if (cond.references.forall(a => childMap.contains(a.exprId))) {
            val mapped = cond.transform {
              case a: Attribute if childMap.contains(a.exprId) => childMap(a.exprId)
            }
            Some((lr, fs, childMap, accPreds ++ splitConjunctivePredicates(mapped)))
          } else {
            None
          }
        }
      case Repartition(_, false, child) =>
        walk(child, preds)
      case Project(cols, child) if isPureColumnProj(cols) =>
        walk(child, preds).map { case (lr, fs, childMap, accPreds) =>
          val nextMap = cols.flatMap {
            case a: Attribute => childMap.get(a.exprId).map(a.exprId -> _)
            case al @ Alias(a: Attribute, _) => childMap.get(a.exprId).map(al.exprId -> _)
            case _ => None
          }.toMap
          (lr, fs, nextMap, accPreds)
        }
      case _ => None
    }

    walk(dimSide, Nil).flatMap { case (lr, fs, outMap, preds) =>
      outMap.get(dimKey.exprId).flatMap { rawPk =>
        if (requireUnique && !ParquetFooterStatsRule.lookupVerifiedUniqueColumn(fs, rawPk.name)) {
          None
        } else {
          val nonTrivial = preds.filterNot {
            case IsNotNull(a: Attribute) => a.exprId == rawPk.exprId
            case _ => false
          }
          val combined = (IsNotNull(rawPk) +: nonTrivial).reduceLeft(And)
          Some(Project(Seq(rawPk), Filter(combined, lr)))
        }
      }
    }
  }

  private def extractFactChain(plan: LogicalPlan): Option[FactChain] = plan match {
    case lr: LogicalRelation =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.partitionSchema.isEmpty &&
               fs.location.rootPaths.nonEmpty =>
          val m = lr.output.map(a => a.exprId -> a).toMap
          Some(FactChain(lr, fs, Nil, Nil, m, m))
        case _ => None
      }
    case Filter(cond, child) if safePureExpr(cond) =>
      extractFactChain(child).flatMap { fc =>
        if (cond.references.forall(a => fc.outToRawFact.contains(a.exprId))) {
          val mapped = cond.transform {
            case a: Attribute if fc.outToRawFact.contains(a.exprId) => fc.outToRawFact(a.exprId)
          }
          Some(fc.copy(factPreds = fc.factPreds ++ splitConjunctivePredicates(mapped)))
        } else {
          None
        }
      }
    case Project(cols, child) if isPureColumnProj(cols) =>
      extractFactChain(child).map { fc =>
        val nextOutToRaw = scala.collection.mutable.HashMap.empty[ExprId, Attribute]
        val nextRawToOut = scala.collection.mutable.HashMap.empty[ExprId, Attribute]
        cols.foreach {
          case a: Attribute =>
            fc.outToRawFact.get(a.exprId).foreach { raw =>
              nextOutToRaw.put(a.exprId, raw)
              nextRawToOut.getOrElseUpdate(raw.exprId, a)
            }
          case al @ Alias(a: Attribute, _) =>
            fc.outToRawFact.get(a.exprId).foreach { raw =>
              nextOutToRaw.put(al.exprId, raw)
              nextRawToOut.getOrElseUpdate(raw.exprId, al.toAttribute)
            }
          case _ =>
        }
        fc.copy(outToRawFact = nextOutToRaw.toMap, rawFactToOut = nextRawToOut.toMap)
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
          rawFk <- fc.outToRawFact.get(fKey.exprId)
          dimKeyPlan <- extractDimKeyPlan(dimSide, dKey, requireUnique = kind == Inner)
        } yield {
          val extraOutToRaw = if (kind == Inner) {
            fc.outToRawFact + (dKey.exprId -> rawFk)
          } else {
            fc.outToRawFact
          }
          val extraRawToOut = if (kind == Inner && !fc.rawFactToOut.contains(rawFk.exprId)) {
            fc.rawFactToOut + (rawFk.exprId -> dKey)
          } else {
            fc.rawFactToOut
          }
          fc.copy(
            dimLookups = fc.dimLookups :+ ((rawFk, dimKeyPlan)),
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
            val semi = Join(
              factSide,
              Project(Seq(dKey), dimSide),
              LeftSemi,
              Some(EqualTo(fKey, dKey)),
              JoinHint.NONE)
            SplitLookupLeft(semi, fKey, dKey, dimSide, outerColsOpt)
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
    def rejects(e: Expression): Boolean = e match {
      case IsNotNull(a: Attribute) => a.exprId == target.exprId
      case b: BinaryComparison =>
        b.children.exists {
          case a: Attribute => a.exprId == target.exprId
          case Cast(a: Attribute, _, _, _) => a.exprId == target.exprId
          case _ => false
        }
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

  private def sameDimLookup(
      a: (ExprId, LogicalPlan),
      b: (ExprId, LogicalPlan)): Boolean =
    a._1 == b._1 && a._2.sameResult(b._2)

  private def tryFoldJoin(j: Join): Option[LogicalPlan] = j match {
    case Join(left, right, Inner, Some(cond), JoinHint.NONE) if j.duplicateResolved =>
      val (effectiveLeftOpt, splitOpt) = extractFactChain(left) match {
        case Some(fc) => (Some((left, fc)), None)
        case None =>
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
        lRawGroupKey <- rRawToLRaw.get(rRawGroupKey.exprId)
        if splitOpt.forall(sp =>
          leftChain.outToRawFact.get(sp.factKeyAttr.exprId).exists(_.exprId == lRawGroupKey.exprId))
        rRawMeasure <- rightChain.outToRawFact.get(rMeasureIn.exprId)
        lRawMeasure <- rRawToLRaw.get(rRawMeasure.exprId)
        lMeasureOut <- leftChain.rawFactToOut.get(lRawMeasure.exprId)
        // Map any outer projection aliases on `left` back to `winChild` attributes when split.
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
        // When `splitOpt` is active, residuals inside the pre-rejoin Filter can only reference
        // `winChild.output` + `thrAlias` + `rGroupOut` (any `dimKeyAttr` maps to `winPartAttr`).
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
    prepared.transformUp {
      case j: Join => tryFoldJoin(j).getOrElse(j)
    }
  }
}
