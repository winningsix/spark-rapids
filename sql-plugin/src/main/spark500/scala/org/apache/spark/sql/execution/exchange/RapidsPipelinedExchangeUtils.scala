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

import com.nvidia.spark.rapids.RapidsConf

import org.apache.spark.SparkEnv
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, AttributeReference, AttributeSet, Cast, EqualTo, Expression, GreaterThan, GreaterThanOrEqual, InSubquery, IsNotNull, LessThan, LessThanOrEqual, Literal, SortOrder, SubqueryExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, BitOrAgg, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Intersect, Join, JoinHint, LogicalPlan, Project, Union}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, Partitioning}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution._
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.reuse.ReuseExchangeAndSubquery
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec, SerializeConcatHostBuffersDeserializeBatch}
import org.apache.spark.sql.rapids.shims.{PipelinedShuffleShims, StreamingStageGroup}
import org.apache.spark.sql.types.{ByteType, IntegerType, IntegralType, LongType, ShortType, StringType}

/**
 * Row-outputting result wrapper mirroring Spark's `PipelinedShuffleResultExec` for the
 * non-AQE `DistributedPipelinedShuffle` path when prepared receive service is off:
 * full-result actions (`executeCollect` / `executeCollectIterator`) run the GPU pipelined
 * plan, whereas partial reads (`take`, `head`, `rdd`) run the regular GPU plan.
 */
case class GpuPipelinedShuffleResultExec(
    child: SparkPlan,
    exchangeIds: Set[Int]) extends UnaryExecNode {

  override def supportsColumnar: Boolean = false
  override def output: Seq[Attribute] = child.output
  override def outputOrdering: Seq[SortOrder] = child.outputOrdering
  override def outputPartitioning: Partitioning = child.outputPartitioning

  @transient private lazy val fullInput: SparkPlan =
    RapidsPipelinedExchangeUtils.markGpuCandidatesPipelined(child, exchangeIds)

  private def collectPlan(): SparkPlan = {
    val id = sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
    if (id == null || exchangeIds.isEmpty) {
      child
    } else {
      val qe = SQLExecution.getQueryExecution(id.toLong)
      if (qe == null || !(qe.executedPlan eq this)) {
        child
      } else {
        val selected = StreamingStageGroupPlanning.annotate(fullInput.clone())
        selected.setTagValue(DistributedPipelinedShuffle.ownsShuffles, ())
        SQLExecution.updatePhysicalPlan(id.toLong, qe.withExecutedPlan(selected))
        selected
      }
    }
  }

  override def executeCollect(): Array[InternalRow] =
    StreamingStageGroupRecovery.run(collectPlan())(_.executeCollect())

  override private[spark] def executeCollectIterator(): (Long, Iterator[InternalRow]) = {
    val plan = if (child.isInstanceOf[TakeOrderedAndProjectExec]) child else collectPlan()
    StreamingStageGroupRecovery.run(plan)(_.executeCollectIterator())
  }

  override def executeTake(n: Int): Array[InternalRow] =
    StreamingStageGroupRecovery.run(child)(_.executeTake(n))

  override def executeTail(n: Int): Array[InternalRow] =
    StreamingStageGroupRecovery.run(child)(_.executeTail(n))

  override protected def doExecute(): RDD[InternalRow] = child.execute()

  override protected def withNewChildInternal(newChild: SparkPlan): SparkPlan =
    copy(child = newChild)
}

object RapidsPipelinedExchangeUtils {
  private val gpuCandidateIdTag = TreeNodeTag[Int]("rapids.gpu.batchPipelinedCandidateId")
  private val gpuResultIdsTag = TreeNodeTag[Set[Int]]("rapids.gpu.batchPipelinedResultIds")
  private val clusterSlotAdmissionLock = new Object()
  private val PENDING_RESERVATION_TTL_MS: Long = 400L
  private case class PendingCharge(
      created: Long,
      tasks: Int,
      key: Int,
      execution: Option[String],
      owner: Thread)

  private[sql] final class PendingReservations {
    private val charges = new java.util.ArrayDeque[PendingCharge]()

    def clear(): Unit = synchronized {
      charges.clear()
    }

    private def prune(now: Long): Unit = {
      while (!charges.isEmpty && now - charges.peekFirst().created > PENDING_RESERVATION_TTL_MS) {
        charges.removeFirst()
      }
    }

    def register(tasks: Int, now: Long): Unit = synchronized {
      prune(now)
      var remaining = tasks
      while (remaining > 0 && !charges.isEmpty) {
        val charge = charges.removeFirst()
        if (charge.tasks > remaining) {
          charges.addFirst(charge.copy(tasks = charge.tasks - remaining))
        }
        remaining -= charge.tasks
      }
    }

    def reserve(key: Int, tasks: Int, execution: Option[String], now: Long): Unit = synchronized {
      prune(now)
      charges.addLast(PendingCharge(now, tasks, key, execution, Thread.currentThread()))
    }

    def otherDemand(keys: Set[Int], execution: Option[String], now: Long): Int = synchronized {
      prune(now)
      var total = 0
      val it = charges.iterator()
      while (it.hasNext) {
        val charge = it.next()
        // AQE prepares a temporary regular exchange to probe its stage cache. The
        // enclosing stage prepares the same child again on the same thread. Do
        // not discount another action or a concurrent subquery sharing that key.
        if (execution.isDefined && charge.execution == execution &&
            (charge.owner eq Thread.currentThread()) && keys.contains(charge.key)) {
          it.remove()
        } else {
          total += charge.tasks
        }
      }
      total
    }
  }

  private val pending = new PendingReservations

  def clearPendingReservations(): Unit = pending.clear()

  def onDriverPipelinedShuffleRegistered(tasks: Int): Unit =
    pending.register(tasks, System.currentTimeMillis())

  private def currentClusterInFlightConsumerTasks(
      keys: Set[Int],
      execution: Option[String]): Int = {
    // Query the coordinator outside the pending lock to avoid lock inversion on registration.
    val live = org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
      .currentActiveConsumerTaskDemand
    live + pending.otherDemand(keys, execution, System.currentTimeMillis())
  }

  def reuseKey(s: ShuffleExchangeExec): Int = s.pipelinedReuseKey

  def copyCandidateTag(cpu: ShuffleExchangeExec, gpu: GpuShuffleExchangeExec): Unit = {
    cpu.getTagValue(DistributedPipelinedShuffle.candidate).foreach { candId =>
      gpu.setTagValue(gpuCandidateIdTag, candId)
    }
  }

  def markGpuCandidatesPipelined(plan: SparkPlan, ids: Set[Int]): SparkPlan = {
    val marked = plan.transformDown {
      case g: GpuShuffleExchangeExec
          if !g.pipelined && g.getTagValue(gpuCandidateIdTag).exists(ids.contains) =>
        g.withPipelinedShuffle
    }
    // Non-AQE candidates only become pipelined here, after the initial admission pass.
    val admitted = capConnectedPipelinedGroups(marked, ids, memoryOnly = true)
    StreamingStageGroupPlanning.annotate(syncMultiplicityAndReplay(admitted))
  }

  /**
   * Run Spark's batch pipelined-shuffle selection rules on the CPU plan before `GpuOverrides`
   * replaces `ShuffleExchangeExec` nodes in non-AQE mode (where `ApplyColumnarRules` runs ahead
   * of `EnablePipelinedShuffle` and `DistributedPipelinedShuffle` in `QueryExecution`).
   */
  private def isUcxPipelinedEligible(plan: SparkPlan, conf: SQLConf): Boolean = {
    conf.getConf(SQLConf.DISTRIBUTED_PIPELINED_SHUFFLE_ENABLED) &&
      Option(SparkEnv.get).exists { env =>
        env.pipelinedShuffleManager != null &&
          env.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]
      } &&
      !plan.exists(_.logicalLink.exists(_.isStreaming))
  }

  /**
   * Runs inside `GpuQueryStagePrepOverrides` immediately BEFORE `AQEEnablePipelinedShuffle` on a
   * distributed GPU cluster. Tags multi-consumer / CTE-reused shuffle subtrees, small (`< 128 MiB`)
   * leaf dimension shuffles, and `UnionExec` child shuffles with `MATERIALIZE_FOR_REUSE` so
   * `AQEEnablePipelinedShuffle` leaves them regular and AQE wraps them in `ShuffleQueryStageExec`
   * (enabling `stageCache` CTE deduplication in TPC-DS Q14/Q23/Q4/Q11, AQE partition coalescing,
   * and dynamic `BroadcastHashJoin` conversion).
   */
  private val HEAVY_LOCAL_SORT_MIN_BYTES: BigInt = BigInt(2L * 1024L * 1024L * 1024L)

  private def tagExchangesForMaterialization(
      root: SparkPlan,
      targetCanons: Set[SparkPlan]): Unit = {
    val tag = EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE
    def walk(
        node: SparkPlan,
        ancestorLinks: List[org.apache.spark.sql.catalyst.plans.logical.LogicalPlan]): Unit = {
      val nextLinks = node.logicalLink match {
        case Some(lp) if !ancestorLinks.exists(_ eq lp) => lp :: ancestorLinks
        case _ => ancestorLinks
      }
      node match {
        case s: ShuffleExchangeExec if targetCanons.contains(s.canonicalized) =>
          s.logicalLink match {
            case Some(lp) =>
              lp.setTagValue(tag, true)
            case None =>
              val childLpOpt = s.child.collectFirst {
                case p if p.logicalLink.isDefined => p.logicalLink.get
              }
              childLpOpt.foreach { clp =>
                if (!ancestorLinks.exists(_ eq clp)) {
                  clp.setTagValue(tag, true)
                  s.setLogicalLink(clp)
                }
              }
          }
        case _ =>
      }
      node.children.foreach(walk(_, nextLinks))
      node.subqueries.foreach(walk(_, Nil))
    }
    walk(root, Nil)
  }

  private val TINY_PROBE_BLOOM_ELIDE_MAX_BYTES: Long = 16L * 1024L * 1024L
  private val SMALL_BCAST_AGG_SCAN_MAX_BYTES: Long = 32L * 1024L * 1024L
  private val HUGE_FACT_BCAST_FLIP_MIN_BYTES: Long = 8L * 1024L * 1024L * 1024L
  private val HIGH_ARITY_AGG_ELIDE_SCAN_MIN_BYTES: Long = 256L * 1024L * 1024L

  private def smallPureScanSubtreeBytes(node: SparkPlan, maxBytes: Long): Option[Long] = {
    var hasJoinOrExch = false
    var totalScanBytes = 0L
    var scanCount = 0
    def visit(p: SparkPlan): Unit = p match {
      case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec
          if sqs.isMaterialized =>
        val szBig = sqs.getRuntimeStatistics.sizeInBytes
        if (szBig < 0 || szBig > maxBytes || totalScanBytes + szBig.toLong > maxBytes) {
          hasJoinOrExch = true
        } else {
          totalScanBytes += szBig.toLong
          scanCount += 1
        }
      case _: Exchange |
           _: org.apache.spark.sql.execution.joins.BaseJoinExec |
           _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
        hasJoinOrExch = true
      case fs: FileSourceScanExec =>
        val sz = fs.relation.location.sizeInBytes
        if (sz <= 0L || totalScanBytes + sz > maxBytes) {
          hasJoinOrExch = true
        } else {
          totalScanBytes += sz
          scanCount += 1
        }
      case other =>
        other.children.foreach(visit)
    }
    visit(node)
    if (!hasJoinOrExch && scanCount > 0 && totalScanBytes <= maxBytes) {
      Some(totalScanBytes)
    } else {
      None
    }
  }

  private def isOrderInvariantAgg(
      fn: org.apache.spark.sql.catalyst.expressions.aggregate.AggregateFunction): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.aggregate._
    import org.apache.spark.sql.types.{DecimalType, IntegralType}
    fn match {
      case _: Max | _: Min | _: Count | _: BitOrAgg | _: BitAndAgg => true
      case s: Sum =>
        IntegralType.acceptsType(s.dataType) || s.dataType.isInstanceOf[DecimalType]
      case avg: Average =>
        avg.dataType.isInstanceOf[DecimalType]
      case _ => false
    }
  }

  private def collapseSmallDistinctAggToCoalesce1(
      node: SparkPlan,
      maxBytes: Long): SparkPlan = node match {
    case f @ FilterExec(cond, ch) if cond.deterministic =>
      val nc = collapseSmallDistinctAggToCoalesce1(ch, maxBytes)
      if (nc eq ch) f else {
        val u = f.copy(child = nc)
        u.copyTagsFrom(f)
        u
      }
    case p @ ProjectExec(cols, ch) if cols.forall(_.deterministic) =>
      val nc = collapseSmallDistinctAggToCoalesce1(ch, maxBytes)
      if (nc eq ch) p else {
        val u = p.copy(child = nc)
        u.copyTagsFrom(p)
        u
      }
    case aggFinal: org.apache.spark.sql.execution.aggregate.BaseAggregateExec
        if !aggFinal.isStreaming &&
           aggFinal.groupingExpressions.nonEmpty &&
           aggFinal.aggregateExpressions.forall(ae =>
             ae.mode == org.apache.spark.sql.catalyst.expressions.aggregate.Final &&
               ae.filter.isEmpty && !ae.isDistinct && isOrderInvariantAgg(ae.aggregateFunction)) =>
      aggFinal.child match {
        case ex: ShuffleExchangeExec
            if ex.shuffleOrigin == ENSURE_REQUIREMENTS =>
          ex.child match {
            case aggPart: org.apache.spark.sql.execution.aggregate.BaseAggregateExec
                if !aggPart.isStreaming &&
                   aggFinal.groupingExpressions == aggPart.groupingExpressions &&
                   aggFinal.aggregateExpressions.length == aggPart.aggregateExpressions.length &&
                   aggPart.aggregateExpressions.forall(ae =>
                     ae.mode == org.apache.spark.sql.catalyst.expressions.aggregate.Partial &&
                       ae.filter.isEmpty && !ae.isDistinct &&
                       isOrderInvariantAgg(ae.aggregateFunction)) &&
                   smallPureScanSubtreeBytes(aggPart.child, maxBytes).isDefined =>
              val hasInnerAgg = aggPart.child.exists(
                _.isInstanceOf[org.apache.spark.sql.execution.aggregate.BaseAggregateExec])
              val cand = if (!hasInnerAgg) {
                val coal = CoalesceExec(1, aggPart.child)
                val newPart = aggPart.withNewChildren(Seq(coal))
                newPart.copyTagsFrom(aggPart)
                val newFinal = aggFinal.withNewChildren(Seq(newPart))
                newFinal.copyTagsFrom(aggFinal)
                newFinal
              } else {
                val coal = CoalesceExec(1, aggPart)
                val newFinal = aggFinal.withNewChildren(Seq(coal))
                newFinal.copyTagsFrom(aggFinal)
                newFinal
              }
              if (ValidateRequirements.validate(cand)) cand else node
            case _ =>
              node
          }
        case _ =>
          node
      }
    case _ =>
      node
  }

  private def maxRawFactScanBytes(node: SparkPlan): Long = node match {
    case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
         _: BroadcastExchangeLike => 0L
    case fs: FileSourceScanExec => fs.relation.location.sizeInBytes
    case other => other.children.map(maxRawFactScanBytes).foldLeft(0L)(math.max)
  }

  private def hasSelectiveFilterInSparkPlan(node: SparkPlan): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.{And, Expression, IsNotNull}
    def isSelective(e: Expression): Boolean = e match {
      case And(l, r) => isSelective(l) || isSelective(r)
      case _: IsNotNull => false
      case _ => true
    }
    node match {
      case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
        hasSelectiveFilterInSparkPlan(bqs.plan)
      case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
        hasSelectiveFilterInSparkPlan(sqs.plan)
      case ReusedExchangeExec(_, ch) =>
        hasSelectiveFilterInSparkPlan(ch)
      case FilterExec(cond, ch) =>
        isSelective(cond) || hasSelectiveFilterInSparkPlan(ch)
      case gf: com.nvidia.spark.rapids.GpuFilterExec =>
        isSelective(gf.condition) || hasSelectiveFilterInSparkPlan(gf.child)
      case other =>
        other.children.exists(hasSelectiveFilterInSparkPlan)
    }
  }

  private def flipLargeFactBuildBroadcastJoins(plan: SparkPlan): SparkPlan = {
    val bcThreshold = plan.conf.autoBroadcastJoinThreshold
    if (bcThreshold <= 0L) {
      plan
    } else {
      import org.apache.spark.sql.catalyst.expressions.BindReferences
      import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
      import org.apache.spark.sql.catalyst.plans.Inner
      import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, HashedRelationBroadcastMode}

      def fitsBroadcastPartner(side: SparkPlan): Boolean = {
        val cboSz = side.logicalLink.map(_.stats.sizeInBytes)
          .filter(s => s > 0 && s < MAX_REASONABLE_SCAN_BYTES)
        val leafEst = estimatedPlanBytes(side)
        val est = cboSz.map(_.min(leafEst)).getOrElse(leafEst)
        est >= 0 && est <= BigInt(bcThreshold)
      }

      plan.transformUp {
        case bhj: BroadcastHashJoinExec
            if bhj.joinType == Inner &&
               !bhj.isNullAwareAntiJoin &&
               !bhj.isSkewJoin =>
          (bhj.buildSide, bhj.left, bhj.right) match {
            case (
                BuildRight,
                left,
                BroadcastExchangeExec(HashedRelationBroadcastMode(_, false), rightChild))
                if !left.isInstanceOf[BroadcastExchangeLike] &&
                   maxRawFactScanBytes(rightChild) >= HUGE_FACT_BCAST_FLIP_MIN_BYTES &&
                   maxRawFactScanBytes(rightChild) >= maxRawFactScanBytes(left) * 8L &&
                   !hasSelectiveFilterInSparkPlan(rightChild) &&
                   hasSelectiveFilterInSparkPlan(left) &&
                   fitsBroadcastPartner(left) =>
              val boundKeys = BindReferences.bindReferences(
                bhj.leftKeys.map(_.canonicalized), left.output)
              val newLeftBc = BroadcastExchangeExec(
                HashedRelationBroadcastMode(boundKeys, false), left)
              val u = bhj.copy(buildSide = BuildLeft, left = newLeftBc, right = rightChild)
              u.copyTagsFrom(bhj)
              u
            case (
                BuildLeft,
                BroadcastExchangeExec(HashedRelationBroadcastMode(_, false), leftChild),
                right)
                if !right.isInstanceOf[BroadcastExchangeLike] &&
                   maxRawFactScanBytes(leftChild) >= HUGE_FACT_BCAST_FLIP_MIN_BYTES &&
                   maxRawFactScanBytes(leftChild) >= maxRawFactScanBytes(right) * 8L &&
                   !hasSelectiveFilterInSparkPlan(leftChild) &&
                   hasSelectiveFilterInSparkPlan(right) &&
                   fitsBroadcastPartner(right) =>
              val boundKeys = BindReferences.bindReferences(
                bhj.rightKeys.map(_.canonicalized), right.output)
              val newRightBc = BroadcastExchangeExec(
                HashedRelationBroadcastMode(boundKeys, false), right)
              val u = bhj.copy(buildSide = BuildRight, left = leftChild, right = newRightBc)
              u.copyTagsFrom(bhj)
              u
            case _ =>
              bhj
          }
      }
    }
  }

  /**
   * Elide 4+-key `Complete` `Sum` aggregates pushed right above >= 256 MiB fact scans when their
   * aggregate result columns feed exclusively into an ancestor `Sum` aggregate (by associativity
   * of `Sum`, e.g. TPC-DS Q78's `(customer_sk, item_sk, sold_date_sk, ticket_number)` 1:1 primary
   * key hash aggregates, avoiding multi-GB GPU hash-table allocations and VRAM spill).
   */
  private def elideLinearHighArityPushedAggregates(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Sum}
    import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
    import org.apache.spark.sql.execution.joins.BaseJoinExec

    def mapSumTargetIdsThroughProject(
        projList: Seq[NamedExpression],
        sumIds: Set[ExprId]): Set[ExprId] = {
      if (sumIds.isEmpty) {
        Set.empty
      } else {
        val usedElsewhere = mutable.HashSet.empty[ExprId]
        val forwarded = mutable.HashSet.empty[ExprId]
        projList.foreach {
          case a @ Alias(ch: AttributeReference, _) if sumIds.contains(a.exprId) =>
            forwarded += ch.exprId
          case attr: AttributeReference if sumIds.contains(attr.exprId) =>
            forwarded += attr.exprId
          case other =>
            other.references.foreach(r => usedElsewhere += r.exprId)
        }
        (forwarded -- usedElsewhere).toSet
      }
    }

    def rewrite(node: SparkPlan, sumOnlyIds: Set[ExprId]): SparkPlan = node match {
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
        node
      case agg: BaseAggregateExec
          if agg.groupingExpressions.length >= 4 &&
             agg.groupingExpressions.forall(_.isInstanceOf[AttributeReference]) &&
             agg.aggregateExpressions.nonEmpty &&
             agg.aggregateExpressions.forall { ae =>
               ae.mode == Complete &&
                 !ae.isDistinct &&
                 ae.filter.isEmpty &&
                 ae.aggregateFunction.isInstanceOf[Sum]
             } &&
             maxRawFactScanBytes(agg.child) >= HIGH_ARITY_AGG_ELIDE_SCAN_MIN_BYTES =>
        val aggOutExprs = agg.resultExpressions.drop(agg.groupingExpressions.length)
        if (aggOutExprs.nonEmpty && aggOutExprs.forall(ne => sumOnlyIds.contains(ne.exprId))) {
          val resIdToInput = agg.aggregateExpressions.map { ae =>
            ae.resultId -> ae.aggregateFunction.children.head
          }.toMap
          val mappedExprs = agg.resultExpressions.map { re =>
            re.transformUp {
              case a: Attribute if resIdToInput.contains(a.exprId) =>
                val raw = resIdToInput(a.exprId)
                if (raw.dataType == a.dataType) raw else Cast(raw, a.dataType)
            }.asInstanceOf[NamedExpression]
          }
          val nc = rewrite(agg.child, Set.empty)
          val u = ProjectExec(mappedExprs, nc)
          u.copyTagsFrom(agg)
          u
        } else {
          val childSumIds = agg.aggregateExpressions.collect {
            case ae
                if !ae.isDistinct &&
                   ae.filter.isEmpty &&
                   ae.aggregateFunction.isInstanceOf[Sum] =>
              ae.aggregateFunction.children.head match {
                case a: AttributeReference => Some(a.exprId)
                case _ => None
              }
          }.flatten.toSet
          val nonSumRefs = agg.groupingExpressions.flatMap(_.references.map(_.exprId)).toSet
          val nc = rewrite(agg.child, childSumIds -- nonSumRefs)
          if (nc eq agg.child) agg else {
            val u = agg.withNewChildren(Seq(nc))
            u.copyTagsFrom(agg)
            u
          }
        }
      case agg: BaseAggregateExec =>
        val childSumIds = agg.aggregateExpressions.collect {
          case ae
              if !ae.isDistinct &&
                 ae.filter.isEmpty &&
                 ae.aggregateFunction.isInstanceOf[Sum] =>
            ae.aggregateFunction.children.head match {
              case a: AttributeReference => Some(a.exprId)
              case _ => None
            }
        }.flatten.toSet
        val otherRefs = (
          agg.groupingExpressions.flatMap(_.references) ++
            agg.aggregateExpressions.filterNot { ae =>
              !ae.isDistinct && ae.filter.isEmpty && ae.aggregateFunction.isInstanceOf[Sum]
            }.flatMap(_.references)
        ).map(_.exprId).toSet
        val nc = rewrite(agg.child, childSumIds -- otherRefs)
        if (nc eq agg.child) agg else {
          val u = agg.withNewChildren(Seq(nc))
          u.copyTagsFrom(agg)
          u
        }
      case p @ ProjectExec(projList, child) =>
        val nc = rewrite(child, mapSumTargetIdsThroughProject(projList, sumOnlyIds))
        if (nc eq child) p else {
          val u = ProjectExec(projList, nc)
          u.copyTagsFrom(p)
          u
        }
      case f @ FilterExec(cond, child) =>
        val condIds = cond.references.map(_.exprId).toSet
        val nc = rewrite(child, sumOnlyIds -- condIds)
        if (nc eq child) f else {
          val u = FilterExec(cond, nc)
          u.copyTagsFrom(f)
          u
        }
      case j: BaseJoinExec =>
        val joinRefs = j.expressions.flatMap(_.references.map(_.exprId)).toSet
        val safeIds = sumOnlyIds -- joinRefs
        val lIds = safeIds.filter(id => j.left.outputSet.exists(_.exprId == id))
        val rIds = safeIds.filter(id => j.right.outputSet.exists(_.exprId == id))
        val nl = rewrite(j.left, lIds)
        val nr = rewrite(j.right, rIds)
        if ((nl eq j.left) && (nr eq j.right)) j else {
          val u = j.withNewChildren(Seq(nl, nr))
          u.copyTagsFrom(j)
          u
        }
      case s @ SortExec(sortOrder, _, child, _) =>
        val ordIds = sortOrder.flatMap(_.references.map(_.exprId)).toSet
        val nc = rewrite(child, sumOnlyIds -- ordIds)
        if (nc eq child) s else {
          val u = s.copy(child = nc)
          u.copyTagsFrom(s)
          u
        }
      case e: ShuffleExchangeExec =>
        val partIds = e.outputPartitioning match {
          case hp: org.apache.spark.sql.catalyst.plans.physical.HashPartitioning =>
            hp.expressions.flatMap(_.references.map(_.exprId)).toSet
          case _ =>
            e.expressions.flatMap(_.references.map(_.exprId)).toSet
        }
        val nc = rewrite(e.child, sumOnlyIds -- partIds)
        if (nc eq e.child) e else {
          val u = e.withNewChildren(Seq(nc))
          u.copyTagsFrom(e)
          u
        }
      case other =>
        var changed = false
        val newChildren = other.children.map { ch =>
          val nc = rewrite(ch, Set.empty)
          if (nc ne ch) changed = true
          nc
        }
        if (!changed) other else {
          val u = other.withNewChildren(newChildren)
          u.copyTagsFrom(other)
          u
        }
    }

    rewrite(plan, Set.empty)
  }

  private def isBloomFilterScalarSubquery(subExec: BaseSubqueryExec): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.BloomFilterAggregate
    import org.apache.spark.sql.execution.aggregate.BaseAggregateExec

    def unwrapSubPlan(b: BaseSubqueryExec): Option[SparkPlan] = b match {
      case ReusedSubqueryExec(inner) => unwrapSubPlan(inner)
      case SubqueryExec(_, aqe: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec, _) =>
        Some(aqe.inputPlan)
      case SubqueryExec(_, raw, _) =>
        Some(raw)
      case _ => None
    }

    def checkAgg(p: SparkPlan): Boolean = p match {
      case agg: BaseAggregateExec
          if agg.groupingExpressions.isEmpty && agg.aggregateExpressions.length == 1 =>
        agg.aggregateExpressions.head.aggregateFunction.isInstanceOf[BloomFilterAggregate] ||
          checkAgg(agg.child)
      case ShuffleExchangeExec(_, child, _, _, _) => checkAgg(child)
      case ProjectExec(_, child) => checkAgg(child)
      case WholeStageCodegenExec(child) => checkAgg(child)
      case InputAdapter(child) => checkAgg(child)
      case _ => false
    }

    unwrapSubPlan(subExec).exists(checkAgg)
  }

  private def underlyingTinyFileScanBytes(node: SparkPlan): Option[Long] = node match {
    case scan: FileSourceScanExec =>
      val sz = scan.relation.location.sizeInBytes
      if (sz > 0L && sz <= TINY_PROBE_BLOOM_ELIDE_MAX_BYTES) Some(sz) else None
    case FilterExec(_, child) => underlyingTinyFileScanBytes(child)
    case ProjectExec(_, child) => underlyingTinyFileScanBytes(child)
    case _ => None
  }

  // A single task serializes the scan partitions. Charge Spark's file open cost
  // for each additional file, retaining the original limit for a single file.
  // Avoid enumerating files for relations already over the size limit.
  private[sql] def fitsBroadcastTask(bytes: Long, openCost: Long, files: => Int): Boolean = {
    val limit = 32L * 1024L * 1024L
    bytes > 0 && bytes < limit &&
      (openCost == 0 || BigInt(bytes) + BigInt(openCost) * math.max(0, files - 1) < limit)
  }

  // The exchange consumes every partition and supplies its own distribution. Keep
  // coalesce above the entire scan pipeline so filters stay eligible for pushdown.
  // Use the full relation size, never a selectivity estimate or a compressed
  // intermediate shuffle size. Do not cross joins, aggregates or other exchanges.
  private[sql] def coalesceSmallBroadcastScan(plan: SparkPlan): SparkPlan = {
    def eligible(node: SparkPlan): Boolean = node match {
      case scan: FileSourceScanExec if scan.relation.fileFormat.isInstanceOf[ParquetFileFormat] =>
        val index = scan.relation.location
        fitsBroadcastTask(index.sizeInBytes, scan.conf.filesOpenCostInBytes, {
          // Only count cached listings. Asking other file indexes for paths may
          // trigger a new metadata job during adaptive planning.
          index match {
            case cached: org.apache.spark.sql.execution.datasources.InMemoryFileIndex =>
              cached.allFiles().size
            case _ => 1
          }
        })
      case FilterExec(condition, child) => condition.deterministic && eligible(child)
      case ProjectExec(columns, child) => columns.forall(_.deterministic) && eligible(child)
      case _ => false
    }
    if (RapidsConf.COALESCE_SMALL_BROADCAST_SCAN.get(plan.conf) && eligible(plan)) {
      // Coalesce alone still opens every split in sequence. Mark only this copy of
      // the build branch since another consumer can share the original scan.
      val build = plan.clone()
      build.foreach {
        case scan: FileSourceScanExec =>
          scan.setTagValue(org.apache.spark.sql.rapids.GpuFileSourceScanExec
            .singleTaskBroadcast, ())
        case _ =>
      }
      CoalesceExec(1, build)
    } else {
      plan
    }
  }

  private def elideTinyScanBloomSubqueries(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
    import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, ShuffledHashJoinExec, SortMergeJoinExec}

    def extractProbeAttr(valExpr: Expression): Option[AttributeReference] = valExpr match {
      case XxHash64(Seq(a: AttributeReference), _) => Some(a)
      case XxHash64(Seq(Cast(a: AttributeReference, _, _, _)), _) => Some(a)
      case _ => None
    }

    val subMemo = new java.util.IdentityHashMap[BaseSubqueryExec, BaseSubqueryExec]()
    def rewriteSub(sub: BaseSubqueryExec): BaseSubqueryExec = {
      val cached = subMemo.get(sub)
      if (cached != null) {
        cached
      } else {
        val res = sub match {
          case rs @ ReusedSubqueryExec(inner) =>
            val t = rewriteSub(inner)
            if (t eq inner) rs else {
              val u = ReusedSubqueryExec(t)
              u.copyTagsFrom(rs)
              u
            }
          case se @ SubqueryExec(name, child, maxNumRows)
              if !child.isInstanceOf[
                org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec] =>
            val nc = walk(child, Set.empty)
            if (nc eq child) se else {
              val u = SubqueryExec(name, nc, maxNumRows)
              u.copyTagsFrom(se)
              u
            }
          case other => other
        }
        subMemo.put(sub, res)
        res
      }
    }

    def mapKeysThroughProject(
        projList: Seq[NamedExpression],
        keys: Set[ExprId]): Set[ExprId] = {
      if (keys.isEmpty) {
        keys
      } else {
        val out = mutable.HashSet.empty[ExprId]
        projList.foreach {
          case a @ Alias(ch: AttributeReference, _) if keys.contains(a.exprId) =>
            out += ch.exprId
          case attr: AttributeReference if keys.contains(attr.exprId) =>
            out += attr.exprId
          case _ =>
        }
        out.toSet
      }
    }

    def joinChildKeys(
        joinType: org.apache.spark.sql.catalyst.plans.JoinType,
        lKeys: Seq[Expression],
        rKeys: Seq[Expression],
        parentKeys: Set[ExprId]): (Set[ExprId], Set[ExprId]) = joinType match {
      case Inner =>
        val lDirect = lKeys.collect { case a: AttributeReference => a.exprId }.toSet
        val rDirect = rKeys.collect { case a: AttributeReference => a.exprId }.toSet
        var lPropagated = parentKeys ++ lDirect
        var rPropagated = parentKeys ++ rDirect
        lKeys.zip(rKeys).foreach {
          case (la: AttributeReference, ra: AttributeReference) =>
            if (lPropagated.contains(la.exprId)) rPropagated += ra.exprId
            if (rPropagated.contains(ra.exprId)) lPropagated += la.exprId
          case _ =>
        }
        (lPropagated, rPropagated)
      case LeftSemi =>
        val lDirect = lKeys.collect { case a: AttributeReference => a.exprId }.toSet
        (parentKeys ++ lDirect, Set.empty)
      case _ =>
        (Set.empty, Set.empty)
    }

    def walk(node: SparkPlan, enforcedKeys: Set[ExprId]): SparkPlan = {
      val rewrittenNode = node match {
        case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          node
        case bhj: BroadcastHashJoinExec =>
          val (lk, rk) = joinChildKeys(bhj.joinType, bhj.leftKeys, bhj.rightKeys, enforcedKeys)
          val nl = walk(bhj.left, lk)
          val nr = walk(bhj.right, rk)
          if ((nl eq bhj.left) && (nr eq bhj.right)) bhj else {
            val u = bhj.copy(left = nl, right = nr)
            u.copyTagsFrom(bhj)
            u
          }
        case shj: ShuffledHashJoinExec =>
          val (lk, rk) = joinChildKeys(shj.joinType, shj.leftKeys, shj.rightKeys, enforcedKeys)
          val nl = walk(shj.left, lk)
          val nr = walk(shj.right, rk)
          if ((nl eq shj.left) && (nr eq shj.right)) shj else {
            val u = shj.copy(left = nl, right = nr)
            u.copyTagsFrom(shj)
            u
          }
        case smj: SortMergeJoinExec =>
          val (lk, rk) = joinChildKeys(smj.joinType, smj.leftKeys, smj.rightKeys, enforcedKeys)
          val nl = walk(smj.left, lk)
          val nr = walk(smj.right, rk)
          if ((nl eq smj.left) && (nr eq smj.right)) smj else {
            val u = smj.copy(left = nl, right = nr)
            u.copyTagsFrom(smj)
            u
          }
        case p @ ProjectExec(projList, child) =>
          val nc = walk(child, mapKeysThroughProject(projList, enforcedKeys))
          if (nc eq child) p else {
            val u = ProjectExec(projList, nc)
            u.copyTagsFrom(p)
            u
          }
        case f @ FilterExec(cond, child) =>
          val nc = walk(child, enforcedKeys)
          val canCheckBloom = enforcedKeys.nonEmpty && underlyingTinyFileScanBytes(nc).isDefined
          if (canCheckBloom && cond.exists(_.isInstanceOf[BloomFilterMightContain])) {
            def splitConj(e: Expression): Seq[Expression] = e match {
              case And(l, r) => splitConj(l) ++ splitConj(r)
              case other => Seq(other)
            }
            var strippedAny = false
            val mappedConj = splitConj(cond).map {
              case BloomFilterMightContain(
                  org.apache.spark.sql.execution.ScalarSubquery(subPlan, _),
                  valExpr)
                  if isBloomFilterScalarSubquery(subPlan) &&
                     extractProbeAttr(valExpr).exists(a => enforcedKeys.contains(a.exprId)) =>
                strippedAny = true
                IsNotNull(extractProbeAttr(valExpr).get)
              case other => other
            }
            if (strippedAny) {
              val deduped = mappedConj.foldLeft(Vector.empty[Expression]) { (acc, c) =>
                if (acc.exists(_.semanticEquals(c))) acc else acc :+ c
              }
              val newCond = deduped.reduceLeftOption(And).getOrElse(Literal.TrueLiteral)
              val u = FilterExec(newCond, nc)
              u.copyTagsFrom(f)
              u
            } else if (nc eq child) {
              f
            } else {
              val u = FilterExec(cond, nc)
              u.copyTagsFrom(f)
              u
            }
          } else if (nc eq child) {
            f
          } else {
            val u = FilterExec(cond, nc)
            u.copyTagsFrom(f)
            u
          }
        case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
          val gResults = agg.resultExpressions.take(agg.groupingExpressions.length)
          val gSet = agg.groupingExpressions.zip(gResults).collect {
            case (ga: AttributeReference, ra: NamedExpression)
                if enforcedKeys.contains(ra.exprId) =>
              ga.exprId
          }.toSet
          val nc = walk(agg.child, gSet)
          if (nc eq agg.child) agg else {
            val u = agg.withNewChildren(Seq(nc))
            u.copyTagsFrom(agg)
            u
          }
        case bcEx: BroadcastExchangeExec =>
          val chKeys = enforcedKeys.filter(id => bcEx.outputSet.exists(_.exprId == id))
          val walkedChild = walk(bcEx.child, chKeys)
          val collapsedChild = coalesceSmallBroadcastScan(
            collapseSmallDistinctAggToCoalesce1(walkedChild, SMALL_BCAST_AGG_SCAN_MAX_BYTES))
          if (collapsedChild eq bcEx.child) bcEx else {
            val u = bcEx.withNewChildren(Seq(collapsedChild))
            u.copyTagsFrom(bcEx)
            u
          }
        case e: Exchange =>
          val chKeys = enforcedKeys.filter(id => e.outputSet.exists(_.exprId == id))
          val nc = walk(e.child, chKeys)
          if (nc eq e.child) e else {
            val u = e.withNewChildren(Seq(nc))
            u.copyTagsFrom(e)
            u
          }
        case s: SortExec =>
          val nc = walk(s.child, enforcedKeys)
          if (nc eq s.child) s else {
            val u = s.copy(child = nc)
            u.copyTagsFrom(s)
            u
          }
        case other =>
          var changed = false
          val newChildren = other.children.map { ch =>
            val chKeys = enforcedKeys.filter(id => ch.outputSet.exists(_.exprId == id))
            val nc = walk(ch, chKeys)
            if (nc ne ch) changed = true
            nc
          }
          if (!changed) other else {
            val u = other.withNewChildren(newChildren)
            u.copyTagsFrom(other)
            u
          }
      }
      rewrittenNode.transformExpressionsUp {
        case subExpr: ExecSubqueryExpression =>
          val ns = rewriteSub(subExpr.plan)
          if (ns eq subExpr.plan) subExpr else subExpr.withNewPlan(ns)
      }
    }

    walk(plan, Set.empty)
  }

  // Shared scans may evaluate predicates on rows previously discarded by a join
  // or another filter. Exclude computed operands, including ANSI arithmetic.
  private def safeScanFilter(e: Expression): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.{BinaryComparison, IsNull, Or}

    e match {
      case And(l, r) => safeScanFilter(l) && safeScanFilter(r)
      case Or(l, r) => safeScanFilter(l) && safeScanFilter(r)
      case IsNull(_: Attribute) | IsNotNull(_: Attribute) => true
      case c: BinaryComparison => c.left.isInstanceOf[Attribute] &&
        c.right.isInstanceOf[Literal] && isIntegralOrDateType(c.left.dataType) &&
        c.left.dataType == c.right.dataType
      case _ => false
    }
  }

  private def reduceSetInputs(
      tagged: LogicalPlan)(matches: Attribute => Expression): LogicalPlan = {
    val keys = tagged.output.dropRight(1)
    val mask = Alias(BitOrAgg(tagged.output.last).toAggregateExpression(), "_inputs")()
    val grouped = Aggregate(keys, keys :+ mask, tagged)
    Project(keys, Filter(matches(mask.toAttribute), grouped))
  }

  private def groupSetInputs(
      branches: Seq[LogicalPlan])(matches: Attribute => Expression): LogicalPlan = {
    val union = Union(branches.zipWithIndex.map { case (b, n) =>
      Project(b.output :+ Alias(Literal(1 << n), "_input_bit")(), b)
    })
    reduceSetInputs(union)(matches)
  }

  // Before Catalyst lowers distinct set operations to joins, each input still
  // exposes its full tuple in set order. One reduction can both discard duplicate
  // rows and test membership, including tuples containing nulls.
  def groupIndependentSets(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.plans.logical.{Distinct, Except, SubqueryAlias, View}

    def source(p: LogicalPlan): Option[LogicalRelation] = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => source(child)
      case Filter(_, child) => source(child)
      case alias: SubqueryAlias => source(alias.child)
      case view: View => source(view.child)
      case r: LogicalRelation if r.relation.isInstanceOf[HadoopFsRelation] &&
          r.relation.asInstanceOf[HadoopFsRelation].fileFormat.isInstanceOf[ParquetFileFormat] =>
        Some(r)
      case _ => None
    }

    // A union used as a distinct set operand contributes one membership bit,
    // regardless of which child produced a tuple or how often it occurred.
    // The final bitwise reduction makes a separate union distinct redundant.
    def operand(p: LogicalPlan): LogicalPlan = p match {
      case Distinct(u: Union) => u
      case other => other
    }

    def independent(branches: Seq[LogicalPlan]): Boolean = {
      val scans = branches.flatMap {
        case u: Union if !u.byName && !u.allowMissingCol => u.children
        case other => Seq(other)
      }
      scans.flatMap(source).map(_.canonicalized).distinct.size == scans.size
    }

    def sharedScan(
        branches: Seq[LogicalPlan],
        includeMask: Boolean): Option[LogicalPlan] = {
      import org.apache.spark.sql.catalyst.expressions.{AttributeMap, BitwiseOr, If, Or}

      val scans = branches.collect {
        case p @ Project(cols, Filter(cond, child)) if cols.forall(_.isInstanceOf[Attribute]) &&
            safeScanFilter(cond) && cond.references.subsetOf(child.outputSet) &&
            child.outputSet.size == child.output.size && source(child).isDefined =>
          (p.output, cond, child)
      }
      if (scans.size != branches.size) {
        None
      } else {
        val (keys, _, base) = scans.head
        val filters = scans.flatMap { case (cols, cond, child) =>
          val mapping = AttributeMap(child.output.zip(base.output))
          Option.when(child.sameResult(base) && cols.zip(keys).forall { case (a, k) =>
            mapping.get(a).exists(_.semanticEquals(k))
          })(cond.transformUp { case a: Attribute => mapping(a) })
        }
        Option.when(filters.size == scans.size) {
          val filtered = Filter(filters.reduceLeft(Or(_, _)), base)
          if (includeMask) {
            // A row can satisfy several filters, and different rows for one key
            // can contribute different bits. Combine both with bitwise OR.
            val bits = filters.zipWithIndex.map { case (cond, i) =>
              If(cond, Literal(1 << i), Literal(0)): Expression
            }
            val mask = Alias(bits.reduceLeft(BitwiseOr(_, _)), "_input_bit")()
            Project(keys :+ mask, filtered)
          } else {
            Project(keys, filtered)
          }
        }
      }
    }

    // SQL can nest Distinct(Union(...)) before Catalyst flattens the tree.
    // Bound the size of the combined OR even for a long chain of binary unions.
    val maxUnionBranches = 32
    def unionInputs(p: LogicalPlan): Iterator[LogicalPlan] = p match {
      case Distinct(u: Union) if !u.byName && !u.allowMissingCol =>
        u.children.iterator.flatMap(unionInputs)
      case other => Iterator.single(other)
    }

    // Inside a distinct set operation a union contributes just one bit, even for
    // UNION ALL. Combine its predicates before assigning bits so overlapping rows
    // and duplicates in different children cannot change the membership test.
    def sharedOperands(branches: Seq[LogicalPlan]): Option[LogicalPlan] = {
      val groups = branches.map(operand).map {
        case u: Union if !u.byName && !u.allowMissingCol =>
          u.children.iterator.flatMap(unionInputs).take(maxUnionBranches + 1).toList
        case other => Seq(other)
      }
      if (groups.map(_.size).sum > maxUnionBranches) {
        None
      } else {
        val scans = groups.zip(branches).map { case (group, branch) =>
          if (group.size > 1 && branch.output == group.head.output) {
            sharedScan(group, includeMask = false).getOrElse(branch)
          } else branch
        }
        sharedScan(scans, includeMask = true)
      }
    }

    // Reserve a bit for each right child before descending into the left.
    // An oversized or unsupported subtree stays opaque and fails the scan check.
    def inputs(p: LogicalPlan, budget: Int): Seq[LogicalPlan] = p match {
      case op @ (Intersect(_, _, false) | Except(_, _, false)) if budget > 1 =>
        val left = inputs(op.children.head, budget - 1)
        left ++ inputs(op.children.last, budget - left.size)
      case other => Seq(other)
    }

    def membership(op: LogicalPlan, branches: Seq[LogicalPlan], mask: Attribute): Expression = {
      import org.apache.spark.sql.catalyst.expressions.{BitwiseAnd, Not, Or}

      // A difference excludes the entire right expression. For example, a tuple in
      // all three inputs survives A EXCEPT (B EXCEPT C), unlike (A EXCEPT B) EXCEPT C.
      val bits = branches.zipWithIndex.map { case (b, i) =>
        b.output.head.exprId -> (1 << i)
      }.toMap
      def test(p: LogicalPlan): Expression = p match {
        case Intersect(l, r, false) => And(test(l), test(r))
        case Except(l, r, false) => And(test(l), Not(test(r)))
        case leaf =>
          val bit = Literal(bits(leaf.output.head.exprId))
          EqualTo(BitwiseAnd(mask, bit), bit)
      }

      // Only a top-level union was flattened. A union inside a difference
      // or intersection remains a single operand with its own membership bit.
      lazy val excluded = op.collect { case Except(_, r, false) => r }
      if (op.isInstanceOf[Distinct]) {
        unionInputs(op).map(test).reduceLeft(Or(_, _))
      } else if (excluded.forall(r => branches.exists(_ eq r))) {
        // When every exclusion is a leaf there is exactly one accepted mask.
        val required = excluded.foldLeft((1L << branches.size) - 1) { (all, r) =>
          all ^ bits(r.output.head.exprId)
        }
        EqualTo(mask, Literal(required.toInt))
      } else {
        test(op)
      }
    }

    if (plan.isStreaming || !plan.resolved || !new RapidsConf(SQLConf.get).isSqlEnabled) {
      plan
    } else {
      plan.transformDown {
        // UNION DISTINCT only needs to know whether any predicate was true.
        // Keep Distinct for duplicate keys from separate rows. UNION ALL must
        // retain one copy per matching branch, even for overlapping predicates.
        case d @ Distinct(u: Union) if u.deterministic && u.output.nonEmpty &&
            u.output.forall(a => isIntegralOrDateType(a.dataType)) =>
          val branches = unionInputs(d).take(maxUnionBranches + 1).toList
          if (branches.size > 1 && branches.size <= maxUnionBranches &&
              u.output == branches.head.output) {
            // An intersection or difference tests membership across rows of the
            // same key. Reduce all leaf bits once, then OR the branch results.
            val leaves = branches.flatMap(inputs(_, Integer.SIZE - 1))
            if (leaves.size == branches.size) {
              sharedScan(branches, includeMask = false).map(Distinct(_)).getOrElse(d)
            } else if (leaves.size < Integer.SIZE &&
                leaves.map(_.output.head.exprId).distinct.size == leaves.size) {
              sharedOperands(leaves).map { tagged =>
                reduceSetInputs(tagged)(membership(d, leaves, _))
              }.getOrElse(d)
            } else d
          } else d
        case op @ (_: Intersect | _: Except) =>
          val branches = inputs(op, Integer.SIZE - 1)
          val operands = branches.map(operand)
          val keys = op.output
          if (branches.size > 1 && keys.nonEmpty && op.deterministic &&
              keys.forall(a => isIntegralOrDateType(a.dataType)) &&
              branches.forall(b => b.output.zip(keys).forall { case (a, k) =>
                a.dataType == k.dataType && a.nullable == k.nullable
              }) &&
              branches.flatMap(_.output.map(_.exprId)).distinct.size == branches.size * keys.size) {
            if (independent(operands)) {
              groupSetInputs(operands)(membership(op, branches, _))
            } else {
              sharedOperands(branches).map { tagged =>
                reduceSetInputs(tagged)(membership(op, branches, _))
              }.getOrElse(op)
            }
          } else op
      }
    }
  }

  private[sql] def groupSharedIntersections(plan: LogicalPlan): LogicalPlan = {
    def inputs(p: LogicalPlan): Seq[LogicalPlan] = p match {
      case Intersect(l, r, false) => inputs(l) ++ inputs(r)
      case other => Seq(other)
    }

    plan.transformDown {
      case i @ Intersect(_, _, false) if i.output.nonEmpty && i.deterministic &&
          i.output.forall(a => isIntegralOrDateType(a.dataType)) =>
        val branches = inputs(i)
        val keys = i.output
        // One bit per input. OR ignores duplicates, and grouping treats nulls
        // like INTERSECT DISTINCT. Leave mixed nullability and ALL to Spark.
        if (branches.size < 3 || branches.size >= Integer.SIZE ||
            branches.flatMap(_.output.map(_.exprId)).distinct.size != branches.size * keys.size ||
            branches.exists(b => b.isInstanceOf[Intersect] ||
              !b.output.zip(keys).forall { case (a, k) =>
                a.dataType == k.dataType && a.nullable == k.nullable
              })) {
          i
        } else {
          val required = ((1L << branches.size) - 1).toInt
          groupSetInputs(branches)(mask => EqualTo(mask, Literal(required)))
        }
    }
  }

  private def foldCteExtremumSelfJoins(
      plan: LogicalPlan,
      defsById: scala.collection.Map[
        Long, org.apache.spark.sql.catalyst.plans.logical.CTERelationDef])
    : LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Ascending, CurrentRow, Descending,
      ExprId, KnownFloatingPointNormalized, MakeDecimal, NamedExpression,
      NullsLast, PredicateHelper, Rank, RowFrame, SpecifiedWindowFrame,
      UnboundedPreceding, UnscaledValue, WindowExpression, WindowSpecDefinition}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Average, Complete, Count, Max, Min}
    import org.apache.spark.sql.catalyst.optimizer.NormalizeNaNAndZero
    import org.apache.spark.sql.catalyst.plans.logical.{CTERelationRef, SubqueryAlias,
      View, Window, WithCTE}
    import org.apache.spark.sql.catalyst.trees.TreePattern.{CTE, PLAN_EXPRESSION}
    import org.apache.spark.sql.types.{DecimalType, DoubleType, FloatType}

    if (!plan.containsPattern(CTE)) {
      plan
    } else {
      val allowDouble =
        SQLConf.get.getConfString("spark.cudf.sql.optimizer.integralAccumulation.enabled",
          "false").toBoolean && new RapidsConf(SQLConf.get).isFloatAggEnabled

      def pureDet(e: Expression): Boolean =
        e.deterministic && !SubqueryExpression.hasSubquery(e)

      def exactMeas(e: Expression): Boolean = e match {
        case _: Attribute => true
        case Alias(ch, _) => exactMeas(ch)
        case MakeDecimal(ch, _, _, true) => exactMeas(ch)
        case AggregateExpression(fn, Complete, false, None, _) => fn match {
          case Count(_) | Min(_) | Max(_) => true
          case Average(ch, _) =>
            ch.dataType.isInstanceOf[IntegralType] || ch.dataType.isInstanceOf[DecimalType]
          case s: Sum =>
            s.child match {
              case UnscaledValue(_) => true
              case ch =>
                ch.dataType.isInstanceOf[IntegralType] ||
                  ch.dataType.isInstanceOf[DecimalType] ||
                  (allowDouble && ch.dataType == DoubleType)
            }
          case _ => false
        }
        case _ => false
      }

      def isEligibleCteDef(
          d: org.apache.spark.sql.catalyst.plans.logical.CTERelationDef): Boolean = {
        def checkTop(p: LogicalPlan): Boolean = p match {
          case a: Aggregate =>
            a.groupingExpressions.nonEmpty &&
              a.deterministic && !a.containsPattern(PLAN_EXPRESSION) &&
              a.aggregateExpressions.forall(exactMeas) &&
              !a.child.exists {
                case r: LogicalRelation => !r.relation.isInstanceOf[HadoopFsRelation]
                case _: Project | _: Filter | _: SubqueryAlias | _: View => false
                case Join(_, _, Inner | LeftSemi, _, _) => false
                case _ => true
              }
          case Project(cols, ch) => cols.forall(pureDet) && checkTop(ch)
          case Filter(fc, ch) => pureDet(fc) && checkTop(ch)
          case SubqueryAlias(_, ch) => checkTop(ch)
          case _ => false
        }
        d.deterministic && d.materialized.isEmpty && d.maxDepth.isEmpty && checkTop(d.child)
      }

      def unwrapLeftCteRef(
          p: LogicalPlan): Option[(CTERelationRef, Map[ExprId, Expression], Seq[Expression])] =
        p match {
          case ref: CTERelationRef if defsById.get(ref.cteId).exists(isEligibleCteDef) =>
            Some((ref, ref.output.map(a => a.exprId -> (a: Expression)).toMap, Nil))
          case SubqueryAlias(_, ch) =>
            unwrapLeftCteRef(ch)
          case Filter(fc, ch) if pureDet(fc) =>
            unwrapLeftCteRef(ch).flatMap { case (ref, m, preds) =>
              if (fc.references.forall(r => m.contains(r.exprId))) {
                val mapped = fc.transform {
                  case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                }
                Some((ref, m, preds :+ mapped))
              } else {
                None
              }
            }
          case Project(cols, ch) if cols.forall(pureDet) =>
            unwrapLeftCteRef(ch).flatMap { case (ref, m, preds) =>
              if (cols.forall(_.references.forall(r => m.contains(r.exprId)))) {
                val nextM = cols.map { ne =>
                  val body = ne match {
                    case al: Alias => al.child
                    case other => other
                  }
                  ne.exprId -> body.transform {
                    case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                  }
                }.toMap
                Some((ref, nextM, preds))
              } else {
                None
              }
            }
          case _ => None
        }

      def unwrapPureToCteOrd(p: LogicalPlan): Option[(Long, Map[ExprId, Int])] = p match {
        case ref: CTERelationRef if defsById.get(ref.cteId).exists(isEligibleCteDef) =>
          Some((ref.cteId, ref.output.zipWithIndex.map { case (a, i) => a.exprId -> i }.toMap))
        case SubqueryAlias(_, ch) =>
          unwrapPureToCteOrd(ch)
        case Project(cols, ch) =>
          unwrapPureToCteOrd(ch).flatMap { case (cid, m) =>
            val pairs = cols.flatMap {
              case at: Attribute => m.get(at.exprId).map(at.exprId -> _)
              case al @ Alias(at: Attribute, _) => m.get(at.exprId).map(al.exprId -> _)
              case _ => None
            }
            if (pairs.length == cols.length) Some((cid, pairs.toMap)) else None
          }
        case _ => None
      }

      def unwrapRightAgg(
          p: LogicalPlan): Option[(Aggregate, Map[ExprId, Attribute], Seq[Expression])] = p match {
        case a: Aggregate =>
          Some((a, a.output.map(x => x.exprId -> x).toMap, Nil))
        case SubqueryAlias(_, ch) =>
          unwrapRightAgg(ch)
        case Filter(fc, ch) if pureDet(fc) =>
          unwrapRightAgg(ch).flatMap { case (a, m, preds) =>
            if (fc.references.forall(r => m.contains(r.exprId))) {
              val mapped = fc.transform {
                case x: Attribute if m.contains(x.exprId) => m(x.exprId)
              }
              Some((a, m, preds :+ mapped))
            } else {
              None
            }
          }
        case Project(cols, ch) =>
          unwrapRightAgg(ch).flatMap { case (a, m, preds) =>
            val pairs = cols.flatMap {
              case at: Attribute => m.get(at.exprId).map(at.exprId -> _)
              case al @ Alias(at: Attribute, _) => m.get(at.exprId).map(al.exprId -> _)
              case _ => None
            }
            if (pairs.length == cols.length) Some((a, pairs.toMap, preds)) else None
          }
        case _ => None
      }

      def stripNorm(e: Expression): Expression = e match {
        case KnownFloatingPointNormalized(ch) => stripNorm(ch)
        case NormalizeNaNAndZero(ch) => stripNorm(ch)
        case other => other
      }

      object SplitH extends PredicateHelper {
        def split(e: Expression): Seq[Expression] = splitConjunctivePredicates(e)
      }

      def rewriteInner(lp: LogicalPlan): LogicalPlan = lp.transformUp {
        case j @ Join(lBranch, rBranch, Inner, Some(cond), jHint)
            if jHint.leftHint.isEmpty && j.duplicateResolved =>
          val foldedOpt = for {
            (lRef, lMap, lPostPreds) <- unwrapLeftCteRef(lBranch)
            (rExtAgg, rOutMap, rHavingPreds) <- unwrapRightAgg(rBranch)
            if rExtAgg.groupingExpressions.isEmpty &&
               rExtAgg.aggregateExpressions.length == 1 &&
               rExtAgg.aggregateExpressions.head.isInstanceOf[Alias]
            extAlias = rExtAgg.aggregateExpressions.head.asInstanceOf[Alias]
            (isMax, rMeasIn) <- extAlias.child match {
              case AggregateExpression(Max(a: Attribute), Complete, false, None, _) =>
                Some((true, a))
              case AggregateExpression(Min(a: Attribute), Complete, false, None, _) =>
                Some((false, a))
              case _ => None
            }
            (rCteId, rMidOrd) <- unwrapPureToCteOrd(rExtAgg.child)
            if rCteId == lRef.cteId
            measOrd <- rMidOrd.get(rMeasIn.exprId)
            if measOrd >= 0 && measOrd < lRef.output.length
            lMeas = lRef.output(measOrd)
            conjs = SplitH.split(cond)
            if conjs.length == 1
            _ <- conjs.head match {
              case EqualTo(lhs, rhs) =>
                (stripNorm(lhs), stripNorm(rhs)) match {
                  case (a: Attribute, b: Attribute)
                      if (rOutMap.get(a.exprId).exists(_.exprId == extAlias.exprId) &&
                          lMap.get(b.exprId).exists(_.semanticEquals(lMeas))) ||
                         (rOutMap.get(b.exprId).exists(_.exprId == extAlias.exprId) &&
                          lMap.get(a.exprId).exists(_.semanticEquals(lMeas))) =>
                    Some(())
                  case _ => None
                }
              case _ => None
            }
          } yield {
            val nonNullBase = Filter(IsNotNull(lMeas), lRef)
            val (sortInput, sortKeyAttr): (LogicalPlan, Attribute) = lMeas.dataType match {
              case FloatType | DoubleType =>
                val normAl = Alias(
                  KnownFloatingPointNormalized(NormalizeNaNAndZero(lMeas)),
                  "_norm_ext_key")()
                (Project(nonNullBase.output :+ normAl, nonNullBase), normAl.toAttribute)
              case _ =>
                (nonNullBase, lMeas)
            }
            val dir = if (isMax) Descending else Ascending
            val orderSpec = Seq(SortOrder(sortKeyAttr, dir, NullsLast, Nil))
            val rankFn = Rank(Seq(sortKeyAttr))
            val rnkFrame = SpecifiedWindowFrame(RowFrame, UnboundedPreceding, CurrentRow)
            val rnkAlias = Alias(
              WindowExpression(rankFn, WindowSpecDefinition(Nil, orderSpec, rnkFrame)),
              "_global_ext_rnk")()
            val win = Window(Seq(rnkAlias), Nil, orderSpec, sortInput)
            val rExtBind: Map[ExprId, Expression] = Map(extAlias.exprId -> lMeas)
            val fullBind: Map[ExprId, Expression] = lMap ++ rOutMap.map { case (outId, sumAttr) =>
              outId -> rExtBind(sumAttr.exprId)
            }
            val mappedHaving = rHavingPreds.map(_.transform {
              case a: Attribute if rExtBind.contains(a.exprId) => rExtBind(a.exprId)
            })
            val postRankPreds =
              Seq(EqualTo(rnkAlias.toAttribute, Literal(1))) ++ lPostPreds ++ mappedHaving
            val filtered = Filter(postRankPreds.reduceLeft(And), win)
            val projCols: Seq[NamedExpression] = j.output.map { outAttr =>
              fullBind(outAttr.exprId) match {
                case same: Attribute if same.exprId == outAttr.exprId => same
                case expr =>
                  Alias(expr, outAttr.name)(
                    exprId = outAttr.exprId,
                    qualifier = outAttr.qualifier,
                    explicitMetadata = Some(outAttr.metadata))
              }
            }
            Project(projCols, filtered)
          }
          foldedOpt.getOrElse(j)
      }

      plan match {
        case w @ WithCTE(inner, cteDefs) =>
          val newInner = rewriteInner(inner)
          if (newInner eq inner) w else w.copy(plan = newInner, cteDefs = cteDefs)
        case other =>
          other
      }
    }
  }

  def applySharedFactCTEMaterialization(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{OuterReference, OuterScopeReference, SubqueryExpression}
    import org.apache.spark.sql.catalyst.plans.logical._
    import org.apache.spark.sql.catalyst.trees.TreePattern.{CTE, PLAN_EXPRESSION}
    import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
    import org.apache.spark.sql.types.StringType

    if (plan.isStreaming || !plan.resolved || !plan.containsPattern(CTE)) {
      plan
    } else {
      val MIN_CTE_FACT_BYTES = 256L * 1024L * 1024L
      val mainRefCounts = mutable.HashMap.empty[Long, Int]
      val subRefCounts = mutable.HashMap.empty[Long, Int]
      val defsById = mutable.HashMap.empty[Long, CTERelationDef]

      def collectCTEInfo(lp: LogicalPlan, inSubquery: Boolean): Unit = {
        lp match {
          case WithCTE(inner, cteDefs) =>
            cteDefs.foreach { d =>
              defsById.put(d.id, d)
              collectCTEInfo(d.child, inSubquery)
            }
            collectCTEInfo(inner, inSubquery)
          case ref: CTERelationRef =>
            val target = if (inSubquery) subRefCounts else mainRefCounts
            target.put(ref.cteId, target.getOrElse(ref.cteId, 0) + 1)
          case other =>
            other.children.foreach(collectCTEInfo(_, inSubquery))
        }
        if (lp.containsPattern(PLAN_EXPRESSION)) {
          lp.expressions.foreach { e =>
            e.foreach {
              case sub: SubqueryExpression => collectCTEInfo(sub.plan, inSubquery = true)
              case _ =>
            }
          }
        }
      }

      def decorrelateSharedCteScalarSubqueries(
          rootPlan: LogicalPlan,
          mainRefs: scala.collection.Map[Long, Int],
          subRefs: scala.collection.Map[Long, Int]): LogicalPlan = {
        import org.apache.spark.sql.catalyst.expressions.ScalarSubquery
        import org.apache.spark.sql.catalyst.plans.Inner

        def isSingleRowUngroupedCteAgg(p: LogicalPlan): Option[Long] = p match {
          case agg: Aggregate
              if agg.groupingExpressions.isEmpty && agg.aggregateExpressions.size == 1 =>
            val cteIds = mutable.HashSet.empty[Long]
            agg.child.foreach {
              case r: CTERelationRef => cteIds += r.cteId
              case _ =>
            }
            if (cteIds.size == 1 &&
                mainRefs.getOrElse(cteIds.head, 0) == 1 &&
                subRefs.getOrElse(cteIds.head, 0) == 1) {
              Some(cteIds.head)
            } else {
              None
            }
          case Project(Seq(_), ch) => isSingleRowUngroupedCteAgg(ch)
          case SubqueryAlias(_, ch) => isSingleRowUngroupedCteAgg(ch)
          case _ => None
        }

        def splitConj(
            e: org.apache.spark.sql.catalyst.expressions.Expression)
          : Seq[org.apache.spark.sql.catalyst.expressions.Expression] = e match {
          case org.apache.spark.sql.catalyst.expressions.And(l, r) => splitConj(l) ++ splitConj(r)
          case other => Seq(other)
        }

        rootPlan.transformUp {
          case f @ Filter(cond, child) if !child.containsPattern(CTE) || child.resolved =>
            var extractedSub: Option[(ScalarSubquery, LogicalPlan)] = None
            val conjs = splitConj(cond)
            val rewrittenConjs = conjs.map(_.transformUp {
              case sc: ScalarSubquery
                  if extractedSub.isEmpty &&
                     sc.outerAttrs.isEmpty &&
                     sc.joinCond.isEmpty &&
                     sc.plan.output.size == 1 &&
                     isSingleRowUngroupedCteAgg(sc.plan).isDefined =>
                extractedSub = Some((sc, sc.plan))
                sc.plan.output.head
            })
            extractedSub match {
              case Some((_, subPlan)) =>
                val bcHint = JoinHint(None, Some(HintInfo(strategy = Some(BROADCAST))))
                val subOutSet = subPlan.outputSet
                val (subConjs, restConjs) =
                  rewrittenConjs.partition(_.references.intersect(subOutSet).nonEmpty)
                val subCond = subConjs.reduceLeft(org.apache.spark.sql.catalyst.expressions.And)
                val pushedJoin = child match {
                  case j @ Join(
                        jl,
                        jr,
                        Inner | org.apache.spark.sql.catalyst.plans.Cross,
                        _,
                        jh) if jh.leftHint.isEmpty && jh.rightHint.isEmpty =>
                    val otherRefs = subCond.references -- subOutSet
                    if (otherRefs.nonEmpty && otherRefs.subsetOf(jr.outputSet)) {
                      val innerJoined = Join(jr, subPlan, Inner, Some(subCond), bcHint)
                      Some(j.copy(right = Project(jr.output, innerJoined)))
                    } else if (otherRefs.nonEmpty && otherRefs.subsetOf(jl.outputSet)) {
                      val innerJoined = Join(jl, subPlan, Inner, Some(subCond), bcHint)
                      Some(j.copy(left = Project(jl.output, innerJoined)))
                    } else {
                      None
                    }
                  case _ =>
                    None
                }
                pushedJoin match {
                  case Some(nj) =>
                    val wrapped = if (restConjs.isEmpty) {
                      nj
                    } else {
                      val rCond =
                        restConjs.reduceLeft(org.apache.spark.sql.catalyst.expressions.And)
                      Filter(rCond, nj)
                    }
                    Project(f.output, wrapped)
                  case None =>
                    val fullCond =
                      rewrittenConjs.reduceLeft(org.apache.spark.sql.catalyst.expressions.And)
                    Project(f.output, Join(child, subPlan, Inner, Some(fullCond), bcHint))
                }
              case None =>
                f
            }
        }
      }

      collectCTEInfo(plan, inSubquery = false)
      val hasDecorrelatable = defsById.keys.exists { cid =>
        mainRefCounts.getOrElse(cid, 0) == 1 && subRefCounts.getOrElse(cid, 0) == 1
      }
      val effectivePlan = if (hasDecorrelatable) {
        val decRaw = plan match {
          case w @ WithCTE(inner, cteDefs) =>
            val newInner = decorrelateSharedCteScalarSubqueries(inner, mainRefCounts, subRefCounts)
            if (newInner eq inner) w else w.copy(plan = newInner, cteDefs = cteDefs)
          case other => other
        }
        val dec = foldCteExtremumSelfJoins(decRaw, defsById)
        if (dec ne plan) {
          mainRefCounts.clear()
          subRefCounts.clear()
          defsById.clear()
          collectCTEInfo(dec, inSubquery = false)
        }
        dec
      } else {
        val foldedExisting = foldCteExtremumSelfJoins(plan, defsById)
        if (foldedExisting ne plan) {
          mainRefCounts.clear()
          subRefCounts.clear()
          defsById.clear()
          collectCTEInfo(foldedExisting, inSubquery = false)
        }
        foldedExisting
      }

      if (!mainRefCounts.values.exists(_ == 2) && !subRefCounts.values.exists(_ >= 2)) {
        effectivePlan
      } else {
        def hasOuterRefAnywhere(lp: LogicalPlan): Boolean = {
          var found = false
          def check(p: LogicalPlan): Unit = if (!found) {
            p.expressions.foreach { e =>
              e.foreach {
                case _: OuterReference | _: OuterScopeReference => found = true
                case sub: SubqueryExpression => check(sub.plan)
                case _ =>
              }
            }
            p.children.foreach(check)
          }
          check(lp)
          found
        }

        def reachesLargeFact(lp: LogicalPlan, seenCtes: Set[Long]): Boolean = {
          var found = false
          def walkFact(p: LogicalPlan): Unit = if (!found) {
            p match {
              case lr: LogicalRelation =>
                lr.relation match {
                  case fs: HadoopFsRelation if fs.location.sizeInBytes >= MIN_CTE_FACT_BYTES =>
                    found = true
                  case _ =>
                }
              case ref: CTERelationRef if !seenCtes.contains(ref.cteId) =>
                defsById.get(ref.cteId).foreach { d =>
                  if (reachesLargeFact(d.child, seenCtes + ref.cteId)) found = true
                }
              case other =>
                other.children.foreach(walkFact)
            }
            if (!found && p.containsPattern(PLAN_EXPRESSION)) {
              p.expressions.foreach { e =>
                e.foreach {
                  case sub: SubqueryExpression => walkFact(sub.plan)
                  case _ =>
                }
              }
            }
          }
          walkFact(lp)
          found
        }

        def isGroupedAggTop(lp: LogicalPlan): Boolean = lp match {
          case agg: Aggregate => agg.groupingExpressions.nonEmpty
          case Project(_, ch) => isGroupedAggTop(ch)
          case Filter(_, ch) => isGroupedAggTop(ch)
          case SubqueryAlias(_, ch) => isGroupedAggTop(ch)
          case _ => false
        }

        val materializeIds = defsById.values.filter { d =>
          val mainRc = mainRefCounts.getOrElse(d.id, 0)
          val subRc = subRefCounts.getOrElse(d.id, 0)
          // Repeated membership subqueries can otherwise plan the same intersection
          // independently in each branch, including its scans and distinct shuffles.
          val sharedIntersection = mainRc == 0 && subRc >= 2 && d.output.size == 1 &&
            d.child.exists(_.isInstanceOf[Intersect])
          val sharedGrouping = mainRc == 2 && subRc == 0 && isGroupedAggTop(d.child)
          if ((!sharedIntersection && !sharedGrouping) || d.materialized.isDefined ||
              d.maxDepth.isDefined || !d.deterministic) {
            false
          } else if (hasOuterRefAnywhere(d.child)) {
            false
          } else {
            val hasUnion = d.child.exists(_.isInstanceOf[Union])
            val strCols = d.child.output.count(_.dataType == StringType)
            !(hasUnion && strCols >= 4) && reachesLargeFact(d.child, Set(d.id))
          }
        }.map(_.id).toSet

        if (materializeIds.isEmpty) {
          effectivePlan
        } else {
          def rewriteWithCTE(lp: LogicalPlan): LogicalPlan = {
            val mapped = lp.transformWithPruning(_.containsPattern(CTE)) {
              case w @ WithCTE(inner, cteDefs) =>
                var changed = false
                val newDefs = cteDefs.map { d =>
                  val ndChild = rewriteWithCTE(d.child)
                  val shouldMat = materializeIds.contains(d.id)
                  if ((ndChild ne d.child) || shouldMat) {
                    changed = true
                    d.copy(
                      child = if (shouldMat) groupSharedIntersections(ndChild) else ndChild,
                      materialized = if (shouldMat) Some(true) else d.materialized)
                  } else {
                    d
                  }
                }
                val newInner = rewriteWithCTE(inner)
                if (changed || (newInner ne inner)) {
                  w.copy(plan = newInner, cteDefs = newDefs)
                } else {
                  w
                }
            }
            mapped.transformAllExpressionsWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
              case sub: SubqueryExpression if sub.plan.containsPattern(CTE) =>
                val np = rewriteWithCTE(sub.plan)
                if (np eq sub.plan) sub else sub.withNewPlan(np)
            }
          }
          rewriteWithCTE(effectivePlan)
        }
      }
    }
  }

  // Changing which groups reach the aggregate must not add or suppress
  // errors from expressions such as overflowing sums.
  private def canPruneGroups(
      a: Aggregate,
      allowFilters: Boolean = false,
      allowDistinctCount: Boolean = false,
      allowKeyAliases: Boolean = false,
      allowConditionalCount: Boolean = false): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.{CaseWhen, If}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Max, Min}

    // Validate conditional counts only for reuse of the completed broadcast.
    // Keep the condition inside COUNT so groups with no qualifying rows survive.
    def safeCount(test: Expression, value: Expression): Boolean =
      safeScanFilter(test) && test.references.subsetOf(a.child.outputSet) && (value match {
        case attr: Attribute => a.child.outputSet.contains(attr)
        case _: Literal => true
        case _ => false
      })

    a.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
      a.aggregateExpressions.forall {
        case key: Attribute => a.groupingExpressions.exists(_.semanticEquals(key))
        case Alias(key: Attribute, _) if allowKeyAliases =>
          a.groupingExpressions.exists(_.semanticEquals(key))
        // Before a join we discard whole groups, so Spark can still deduplicate
        // the original tuples within each surviving group. Shared scans that
        // merge partial counts cannot assume those tuples are disjoint.
        case Alias(AggregateExpression(c: Count, Complete, true, None, _), _)
            if allowDistinctCount =>
          c.children.forall {
            case a: Attribute => isIntegralOrDateType(a.dataType)
            case _ => false
          }
        case Alias(AggregateExpression(f, Complete, false, filter, _), _)
            if filter.forall(p => allowFilters && safeScanFilter(p) &&
              p.references.subsetOf(a.child.outputSet)) =>
          f match {
            case Count(Seq(If(test, value, Literal(null, _)))) if allowConditionalCount =>
              safeCount(test, value)
            case Count(Seq(CaseWhen(Seq((test, value)), None))) if allowConditionalCount =>
              safeCount(test, value)
            case _: Min | _: Max | _: Count => f.children.forall {
              case _: Attribute | _: Literal => true
              case _ => false
            }
            case _ => false
          }
        case _ => false
      }
  }

  // Membership tests on the same probe key can share a semi or anti join.
  // Duplicates, including matches in multiple branches, cannot multiply probe rows.
  private def combineExistenceTests(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Exists, NamedExpression, Or, PredicateHelper}
    import org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION

    object Membership extends PredicateHelper {
      private type Keys = Seq[Attribute]

      private def keys(e: Exists, input: AttributeSet): Option[(Keys, Keys)] = {
        def pair(a: Attribute, b: Attribute): Option[(Attribute, Attribute)] =
          Option.when(input.contains(a) && e.plan.outputSet.contains(b) &&
            a.dataType == b.dataType && isIntegralOrDateType(a.dataType))((a, b))

        // Canonicalize the equality order without separating a probe from its
        // build key. A residual predicate or repeated key needs the original join.
        val pairs = e.joinCond.flatMap {
          case EqualTo(a: Attribute, b: Attribute) => pair(a, b).orElse(pair(b, a))
          case _ => None
        }
        val (probe, build) = pairs.sortBy(_._1.exprId.id).unzip
        Option.when(pairs.nonEmpty && pairs.size == e.joinCond.size && e.hint.isEmpty &&
          AttributeSet(probe).size == pairs.size && AttributeSet(build).size == pairs.size &&
          e.plan.deterministic && e.plan.outputSet.intersect(input).isEmpty)((probe, build))
      }

      private def sameKeys(left: Keys, right: Keys): Boolean =
        left.corresponds(right)(_.semanticEquals(_))

      def selfTest(
          in: InSubquery,
          child: LogicalPlan,
          requiredFilters: Seq[Expression]): Option[Expression] = {
        val q = in.query
        q.plan match {
          case Project(keys, source) if q.outerAttrs.isEmpty && q.joinCond.isEmpty &&
              q.hint.isEmpty =>
            selfMatch(child, source, keys, in.values, requiredFilters)
          case _ => None
        }
      }

      // After decorrelation, EXISTS exposes its keys in the join conditions,
      // independent of projection order. Every condition must be accounted for.
      def selfExists(
          e: Exists,
          child: LogicalPlan,
          requiredFilters: Seq[Expression]): Option[Expression] = e.plan match {
        case p: Project if e.hint.isEmpty && e.joinCond.nonEmpty &&
            p.outputSet.intersect(child.outputSet).isEmpty && p.projectList.forall {
              case _: Attribute | Alias(_: Literal, _) => true
              case _ => false
            } =>
          def pair(key: Attribute, probe: Attribute): Option[(Attribute, Attribute)] =
            Option.when(p.outputSet.contains(key) && child.outputSet.contains(probe)) {
              (key, probe)
            }
          val pairs = e.joinCond.flatMap {
            case EqualTo(a: Attribute, b: Attribute) => pair(a, b).orElse(pair(b, a))
            case _ => None
          }
          if (pairs.size == e.joinCond.size) {
            selfMatch(child, p.child, pairs.map(_._1), pairs.map(_._2), requiredFilters)
          } else {
            None
          }
        case _ => None
      }

      // Each surviving probe witnesses its own membership when its keys are
      // non-null and it passes the list filters. Equal tuples agree on key
      // filters. For other columns, duplicates can disagree, so require the
      // same predicate as a conjunct of the enclosing positive filter.
      private def selfMatch(
          child: LogicalPlan,
          source: LogicalPlan,
          keys: Seq[Expression],
          probes: Seq[Expression],
          requiredFilters: Seq[Expression]): Option[Expression] = {
        import org.apache.spark.sql.catalyst.expressions.{AttributeMap, BinaryComparison}

        (child, source) match {
          case (outer: LogicalRelation, Filter(cond, inner: LogicalRelation))
              if (outer.relation eq inner.relation) && outer.sameResult(inner) &&
                keys.size == probes.size && keys.nonEmpty =>
            val parquet = outer.relation match {
              case fs: HadoopFsRelation => fs.fileFormat.getClass == classOf[ParquetFileFormat]
              case _ => false
            }
            val pairs = keys.zip(probes).collect {
              case (key: Attribute, probe: Attribute) if isIntegralOrDateType(key.dataType) &&
                  key.dataType == probe.dataType && outer.output.zip(inner.output).exists {
                    case (a, b) => a.semanticEquals(probe) && b.semanticEquals(key)
                  } => (key, probe)
            }
            val mapping = AttributeMap(inner.output.zip(outer.output))
            val keySet = AttributeSet(pairs.map(_._1))
            def onProbe(e: Expression): Expression =
              e.transform { case a: Attribute => mapping(a) }
            val terms = splitConjunctivePredicates(cond)
            val simple = terms.forall { term =>
              val supported = term match {
                case IsNotNull(_: Attribute) => true
                case c: BinaryComparison => c.left.isInstanceOf[Attribute] &&
                  c.right.isInstanceOf[Literal] && c.right.dataType == c.left.dataType
                case _ => false
              }
              supported && term.references.forall(a => mapping.contains(a) &&
                isIntegralOrDateType(a.dataType)) && (term.references.subsetOf(keySet) || {
                val probeFilter = onProbe(term)
                requiredFilters.exists(_.semanticEquals(probeFilter))
              })
            }
            Option.when(parquet && pairs.size == keys.size && simple) {
              val required = pairs.map { case (_, probe) => IsNotNull(probe) }
              val keyFilters = terms.filter(_.references.subsetOf(keySet)).map(onProbe)
              buildBalancedPredicate(required ++ keyFilters, And.apply)
            }
          case _ => None
        }
      }

      // Membership on the entire grouping key keeps or rejects the whole group.
      // When the lookup reads the same rows, track its matches in the existing
      // aggregate. Different rows may witness different predicates.
      def grouped(agg: Aggregate, filter: Filter, scan: LogicalRelation): LogicalPlan = {
        import org.apache.spark.sql.catalyst.expressions.{AttributeMap, BitwiseAnd, BitwiseOr, If, Not}

        val terms = splitConjunctivePredicates(filter.condition)
        // Resolve membership on the full lookup key before merging into
        // coarser groups. Every lookup must agree on the same attributes.
        val grouping = filter.condition.collectFirst {
          case in: InSubquery => in.values
          case e: Exists => keys(e, scan.outputSet).map(_._1).getOrElse(Seq.empty)
        }.getOrElse(Seq.empty)
        val groups = AttributeSet(grouping)
        val requested = AttributeSet(agg.groupingExpressions)
        val needsMerge = requested != groups
        def alignedTest(
            source: LogicalPlan,
            build: Seq[Expression],
            probe: Seq[Expression]): Option[Expression] = source match {
          case Filter(test, inner: LogicalRelation)
              if (scan.relation eq inner.relation) && scan.sameResult(inner) &&
                test.deterministic && !test.throwable && !SubqueryExpression.hasSubquery(test) &&
                test.references.subsetOf(inner.outputSet) && build.size == probe.size &&
                build.size == groups.size =>
            val mapping = AttributeMap(inner.output.zip(scan.output))
            val aligned = build.zip(probe).forall {
              case (k: Attribute, p: Attribute) =>
                mapping.get(k).exists(_.semanticEquals(p)) && isIntegralOrDateType(p.dataType)
              case _ => false
            }
            Option.when(aligned && AttributeSet(probe) == groups) {
              test.transform { case a: Attribute => mapping(a) }
            }
          case _ => None
        }

        def matches(term: Expression): Option[Expression] = term match {
          // For a positive OR, any witness on the complete grouping key suffices.
          // OR the row predicates before aggregation so all alternatives share
          // one bit. UNKNOWN alone cannot satisfy a WHERE clause.
          case or: Or =>
            val alternatives = splitDisjunctivePredicates(or)
            val tests = alternatives.flatMap(matches)
            Option.when(tests.size == alternatives.size) {
              buildBalancedPredicate(tests, Or.apply)
            }
          case in: InSubquery if in.query.outerAttrs.isEmpty && in.query.joinCond.isEmpty &&
              in.query.hint.isEmpty =>
            in.query.plan match {
              case Project(cols, source) => alignedTest(source, cols, in.values)
              case _ => None
            }
          case e: Exists =>
            keys(e, scan.outputSet).flatMap { case (probe, build) =>
              e.plan match {
                case Project(cols, source) if cols.forall {
                    case _: Attribute | Alias(_: Literal, _) => true
                    case _ => false
                  } => alignedTest(source, build, probe)
                case _ => None
              }
            }
          case _ => None
        }

        // Within a requested group, a DISTINCT tuple that completes the lookup
        // key identifies exactly one partial group. Count non-null inputs there
        // and count the nonempty partials once each after testing membership.
        def partialMeasure(out: NamedExpression): NamedExpression = out match {
          case alias @ Alias(a: AggregateExpression, _) if needsMerge && a.isDistinct =>
            import org.apache.spark.sql.catalyst.expressions.aggregate.Count
            // Spark can express a filtered distinct count as COUNT(DISTINCT
            // IF(predicate, key, NULL)). Recover the filter for canPruneGroups
            // to validate before evaluating it on any additional rows.
            val count = a.aggregateFunction match {
              case Count(Seq(If(test, key: Attribute, Literal(null, _)))) if a.filter.isEmpty =>
                a.copy(aggregateFunction = Count(Seq(key)), filter = Some(test))
              case _ => a
            }
            count.aggregateFunction match {
              case c: Count if c.children.nonEmpty &&
                  c.children.forall(_.isInstanceOf[Attribute]) &&
                  (requested ++ c.references) == groups =>
                // GPU COUNT takes one argument. A tuple contributes only if
                // every other attribute is non-null too.
                val filters = count.filter.toSeq ++ c.children.tail.map(IsNotNull(_))
                val partial = count.copy(aggregateFunction = Count(c.children.take(1)),
                  isDistinct = false, filter = filters.reduceLeftOption(And.apply))
                alias.copy(child = partial)(alias.exprId, alias.qualifier,
                  alias.explicitMetadata, alias.nonInheritableMetadataKeys)
              case _ => out
            }
          case _ => out
        }

        val measures = agg.aggregateExpressions.map(partialMeasure)
        val parquet = scan.relation match {
          case fs: HadoopFsRelation => fs.fileFormat.getClass == classOf[ParquetFileFormat]
          case _ => false
        }
        if (!parquet || groups.isEmpty || !requested.subsetOf(groups) ||
            terms.size >= Integer.SIZE ||
            !canPruneGroups(agg.copy(aggregateExpressions = measures), allowFilters = true)) {
          agg
        } else {
          val (lookups, local) = terms.partition(SubqueryExpression.hasSubquery)
          val tests = mutable.ArrayBuffer.empty[Expression]
          type Check = Expression => Expression

          // AND needs independent witnesses, even inside an OR. Evaluate the
          // Boolean tree on the group mask, never on a single input row. Only
          // positive alternatives can share a bit. NOT IN remains null-aware
          // and must stay with Spark.
          def witness(term: Expression): Option[Check] = matches(term).map { test =>
            val bit = Literal(1 << tests.size)
            tests += test
            mask => EqualTo(BitwiseAnd(mask, bit), bit)
          }

          def compile(term: Expression): Option[Check] = term match {
            case And(left, right) =>
              for (l <- compile(left); r <- compile(right)) yield {
                mask => And(l(mask), r(mask))
              }
            case or: Or =>
              val (positive, other) = splitDisjunctivePredicates(or).partition {
                case _: InSubquery | _: Exists => true
                case _ => false
              }
              val shared = positive.reduceLeftOption(Or.apply).map(witness)
              val branches = other.map(compile) ++ shared
              Option.when(branches.forall(_.isDefined)) {
                mask => buildBalancedPredicate(branches.flatten.map(_(mask)), Or.apply)
              }
            case Not(e: Exists) => witness(e).map(check => mask => Not(check(mask)))
            case other => witness(other)
          }

          val checks = lookups.flatMap(compile)
          // A single lookup does not justify adding a grouped reduction.
          if (tests.isEmpty || (needsMerge && tests.size < 2) || tests.size >= Integer.SIZE ||
              checks.size != lookups.size ||
              local.exists { e =>
              !e.deterministic || e.throwable || !e.references.subsetOf(scan.outputSet)
            }) {
            agg
          } else {
            // IF treats UNKNOWN as a miss. OR counts overlapping matches and
            // ignores duplicates without discarding rows from the original counts.
            val bits = tests.toSeq.zipWithIndex.map { case (test, i) =>
              If(test, Literal(1 << i), Literal(0))
            }
            val rowMask = buildBalancedPredicate(bits, BitwiseOr.apply)
            val valid = buildBalancedPredicate(grouping.map(IsNotNull(_)), And.apply)
            // A NULL key misses every equality but can satisfy a clause
            // via NOT EXISTS. Only a mandatory positive test rules it out.
            val allowNullKeys = !lookups.exists {
              case _: InSubquery | _: Exists => true
              case _ => false
            }
            val input = if (allowNullKeys) scan else Filter(valid, scan)
            val lookupMask = if (allowNullKeys) If(valid, rowMask, Literal(0)) else rowMask
            // A row outside the probe filter can still witness a lookup. Apply
            // the filter only to the original aggregates and reserve one bit
            // to drop groups with no qualifying probe, even for NULL keys.
            val probe = local.reduceLeftOption(And.apply)
            val probeBit = if (probe.isDefined) 1 << tests.size else 0
            val value = probe.map { condition =>
              BitwiseOr(lookupMask, If(condition, Literal(probeBit), Literal(0)))
            }.getOrElse(lookupMask)
            val outputs = measures.map {
              case alias @ Alias(a: AggregateExpression, _) if probe.isDefined =>
                // FILTER limits only this measure. A row rejected by every measure
                // may still establish the group or witness a membership test.
                val rows = probe.map(p => a.filter.fold(p)(And(p, _)))
                alias.copy(child = a.copy(filter = rows))(alias.exprId, alias.qualifier,
                  alias.explicitMetadata, alias.nonInheritableMetadataKeys)
              case other => other
            }
            val mask = Alias(BitOrAgg(value).toAggregateExpression(), "_matches")()
            // Keep grouping IDs stable, including keys omitted from SELECT.
            val partials = outputs.map {
              case a: Alias if needsMerge => a.newInstance()
              case other => other
            }
            val hidden = requested -- AttributeSet(partials.map(_.toAttribute))
            val grouped = Aggregate(grouping, partials ++ hidden.toSeq :+ mask, input)
            val result = mask.toAttribute
            val hasProbe = probe.map { _ =>
              EqualTo(BitwiseAnd(result, Literal(probeBit)), Literal(probeBit))
            }
            val complete = buildBalancedPredicate(checks.map(_(result)) ++ hasProbe, And.apply)
            val eligible = Filter(complete, grouped)
            if (needsMerge) {
              mergeGroups(agg, partials.map(_.toAttribute), eligible)
            } else {
              Project(agg.output, eligible)
            }
          }
        }
      }

      // The partials already applied each measure's FILTER. Merge only
      // eligible groups and preserve COUNT's zero on empty input.
      private def mergeGroups(
          agg: Aggregate,
          partials: Seq[Attribute],
          eligible: LogicalPlan): LogicalPlan = {
        import org.apache.spark.sql.catalyst.expressions.{Coalesce, If}
        import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max, Min}

        val merged = agg.aggregateExpressions.zip(partials).flatMap {
          case (key: Attribute, _) => Some(key)
          case (out @ Alias(a: AggregateExpression, _), value) =>
            val result = a.aggregateFunction match {
              case _: Count =>
                val contribution = if (a.isDistinct) {
                  If(GreaterThan(value, Literal(0L)), Literal(1L), Literal(0L))
                } else {
                  value
                }
                Some(Coalesce(Seq(Sum(contribution).toAggregateExpression(), Literal(0L))))
              case _: Min if isIntegralOrDateType(value.dataType) =>
                Some(Min(value).toAggregateExpression())
              case _: Max if isIntegralOrDateType(value.dataType) =>
                Some(Max(value).toAggregateExpression())
              case _ => None
            }
            result.map(e => out.copy(child = e)(out.exprId, out.qualifier,
              out.explicitMetadata, out.nonInheritableMetadataKeys))
          case _ => None
        }
        if (merged.size == partials.size) {
          agg.copy(aggregateExpressions = merged, child = eligible)
        } else {
          agg
        }
      }

      // For a positive IN filter only matches survive. A NULL in any branch
      // cannot produce a match on its own. Keep NOT and nested predicates intact.
      private def combineLists(
          or: Or,
          child: LogicalPlan,
          terms: Seq[Expression],
          exists: Seq[(Keys, (Exists, Keys))]): Expression = {
        val input = child.outputSet
        val lists = terms.collect {
          case in @ InSubquery(values, q) if values.nonEmpty && q.outerAttrs.isEmpty &&
              q.joinCond.isEmpty && q.hint.isEmpty && q.plan.deterministic &&
              q.plan.output.size == values.size && q.plan.outputSet.intersect(input).isEmpty =>
            // Keep each list column paired with its probe when tuple order varies.
            val pairs = values.zip(q.plan.output).collect {
              case (a: Attribute, b) if input.contains(a) && isIntegralOrDateType(a.dataType) &&
                  a.dataType == b.dataType => (a, b)
            }
            val (probe, build) = pairs.sortBy(_._1.exprId.id).unzip
            Option.when(AttributeSet(probe).size == values.size &&
              AttributeSet(build).size == values.size)((in, probe, build))
        }.flatten
        // A decorrelated equality EXISTS can contribute its matching keys to
        // the same list. In a positive filter, UNKNOWN also rejects the row.
        if (lists.nonEmpty && lists.size + exists.size == terms.size &&
            lists.forall(l => sameKeys(l._2, lists.head._2)) &&
            exists.forall(e => sameKeys(e._1, lists.head._2))) {
          val (first, probe, _) = lists.head
          val tests = lists.flatMap { case (in, _, _) => selfTest(in, child, Nil) } ++
            exists.flatMap { case (_, (e, _)) => selfExists(e, child, Nil) }
          if (tests.size == terms.size) {
            buildBalancedPredicate(tests, Or.apply)
          } else {
            val plans = lists.map { case (in, _, keys) => (in.query.plan, keys) } ++
              exists.map { case (_, (e, keys)) => (e.plan, keys) }
            val source = sharedKeys(plans).getOrElse {
              Union(plans.map { case (p, k) => if (sameKeys(p.output, k)) p else Project(k, p) })
            }
            InSubquery(probe, first.query.copy(plan = source, exprId = NamedExpression.newExprId))
          }
        } else {
          or
        }
      }

      // For membership, duplicates in the union of matching keys do not matter.
      // When every branch filters the same Parquet key, read the table once.
      private def sharedKeys(
          branches: Seq[(LogicalPlan, Keys)]): Option[LogicalPlan] = {
        import org.apache.spark.sql.catalyst.expressions.AttributeMap

        val scans = branches.flatMap { case (plan, keys) =>
          // Spark can drop the project when the key covers the entire scan.
          val source = plan match {
            case Project(cols, child) if cols.forall {
              case _: Attribute | Alias(_: Literal, _) => true
              case _ => false
            } => child
            case _ => plan
          }
          source match {
            case Filter(test, scan: LogicalRelation)
                if keys.forall(scan.outputSet.contains) && !test.throwable &&
                  !SubqueryExpression.hasSubquery(test) &&
                  test.references.subsetOf(scan.outputSet) =>
              Some((scan, test, keys))
            case _ => None
          }
        }
        scans.headOption.flatMap { case (first, _, key) =>
          val parquet = first.relation match {
            case fs: HadoopFsRelation => fs.fileFormat.getClass == classOf[ParquetFileFormat]
            case _ => false
          }
          val tests = scans.flatMap {
            case (scan, test, k) if parquet && (scan.relation eq first.relation) &&
                scan.sameResult(first) =>
              val mapping = AttributeMap(scan.output.zip(first.output))
              Option.when(sameKeys(k.map(mapping), key)) {
                test.transform { case a: Attribute => mapping(a) }
              }
            case _ => None
          }
          Option.when(tests.size == branches.size) {
            Project(key, Filter(buildBalancedPredicate(tests, Or.apply), first))
          }
        }
      }

      private def mergeExists(
          probe: Keys,
          branches: Seq[(Exists, Keys)]): Exists = {
        val plans = branches.map { case (e, key) => (e.plan, key) }
        val source = sharedKeys(plans).getOrElse {
          Union(plans.map { case (p, k) => Project(k, p) })
        }
        val conditions = probe.zip(source.output).map { case (a, b) => EqualTo(a, b) }
        branches.head._1.copy(plan = source, joinCond = conditions)
      }

      def combine(cond: Expression, child: LogicalPlan): Expression = {
        import org.apache.spark.sql.catalyst.expressions.Not

        val terms = splitConjunctivePredicates(cond)
        // Only top-level NOT EXISTS is two-valued here. NOT IN has different
        // null semantics, and no exclusion may be pulled out of a disjunction.
        val (rest, exclusions) = terms.partitionMap {
          case term @ Not(e: Exists) =>
            keys(e, child.outputSet).map { case (probe, k) => (probe, (e, k)) }.toRight(term)
          case term => Left(term)
        }
        if (exclusions.size >= 2 &&
            exclusions.forall(b => sameKeys(b._1, exclusions.head._1))) {
          val merged = mergeExists(exclusions.head._1, exclusions.map(_._2))
          buildBalancedPredicate(rest.map(combine(_, child, terms)) :+ Not(merged), And.apply)
        } else {
          combine(cond, child, terms)
        }
      }

      private def combine(
          cond: Expression,
          child: LogicalPlan,
          requiredFilters: Seq[Expression]): Expression = cond match {
        case or: Or =>
          val terms = splitDisjunctivePredicates(or)
          val branches = terms.collect { case e: Exists => e }.flatMap { e =>
            keys(e, child.outputSet).map { case (probe, k) => (probe, (e, k)) }
          }
          if (branches.size == terms.size &&
              branches.forall(b => sameKeys(b._1, branches.head._1)) &&
              branches.flatMap(_._2._2).map(_.exprId).distinct.size ==
                branches.size * branches.head._1.size) {
            mergeExists(branches.head._1, branches.map(_._2))
          } else {
            combineLists(or, child, terms, branches)
          }
        case e: Exists => selfExists(e, child, requiredFilters).getOrElse(e)
        case in: InSubquery => selfTest(in, child, requiredFilters).getOrElse(in)
        case And(l, r) =>
          And(combine(l, child, requiredFilters), combine(r, child, requiredFilters))
        case _ => cond
      }
    }

    val grouped = plan.transformDownWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
      case a @ Aggregate(_, _, Project(cols, f @ Filter(_, scan: LogicalRelation)), None)
          if cols.forall(_.isInstanceOf[Attribute]) && f.containsPattern(PLAN_EXPRESSION) =>
        Membership.grouped(a, f, scan)
      case a @ Aggregate(_, _, f @ Filter(_, scan: LogicalRelation), None)
          if f.containsPattern(PLAN_EXPRESSION) =>
        Membership.grouped(a, f, scan)
    }
    grouped.transformUpWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
      case f @ Filter(cond, child) if cond.containsPattern(PLAN_EXPRESSION) =>
        f.copy(condition = Membership.combine(cond, child))
    }
  }

  // Constraint inference can copy an IN subquery to both sides of an inner
  // equality. Retain the test on the small lookup and avoid a second semi
  // join on the fact rows. The inner join still rejects nulls and preserves
  // every matching lookup row, including duplicates.
  private[sql] def pruneRedundantMembership(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{ListQuery, PredicateHelper}
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    // Even a deterministic plan can select arbitrary keys with LIMIT or FIRST.
    def supported(node: LogicalPlan): Boolean = node match {
      case _: LogicalRelation | _: LocalRelation => true
      case _: Filter | _: Project | _: Join | _: Union => true
      case a: Aggregate => a.aggregateExpressions.forall {
        case _: Attribute => true
        case Alias(e: AggregateExpression, _) => e.aggregateFunction.isInstanceOf[BitOrAgg]
        case _ => false
      }
      case _ => false
    }

    def stable(p: LogicalPlan): Boolean = !p.isStreaming && p.deterministic &&
      !p.exists(node => !supported(node)) && p.subqueriesAll.isEmpty

    object Membership extends PredicateHelper {
      def unapply(p: LogicalPlan): Option[(Project, Filter, Attribute, ListQuery)] = p match {
        case pr @ Project(cols, f @ Filter(cond, _: LogicalRelation))
            if cols.forall(_.isInstanceOf[Attribute]) =>
          splitConjunctivePredicates(cond).partition(_.isInstanceOf[InSubquery]) match {
            case (Seq(InSubquery(Seq(key: Attribute), q)), rest)
                if pr.outputSet.contains(key) && isIntegralOrDateType(key.dataType) &&
                  q.outerAttrs.isEmpty && q.joinCond.isEmpty && q.hint.isEmpty &&
                  rest.nonEmpty && rest.forall {
                    case IsNotNull(_: Attribute) => true
                    case _ => false
                  } =>
              Some((pr, f.copy(condition = rest.reduceLeft(And)), key, q))
            case _ => None
          }
        case _ => None
      }
    }

    plan.transformUp {
      case j @ Join(Membership(left, l, a, x), Membership(right, r, b, y), Inner,
          Some(eq @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)
          if j.duplicateResolved && eq.references.contains(a) && eq.references.contains(b) &&
            a.dataType == b.dataType && x == y && stable(x.plan) =>
        val limit = j.conf.autoBroadcastJoinThreshold
        if (left.stats.sizeInBytes > limit && right.stats.sizeInBytes <= limit) {
          j.copy(left = left.copy(child = l))
        } else if (right.stats.sizeInBytes > limit && left.stats.sizeInBytes <= limit) {
          j.copy(right = right.copy(child = r))
        } else {
          j
        }
    }
  }

  private def optimizeSmallDomainSemiJoins(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, EqualTo, KnownNotNull, ScalarSubquery, SubqueryExpression}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, LeftSemi}
    import org.apache.spark.sql.catalyst.plans.logical._
    import org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION
    import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
    import org.apache.spark.sql.types.{IntegerType, LongType}

    val LARGE_SEMI_LEFT_BYTES = 2L * 1024L * 1024L * 1024L
    val MAX_DEDUP_SEMI_NDV = BigInt(1000000L)
    val MAX_SCALAR_FILTER_SEMI_NDV = BigInt(15000000L)

    def hasLargeLeftFact(p: LogicalPlan): Boolean = p.exists {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation => fs.location.sizeInBytes >= LARGE_SEMI_LEFT_BYTES
          case _ => false
        }
      case _ => false
    }

    def traceOriginNdv(p: LogicalPlan, target: Attribute): Option[BigInt] = p match {
      case lr: LogicalRelation if lr.outputSet.contains(target) =>
        lr.catalogTable
          .flatMap(_.stats)
          .flatMap(_.colStats.get(target.name))
          .flatMap(_.distinctCount)
      case Project(projList, ch) =>
        projList.find(_.exprId == target.exprId) match {
          case Some(a: Attribute) => traceOriginNdv(ch, a)
          case Some(Alias(a: Attribute, _)) => traceOriginNdv(ch, a)
          case Some(Alias(KnownNotNull(a: Attribute), _)) =>
            traceOriginNdv(ch, a)
          case _ => None
        }
      case Filter(_, ch) => traceOriginNdv(ch, target)
      case SubqueryAlias(_, ch) => traceOriginNdv(ch, target)
      case Join(l, r, _, _, _) =>
        if (l.outputSet.contains(target)) traceOriginNdv(l, target)
        else if (r.outputSet.contains(target)) traceOriginNdv(r, target)
        else None
      case agg: Aggregate =>
        agg.aggregateExpressions.find(_.exprId == target.exprId) match {
          case Some(a: Attribute) => traceOriginNdv(agg.child, a)
          case Some(Alias(a: Attribute, _)) => traceOriginNdv(agg.child, a)
          case Some(Alias(KnownNotNull(a: Attribute), _)) =>
            traceOriginNdv(agg.child, a)
          case _ => None
        }
      case _ => None
    }

    def hasMultiKeyAggTop(p: LogicalPlan): Boolean = p match {
      case agg: Aggregate => agg.groupingExpressions.size >= 2
      case Project(_, ch) => hasMultiKeyAggTop(ch)
      case Filter(_, ch) => hasMultiKeyAggTop(ch)
      case SubqueryAlias(_, ch) => hasMultiKeyAggTop(ch)
      case _ => false
    }

    def hasScalarSubqueryFilterOnSingleKeyAgg(p: LogicalPlan): Boolean = p match {
      case Project(_, ch) => hasScalarSubqueryFilterOnSingleKeyAgg(ch)
      case SubqueryAlias(_, ch) => hasScalarSubqueryFilterOnSingleKeyAgg(ch)
      case Filter(cond, agg: Aggregate) if agg.groupingExpressions.size == 1 =>
        cond.exists(_.isInstanceOf[ScalarSubquery])
      case _ => false
    }

    def rewrite(lp: LogicalPlan): LogicalPlan = {
      val mapped = lp.transformUp {
        case f @ Filter(cond, child) if hasLargeLeftFact(child) =>
          val newCond = cond.transformUp {
            case inSub @ org.apache.spark.sql.catalyst.expressions.InSubquery(
                  Seq(lk: Attribute),
                  lq: org.apache.spark.sql.catalyst.expressions.ListQuery)
                if lq.outerAttrs.isEmpty &&
                   lq.joinCond.isEmpty &&
                   lq.hint.isEmpty &&
                   lq.plan.output.size == 1 &&
                   (lk.dataType == LongType || lk.dataType == IntegerType) &&
                   lk.dataType == lq.plan.output.head.dataType =>
              val rk = lq.plan.output.head
              val bcHint = Some(HintInfo(strategy = Some(BROADCAST)))
              traceOriginNdv(lq.plan, rk).flatMap { ndv =>
                if (ndv > 0 && ndv <= MAX_DEDUP_SEMI_NDV) {
                  val newRight = if (hasMultiKeyAggTop(lq.plan)) {
                    val pr = Project(Seq(rk), lq.plan)
                    Aggregate(pr.output, pr.output, pr)
                  } else {
                    lq.plan
                  }
                  Some(inSub.copy(query = lq.copy(plan = newRight, hint = bcHint)))
                } else if (ndv > 0 &&
                    ndv <= MAX_SCALAR_FILTER_SEMI_NDV &&
                    hasScalarSubqueryFilterOnSingleKeyAgg(lq.plan)) {
                  Some(inSub.copy(query = lq.copy(hint = bcHint)))
                } else {
                  None
                }
              }.getOrElse(inSub)
          }
          if (newCond eq cond) f else f.copy(condition = newCond)
        case j @ Join(
              left,
              right,
              LeftSemi | LeftAnti,
              Some(EqualTo(a1: Attribute, a2: Attribute)),
              hint)
            if hint.rightHint.isEmpty &&
               (a1.dataType == LongType || a1.dataType == IntegerType) &&
               a1.dataType == a2.dataType &&
               hasLargeLeftFact(left) =>
          val rkJoinOpt =
            if (left.outputSet.contains(a1) && right.outputSet.contains(a2)) Some(a2)
            else if (left.outputSet.contains(a2) && right.outputSet.contains(a1)) Some(a1)
            else None
          val rkOpt = rkJoinOpt.flatMap(rj => right.output.find(_.exprId == rj.exprId))
          rkOpt.flatMap { rk =>
            traceOriginNdv(right, rk).flatMap { ndv =>
              val bcHint = JoinHint(hint.leftHint, Some(HintInfo(strategy = Some(BROADCAST))))
              if (ndv > 0 && ndv <= MAX_DEDUP_SEMI_NDV) {
                val newRight = if (hasMultiKeyAggTop(right)) {
                  val pr = Project(Seq(rk), right)
                  Aggregate(pr.output, pr.output, pr)
                } else {
                  right
                }
                Some(j.copy(right = newRight, hint = bcHint))
              } else if (ndv > 0 &&
                  ndv <= MAX_SCALAR_FILTER_SEMI_NDV &&
                  hasScalarSubqueryFilterOnSingleKeyAgg(right)) {
                Some(j.copy(hint = bcHint))
              } else {
                None
              }
            }
          }.getOrElse(j)
      }
      mapped.transformAllExpressionsWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
        case sub: SubqueryExpression =>
          val np = rewrite(sub.plan)
          if (np eq sub.plan) sub else sub.withNewPlan(np)
      }
    }

    if (plan.isStreaming || !plan.resolved) plan else rewrite(plan)
  }

  // sameResult alone does not rule out order-sensitive aggregates (first, last, etc.).
  private[exchange] def simpleSum(agg: Aggregate): Boolean = agg.aggregateExpressions match {
    case Seq(_: Attribute, Alias(a: AggregateExpression, _)) =>
      a.aggregateFunction.isInstanceOf[Sum] && !a.isDistinct && a.filter.isEmpty &&
        a.aggregateFunction.children.forall(_.isInstanceOf[Attribute])
    case _ => false
  }

  // GROUP BY k after filtering on k IN (SELECT k ... GROUP BY k HAVING p)
  // can evaluate p directly if both aggregates compute exactly the same groups and values.
  private[sql] def foldSelfMembership(plan: LogicalPlan): LogicalPlan = {
    val qualified = mutable.HashMap.empty[LogicalPlan, LogicalPlan]
    val folded = plan.transformUp {
      case agg: Aggregate if agg.groupingExpressions.size == 1 =>
        agg.child match {
          case project @ Project(_, Filter(And(InSubquery(Seq(key: Attribute), query),
              IsNotNull(nonNull)), scan: LogicalRelation))
              if key.semanticEquals(nonNull) && agg.groupingExpressions.head.semanticEquals(key) &&
                 agg.output.headOption.exists(_.semanticEquals(key)) &&
                 query.outerAttrs.isEmpty && query.joinCond.isEmpty && query.hint.isEmpty =>
            query.plan match {
              case Project(Seq(innerKey: Attribute), Filter(having, inner: Aggregate))
                  if inner.output.headOption.exists(_.semanticEquals(innerKey)) &&
                     inner.groupingExpressions.size == 1 &&
                     inner.groupingExpressions.head.semanticEquals(innerKey) &&
                     having.deterministic && !SubqueryExpression.hasSubquery(having) &&
                     having.references.subsetOf(inner.outputSet) =>
                val grouped = agg.copy(child = project.copy(child = scan))
                if (simpleSum(inner) && grouped.deterministic && inner.deterministic &&
                    grouped.sameResult(inner)) {
                  // Keep the subquery's complete aggregation. The outer node can carry
                  // pushdown tags that allow partial groups, which cannot evaluate HAVING.
                  val output = inner.output.zip(agg.output).map { case (from, to) =>
                    Alias(from, to.name)(exprId = to.exprId, qualifier = to.qualifier,
                      explicitMetadata = Some(to.metadata))
                  }
                  val matching = Filter(And(IsNotNull(innerKey), having), inner)
                  qualified.put(query.plan, Project(Seq(innerKey), matching))
                  Project(output, matching)
                } else {
                  agg
                }
              case _ => agg
            }
          case _ => agg
        }
    }

    // A positive IN conjunct rejects both false and unknown. Filter nulls in its
    // other occurrences too, so their aggregate exchanges remain reusable.
    def alignConjunct(expr: Expression): Expression = expr match {
      case And(l, r) => And(alignConjunct(l), alignConjunct(r))
      case in @ InSubquery(Seq(_: Attribute), query)
          if query.outerAttrs.isEmpty && query.joinCond.isEmpty && query.hint.isEmpty =>
        qualified.get(query.plan).map(p => in.copy(query = query.copy(plan = p))).getOrElse(in)
      case _ => expr
    }

    if (qualified.isEmpty) folded else folded.transformUp {
      case f: Filter => f.copy(condition = alignConjunct(f.condition))
    }
  }

  // Join the narrow key mapping to grouped measures before carrying string payloads
  // through another exchange. Both joins remain inner, including duplicate matches.
  private[sql] def deferWideLookup(plan: LogicalPlan): LogicalPlan = {
    def connects(eq: EqualTo, left: LogicalPlan, right: LogicalPlan): Boolean =
      eq.children.forall(_.isInstanceOf[Attribute]) &&
        eq.references.intersect(left.outputSet).size == 1 &&
        eq.references.intersect(right.outputSet).size == 1

    def nullChecks(e: Expression): Boolean = e match {
      case And(l, r) => nullChecks(l) && nullChecks(r)
      case IsNotNull(_: Attribute) => true
      case _ => false
    }

    def grouped(node: LogicalPlan, eq: EqualTo): Boolean = node match {
      case a: Aggregate => a.groupingExpressions match {
        case Seq(k: Attribute) => eq.references.contains(k)
        case _ => false
      }
      case Project(Seq(Alias(k: Attribute, _), Alias(_: Attribute, _)),
          Filter(_, a: Aggregate)) =>
        a.groupingExpressions == Seq(k) && eq.references.contains(node.output.head)
      case _ => false
    }

    // foldSelfMembership can leave a second copy of the same positive membership
    // test on the mapping. The inner equality already enforces that test, including
    // rejection of null keys. Only drop the exact same filtered aggregate.
    def removeMembership(mapping: Project, measures: LogicalPlan, eq: EqualTo): Project =
      (mapping.child, measures) match {
        case (f @ Filter(And(InSubquery(Seq(k: Attribute), q), rest), _),
            Project(Seq(Alias(key: Attribute, _), Alias(_: Attribute, _)),
              having @ Filter(_, a: Aggregate)))
            if eq.references.contains(k) && q.outerAttrs.isEmpty && q.joinCond.isEmpty &&
              q.hint.isEmpty && q.plan == Project(Seq(key), having) && simpleSum(a) &&
              nullChecks(rest) =>
          mapping.copy(child = f.copy(condition = rest))
        case _ => mapping
      }

    plan.transformUp {
      case outer @ Join(Project(cols, inner @ Join(
          dim @ Project(payload, Filter(checks, _: LogicalRelation)),
          mapping @ Project(keys, Filter(_, _: LogicalRelation)), Inner,
          Some(lookup: EqualTo), JoinHint.NONE)), measures, Inner,
          Some(eq: EqualTo), JoinHint.NONE)
          if cols.forall(_.isInstanceOf[Attribute]) && keys.forall(_.isInstanceOf[Attribute]) &&
            payload.forall(_.isInstanceOf[Attribute]) && nullChecks(checks) &&
            payload.exists(_.dataType.isInstanceOf[org.apache.spark.sql.types.StringType]) &&
            !keys.exists(_.dataType.isInstanceOf[org.apache.spark.sql.types.StringType]) &&
            inner.outputSet.intersect(measures.outputSet).isEmpty &&
            connects(lookup, dim, mapping) && connects(eq, mapping, measures) &&
            grouped(measures, eq) && outer.deterministic =>
        val probe = removeMembership(mapping, measures, eq)
        val joined = outer.copy(left = probe)
        val needed = AttributeSet(outer.output) ++ lookup.references
        val narrow = Project(joined.output.filter(needed.contains), joined)
        Project(outer.output, inner.copy(right = narrow))
    }
  }

  private object OuterInput {
    import org.apache.spark.sql.catalyst.expressions.{BinaryComparison, Coalesce, IsNull, Or}
    import org.apache.spark.sql.catalyst.plans.LeftOuter

    // A filter may keep both unmatched rows and selected matches. Leave it
    // above the outer join so rejected matches never become null-extended rows.
    private def supportedFilter(
        test: Expression,
        cond: Expression,
        right: AttributeSet): Boolean = {
      def missing(e: Expression): Boolean = e match {
        case IsNull(k: Attribute) => right.contains(k) && cond.references.contains(k)
        case _ => false
      }
      // A default can apply to a missing row or to a null payload on a match.
      // Neither case changes membership on the preserved side. Only move past
      // literal defaults and bounds so we never skip evaluating a user function.
      def defaulted(e: Expression): Boolean = e match {
        case Coalesce(Seq(a: Attribute, _: Literal)) => right.contains(a)
        case _ => false
      }
      // Keep the whole filter above the join. Every branch of a compound
      // range must be safe to skip for probe rows rejected by the lookup.
      def defaultedRange(e: Expression): Boolean = e match {
        case And(a, b) => defaultedRange(a) && defaultedRange(b)
        case Or(a, b) => defaultedRange(a) && defaultedRange(b)
        case c: BinaryComparison if !c.throwable =>
          (defaulted(c.left) && c.right.isInstanceOf[Literal]) ||
            (defaulted(c.right) && c.left.isInstanceOf[Literal])
        case _ => false
      }
      test match {
        case Or(a, b) if missing(a) || missing(b) =>
          !test.throwable && !SubqueryExpression.hasSubquery(test)
        case _ => missing(test) || defaultedRange(test)
      }
    }

    // A projection can expose the optional payload directly, without testing
    // it first. In either shape the lookup must depend only on preserved rows.
    def unapply(input: LogicalPlan): Option[(Join, Option[Filter])] = input match {
      case f @ Filter(test, j @ Join(_, right, LeftOuter, Some(cond), JoinHint.NONE))
          if supportedFilter(test, cond, right.outputSet) => Some((j, Some(f)))
      case j @ Join(_, _, LeftOuter, Some(_), JoinHint.NONE) => Some((j, None))
      case _ => None
    }
  }

  private[sql] def filterProbeBeforeOuterJoin(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{AttributeMap, Or}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, LeftSemi}

    def across(a: Attribute, b: Attribute, join: Join): Boolean =
      (join.left.outputSet.contains(a) && join.right.outputSet.contains(b)) ||
        (join.left.outputSet.contains(b) && join.right.outputSet.contains(a))

    // Only conjunctive equalities constrain every match. For an inner lookup
    // require a unique build key so the lookup cannot multiply shuffle rows.
    def canFilter(join: Join, condition: Expression): Boolean = {
      def buildKeys(e: Expression): AttributeSet = e match {
        case And(a, b) => buildKeys(a) ++ buildKeys(b)
        case eq: EqualTo => eq.references.intersect(join.right.outputSet)
        case _ => AttributeSet.empty
      }
      val keys = buildKeys(condition)
      keys.nonEmpty && (join.joinType != Inner || join.right.distinctKeys.exists(_.forall {
        case a: Attribute => keys.contains(a)
        case _ => false
      }))
    }

    def supported(e: Expression, join: Join, allowResidual: Boolean): Boolean = e match {
      case And(a, b) => supported(a, join, allowResidual) && supported(b, join, allowResidual)
      case Or(a, b) if allowResidual => supported(a, join, true) && supported(b, join, true)
      case EqualTo(a: Attribute, b: Attribute) => across(a, b, join)
      case LessThan(a: Attribute, b: Attribute) if allowResidual => across(a, b, join)
      case LessThanOrEqual(a: Attribute, b: Attribute) if allowResidual => across(a, b, join)
      case GreaterThan(a: Attribute, b: Attribute) if allowResidual => across(a, b, join)
      case GreaterThanOrEqual(a: Attribute, b: Attribute) if allowResidual => across(a, b, join)
      case _ => false
    }

    plan.transformUpWithSubqueries {
      case lookup @ Join(p @ Project(cols, OuterInput(j, filter)),
          dim, LeftSemi | LeftAnti | Inner, Some(keys), JoinHint.NONE)
          if j.duplicateResolved && lookup.duplicateResolved &&
            j.condition.exists(supported(_, j, allowResidual = false)) &&
            cols.forall {
              case _: Attribute | Alias(_: Attribute, _) => true
              case _ => false
            } &&
            supported(keys, lookup, allowResidual = true) &&
            j.outputSet.intersect(dim.outputSet).isEmpty &&
            dim.stats.sizeInBytes <= SQLConf.get.autoBroadcastJoinThreshold &&
            lookup.deterministic && canFilter(lookup, keys) =>
        // Resolve both hash keys and residuals before testing which side supplies
        // them. Keep the aliases above the outer join to preserve their IDs.
        val aliases = AttributeMap(cols.collect {
          case a @ Alias(source: Attribute, _) => a.toAttribute -> source
        })
        val condition = keys.transform {
          case a: Attribute if aliases.contains(a) => aliases(a)
        }
        if (condition.references.subsetOf(j.left.outputSet ++ dim.outputSet)) {
          val early = lookup.copy(left = j.left, condition = Some(condition))
          val joined = j.copy(left = early)
          p.copy(projectList = cols ++ lookup.output.drop(cols.size),
            child = filter.map(_.copy(child = joined)).getOrElse(joined))
        } else {
          lookup
        }
    }
  }

  /**
   * Two facts joined on a coarse key can generate many pairs only to discard
   * them in later lookups (e.g. both dates must map to the same week). Attach
   * each lookup to its fact and include the shared key in the fact join.
   */
  // In (D join A on d = a) join B on (a, x) = (b, y), every surviving b
  // must occur in D. Reuse a selective broadcast as a semi join before B's
  // shuffle. The same implication holds for A LEFT SEMI JOIN D. Keep the
  // original join in either case to preserve its handling of duplicate keys.
  private[sql] def pruneJoinInputs(
      plan: LogicalPlan,
      hintedOnly: Boolean = false): LogicalPlan = {
    import org.apache.spark.sql.catalyst.plans.logical.{BROADCAST, HintInfo}
    import org.apache.spark.sql.catalyst.expressions.{Contains, EndsWith, In, InSet, Or, PredicateHelper, StartsWith}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, LeftOuter, RightOuter}

    val broadcast = Some(HintInfo(strategy = Some(BROADCAST)))
    val semiHint = if (hintedOnly) JoinHint(None, broadcast) else JoinHint.NONE
    val broadcastLimit = SQLConf.get.autoBroadcastJoinThreshold

    def parquet(scan: LogicalRelation): Boolean = scan.relation match {
      case fs: HadoopFsRelation => fs.fileFormat.isInstanceOf[ParquetFileFormat]
      case _ => false
    }

    // A range can still leave most of a large scan to shuffle. Only add a
    // membership test in that case when we can reuse an existing broadcast.
    def eligibleFilter(e: Expression, allowRange: Boolean): Boolean = e match {
      case And(l, r) => eligibleFilter(l, allowRange) && eligibleFilter(r, allowRange)
      case IsNotNull(_: Attribute) => true
      case _: GreaterThan | _: GreaterThanOrEqual | _: LessThan | _: LessThanOrEqual
          if allowRange =>
        e.children.head.isInstanceOf[Attribute] && e.children.last.isInstanceOf[Literal]
      case _ => false
    }

    def largeInput(p: LogicalPlan, reuseOnly: Boolean): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
        largeInput(child, reuseOnly)
      case Filter(cond, child) if eligibleFilter(cond, reuseOnly) =>
        largeInput(child, reuseOnly)
      // Apply one membership test to the union output before its shuffle. This
      // keeps branch attributes local and preserves duplicates across branches.
      case u: Union if reuseOnly && !u.byName && u.children.size > 1 =>
        u.children.forall(largeInput(_, reuseOnly))
      case scan: LogicalRelation => parquet(scan) && scan.stats.sizeInBytes >= (2L << 30)
      case _ => false
    }

    object LookupFilter extends PredicateHelper {
      // A short membership list can restrict the build just like an equality.
      // Keep any literal bounds with it, but never infer selectivity from a
      // range alone. Long lists may cover most of the dimension.
      private val maxChoices = 10

      // Keep the entire predicate on one shared lookup. Splitting overlapping
      // alternatives into separate joins could duplicate matches. Bound the
      // number of alternatives just like an IN list, and require an equality
      // in every branch, even when Catalyst has inferred extra null checks.
      private def boundedAlternatives(e: Or): Boolean = {
        val branches = splitDisjunctivePredicates(e)
        branches.size <= maxChoices && branches.forall { branch =>
          val terms = splitConjunctivePredicates(branch)
          terms.exists(_.isInstanceOf[EqualTo]) && terms.forall {
            case EqualTo(_: Attribute, _: Literal) => true
            case term => eligibleFilter(term, allowRange = true)
          }
        }
      }

      def selective(e: Expression, reuse: Boolean): Boolean = {
        val terms = splitConjunctivePredicates(e)
        def restricts(term: Expression): Boolean = term match {
          case EqualTo(_: Attribute, _: Literal) | Contains(_: Attribute, _: Literal) |
              StartsWith(_: Attribute, _: Literal) | EndsWith(_: Attribute, _: Literal) => true
          case In(_: Attribute, values) =>
            values.size <= maxChoices && values.forall(_.isInstanceOf[Literal])
          case InSet(_: Attribute, values) => values.size <= maxChoices
          case alternatives: Or => reuse && boundedAlternatives(alternatives)
          case _ => false
        }
        terms.exists(restricts) && terms.forall {
          case IsNotNull(_: Attribute) | GreaterThanOrEqual(_: Attribute, _: Literal) |
              LessThanOrEqual(_: Attribute, _: Literal) => true
          case term => restricts(term)
        }
      }
    }

    // A HAVING predicate can only remove groups. Keep it above the aggregate
    // and avoid skipping any potentially throwing or nondeterministic evaluation.
    object Grouped {
      private def simple(e: Expression): Boolean = e match {
        case And(l, r) => simple(l) && simple(r)
        case IsNotNull(_: Attribute) => true
        case _: EqualTo | _: GreaterThan | _: GreaterThanOrEqual | _: LessThan |
            _: LessThanOrEqual => e.children.forall {
          case _: Attribute | _: Literal => true
          case _ => false
        }
        case _ => false
      }

      def unapply(p: LogicalPlan): Option[Aggregate] = p match {
        case a: Aggregate => Some(a)
        case Filter(cond, a: Aggregate) if simple(cond) => Some(a)
        case _ => None
      }

      def prunable(a: Aggregate): Boolean =
        canPruneGroups(a, allowFilters = true, allowDistinctCount = true, allowKeyAliases = true)

      // Resolve each grouping output by ID. Aliases stay on the aggregate, but
      // the membership test below it must use the corresponding input column.
      def inputKey(a: Aggregate, key: Attribute): Option[Attribute] =
        a.aggregateExpressions.filter(_.exprId == key.exprId) match {
          case Seq(source: Attribute) => Some(source)
          case Seq(Alias(source: Attribute, _)) => Some(source)
          case _ => None
        }

      def rebuild(layer: LogicalPlan, agg: Aggregate, child: LogicalPlan): LogicalPlan = {
        val reduced = agg.copy(child = child)
        layer match {
          case f: Filter => f.copy(child = reduced)
          case _ => reduced
        }
      }
    }

    // Reused exchanges can have distinct adaptive stage IDs. Compare their
    // logical inputs, but keep the original stage when building the semi join.
    def sourceOf(build: LogicalPlan): LogicalPlan = build match {
      case stage: org.apache.spark.sql.execution.adaptive.LogicalQueryStage
          if hintedOnly => stage.logicalPlan
      case _ => build
    }

    def reusable(build: LogicalPlan): Boolean =
      (build.output.size == 1 || hintedOnly) && SQLConf.get.exchangeReuseEnabled

    def selectiveLookup(input: LogicalPlan): Boolean = input match {
      case Project(cols, Filter(cond, scan: LogicalRelation)) =>
        cols.forall(_.isInstanceOf[Attribute]) && parquet(scan) &&
          LookupFilter.selective(cond, reusable(input))
      // When a grouped lookup follows the fact join, both inputs can
      // share its surviving keys. Keep HAVING on the broadcast so rejected
      // groups cannot contribute keys to either membership test.
      case Project(Seq(key: Attribute), Filter(_, _: Aggregate)) =>
        selectiveHaving(input, key)
      // A match can come from any branch. Reuse the complete key union once,
      // leaving overlapping keys in the original join for their multiplicity.
      case u: Union if !u.byName && u.children.size > 1 && reusable(u) =>
        u.children.forall {
          case branch @ Project(Seq(_: Attribute), _: Filter) => selectiveLookup(branch)
          case _ => false
        }
      // A dimension may itself be filtered by a smaller lookup on a different
      // key. Reuse the filtered dimension, never the inner lookup's key set.
      case Project(Seq(_: Attribute), Join(
          left @ Project(cols, Filter(bounds, dim: LogicalRelation)),
          right @ Project(Seq(_: Attribute), _: Filter),
          LeftSemi, Some(eq @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE))
          if !hintedOnly && reusable(input) =>
        cols.forall(_.isInstanceOf[Attribute]) && eligibleFilter(bounds, allowRange = true) &&
          eq.references.intersect(left.outputSet).size == 1 &&
          eq.references.intersect(right.outputSet).size == 1 &&
          parquet(dim) && selectiveLookup(right) &&
          right.stats.sizeInBytes <= broadcastLimit
      case _ => false
    }

    // HAVING can select a small set of keys even when the scan has no selective
    // predicate. Reuse the broadcast after aggregation. Moving the test to the
    // scan would change which rows contribute to each group's result.
    def selectiveHaving(source: LogicalPlan, key: Attribute): Boolean = {
      def parquetInput(p: LogicalPlan): Boolean = p match {
        case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
          parquetInput(child)
        case Filter(cond, child) if eligibleFilter(cond, allowRange = true) =>
          parquetInput(child)
        // Groups can span UNION ALL branches. Check every input for safety,
        // but test membership only against the combined result of HAVING.
        case u: Union if !u.byName && u.children.size > 1 =>
          u.children.forall(parquetInput)
        case scan: LogicalRelation => parquet(scan)
        case _ => false
      }

      source match {
        case Project(Seq(out: Attribute), Filter(cond,
            agg @ Aggregate(groups, _, child, _))) =>
          // Several surviving groups can project the same lookup key. The
          // semi join tests existence only. Keep the original grouped build
          // on the final join so each surviving group still produces a match.
          reusable(source) && out.semanticEquals(key) &&
            groups.exists(_.semanticEquals(key)) &&
            // Share the completed lookup, including FILTER and DISTINCT.
            // A zero filtered count can itself qualify a group for membership.
            canPruneGroups(agg, allowFilters = true, allowDistinctCount = true,
              allowConditionalCount = true) &&
            LookupFilter.selective(cond, reuse = true) && parquetInput(child)
        case _ => false
      }
    }

    def renamedKey(
        outputs: Seq[org.apache.spark.sql.catalyst.expressions.NamedExpression],
        key: Attribute): Option[Attribute] = {
      outputs.filter(_.exprId == key.exprId) match {
        case Seq(Alias(source: Attribute, _)) => Some(source)
        case _ => None
      }
    }

    def lookup(
        p: LogicalPlan,
        key: Attribute): Option[(LogicalPlan, Attribute)] = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => lookup(child, key)
      // A rename preserves membership. Trace the output by expression ID, keeping
      // the alias on the probe and the original key on the shared exchange.
      case Project(cols, child) if cols.forall {
          case _: Attribute | Alias(_: Attribute, _) => true
          case _ => false
        } =>
        renamedKey(cols, key).flatMap(lookup(child, _)).filter(p => reusable(p._1))
      // A union key is constrained only if every branch uses the same broadcast
      // column. Match both the union key and the build key by position because
      // different branches can assign different expression IDs to each.
      case u: Union if !u.byName && u.children.size > 1 &&
          u.outputSet.size == u.output.size && u.outputSet.contains(key) =>
        val index = u.output.indexWhere(_.semanticEquals(key))
        lookup(u.children.head, u.children.head.output(index)).filter { case (build, column) =>
          val ordinal = build.output.indexWhere(_.semanticEquals(column))
          // Without a hint, require a key-only exchange that Spark can share
          // with every branch. Narrowing a wider lookup would add a broadcast.
          (hintedOnly || reusable(build)) && u.children.tail.forall { child =>
            lookup(child, child.output(index)).exists { case (other, otherColumn) =>
              other.output.lift(ordinal).exists(_.semanticEquals(otherColumn)) &&
                sourceOf(build).sameResult(sourceOf(other))
            }
          }
        }
      // Each group inherits its key from at least one input row. Trace only
      // unchanged grouping attributes, never aggregate results or global totals.
      case Grouped(a) if a.groupingExpressions.exists(_.semanticEquals(key)) &&
          a.aggregateExpressions.exists(_.semanticEquals(key)) =>
        lookup(a.child, key)
      case Grouped(a) =>
        renamedKey(a.aggregateExpressions, key)
          .filter(source => a.groupingExpressions.exists(_.semanticEquals(source)))
          .flatMap(lookup(a.child, _)).filter(p => reusable(p._1))
      // An outer or anti join does not require a match in its build. Only
      // carry an earlier membership constraint through the preserved probe.
      case Join(l, _, LeftOuter | LeftAnti, _, hint) if hintedOnly &&
          hint == semiHint && l.outputSet.contains(key) =>
        lookup(l, key)
      case Join(_, r, RightOuter, _, hint) if hintedOnly &&
          hint == JoinHint(broadcast, None) && r.outputSet.contains(key) =>
        lookup(r, key)
      case Join(l, r, kind @ (Inner | LeftSemi),
          Some(JoinKeys.LookupKey(EqualTo(a: Attribute, b: Attribute))), hint)
          if hint == JoinHint.NONE || hintedOnly =>
        // The outer equality can refer to either side of d = a. When the build is
        // hinted, follow the hint even if the outer join uses d directly.
        val keyOnLeft = l.outputSet.contains(key)
        val buildLeft = if (hint == JoinHint.NONE) {
          // An inner join can project the dimension key instead of the fact key.
          // Follow that side only for a reusable key-only broadcast when the
          // opposite input is too large to be the automatic build.
          val (owner, other) = if (keyOnLeft) (l, r) else (r, l)
          if (kind == Inner && (a.semanticEquals(key) || b.semanticEquals(key)) &&
              reusable(owner) && owner.stats.sizeInBytes <= broadcastLimit &&
              other.stats.sizeInBytes > broadcastLimit) {
            keyOnLeft
          } else {
            !keyOnLeft
          }
        } else {
          kind == Inner && hint.leftHint.isDefined
        }
        val (probe, build, buildHint) = if (buildLeft) {
          (r, l, JoinHint(broadcast, None))
        } else {
          (l, r, JoinHint(None, broadcast))
        }
        val (buildKey, probeKey) = if (build.outputSet.contains(a)) (a, b) else (b, a)
        val source = sourceOf(build)
        // DISTINCT on the lookup key changes multiplicity but not membership.
        // Inspect its input for selectivity, retaining the aggregate (or its
        // adaptive stage) so the semi join reuses the original broadcast.
        val lookupInput = source match {
          case Aggregate(Seq(group: Attribute), Seq(out: Attribute), child, _)
              if (hintedOnly || SQLConf.get.exchangeReuseEnabled) &&
                group.semanticEquals(buildKey) && out.semanticEquals(buildKey) =>
            child
          // A key-only projection above HAVING is also a membership lookup.
          // Inspect the scan below it, but only broadcast groups that survived.
          case Project(Seq(out: Attribute), Grouped(agg))
              if SQLConf.get.exchangeReuseEnabled && out.semanticEquals(buildKey) &&
                agg.groupingExpressions.size == 1 &&
                agg.groupingExpressions.head.semanticEquals(buildKey) && canPruneGroups(agg) =>
            agg.child
          case _ => source
        }
        lookupInput match {
          case p if (a.semanticEquals(key) || b.semanticEquals(key)) &&
                build.outputSet.contains(buildKey) && probe.outputSet.contains(probeKey) &&
                (selectiveLookup(p) || selectiveHaving(source, buildKey)) &&
                (if (hintedOnly) {
                   val isBroadcastStage = hint == JoinHint.NONE && (build match {
                     case stg: org.apache.spark.sql.execution.adaptive.LogicalQueryStage =>
                       stg.physicalPlan.isInstanceOf[
                         org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec]
                     case _ => false
                   })
                   (hint == buildHint || isBroadcastStage) &&
                     build.output == source.output &&
                     build.outputSet.size == build.output.size
                 } else build.stats.sizeInBytes <= broadcastLimit) =>
            // Keep the original build so the caller can check exchange reuse
            // without retracing the probe through joins, grouping and HAVING.
            Some((build, buildKey))
          // An intervening broadcast join can drop or duplicate probe rows, but it
          // cannot introduce new values of a key carried through from the probe.
          // Follow only that side, leaving both the join and its hint in place.
          case _ if hintedOnly && hint == buildHint && probe.outputSet.contains(key) &&
              build.outputSet.contains(buildKey) && probe.outputSet.contains(probeKey) =>
            lookup(probe, key)
          case _ if hint == JoinHint.NONE => lookup(if (keyOnLeft) l else r, key)
          case _ => None
        }
      case _ => None
    }

    // Every equality is necessary for a match, even with additional range
    // predicates. Leave the full condition on the join. Avoid changing which
    // rows evaluate arbitrary expressions, including casts that can throw.
    object JoinKeys extends PredicateHelper {
      import org.apache.spark.sql.catalyst.expressions.EqualNullSafe

      // A residual can reject a pair, but cannot supply a required key.
      // Only collect equalities from top-level conjuncts, never from an OR.
      // Restrict skipped comparisons to attributes and literals.
      private def isNormalizedAtom(e: Expression): Boolean = e match {
        case _: Attribute | _: Literal => true
        case org.apache.spark.sql.catalyst.optimizer.NormalizeNaNAndZero(child) =>
          isNormalizedAtom(child)
        case org.apache.spark.sql.catalyst.expressions.KnownFloatingPointNormalized(child) =>
          isNormalizedAtom(child)
        case _ => false
      }

      private def safePredicate(e: Expression): Boolean = e match {
        case And(l, r) => safePredicate(l) && safePredicate(r)
        case Or(l, r) => safePredicate(l) && safePredicate(r)
        case _: EqualTo | _: EqualNullSafe | _: GreaterThan | _: GreaterThanOrEqual |
            _: LessThan | _: LessThanOrEqual => e.children.forall(isNormalizedAtom)
        case _ => false
      }

      // lookup requires ordinary equality in an inner or semi join. Its
      // surviving probe keys cannot be null, so a null target key cannot
      // match even under null-safe equality.
      private val keyPair: PartialFunction[Expression, (Attribute, Attribute)] = {
        case EqualTo(a: Attribute, b: Attribute) => (a, b)
        case EqualNullSafe(a: Attribute, b: Attribute) => (a, b)
      }

      // A range or disjunction can reject a pair after the lookup. Only an
      // ordinary equality required by every match permits a null-rejecting
      // membership test. Leave the full predicate on the original lookup.
      object LookupKey {
        def unapply(cond: Expression): Option[EqualTo] = cond match {
          case eq @ EqualTo(_: Attribute, _: Attribute) => Some(eq)
          case _: And if safePredicate(cond) =>
            splitConjunctivePredicates(cond).filter(keyPair.isDefinedAt) match {
              case Seq(eq: EqualTo) => Some(eq)
              case _ => None
            }
          case _ => None
        }
      }

      def unapply(cond: Expression): Option[Seq[(Attribute, Attribute)]] = cond match {
        case _: And =>
          val terms = splitConjunctivePredicates(cond)
          val keys = terms.collect(keyPair)
          Option.when(keys.nonEmpty && terms.forall(safePredicate))(keys)
        case _ => keyPair.lift(cond).map(Seq(_))
      }
    }

    def prune(
        probe: LogicalPlan,
        target: LogicalPlan,
        keys: Seq[(Attribute, Attribute)],
        requireReuse: Boolean = false): Option[LogicalPlan] = {
      // A key carried unchanged through successive GROUP BYs partitions every
      // level into independent groups. Filter once before the first shuffle,
      // retaining each HAVING above the aggregate whose output it tests.
      @scala.annotation.tailrec
      def descend(
          p: LogicalPlan,
          layers: List[(LogicalPlan, Aggregate)]): (LogicalPlan, List[(LogicalPlan, Aggregate)]) =
        p match {
          // A measure's FILTER controls its contribution, not group existence.
          // Keep it on the reduction so a retained group can still count zero.
          case Grouped(a) if Grouped.prunable(a) =>
            descend(a.child, (p, a) :: layers)
          case _ => (p, layers)
        }

      val (input, layers) = descend(target, Nil)
      val reuseOnly = requireReuse || layers.size > 1
      // With a single summary key the savings come from the detail
      // aggregation shuffle, even when the summary itself can be broadcast.
      val eligible = largeInput(input, reuseOnly = hintedOnly)
      val canChainThroughGrouped = layers.nonEmpty
      if ((!eligible && !canChainThroughGrouped &&
            (hintedOnly || !largeInput(input, reuseOnly = true))) ||
          (layers.isEmpty && keys.size > 1 && probe.stats.sizeInBytes <= broadcastLimit)) {
        None
      } else {
        keys.iterator.flatMap {
          case (a, b) if isIntegralOrDateType(a.dataType) =>
            val (src, dst) = if (probe.outputSet.contains(a)) (a, b) else (b, a)
            // Layers are stored innermost first for rebuilding. Trace the key
            // in the opposite direction, starting at the join.
            for {
              output <- Option.when(probe.outputSet.contains(src) &&
                target.outputSet.contains(dst))(dst)
              column <- layers.foldRight(Option(output)) { case ((_, agg), key) =>
                key.flatMap(Grouped.inputKey(agg, _))
              }
              (build, key) <- lookup(probe, src)
              if ((eligible && !reuseOnly) || reusable(build)) &&
                build.outputSet.intersect(input.outputSet).isEmpty
              prunedInput <- {
                val relation = build match {
                  case Project(_, filtered @ Filter(_, _: LogicalRelation))
                      if !hintedOnly && build.output.size > 1 =>
                    Project(Seq(key), filtered)
                  case _ => build
                }
                if (eligible || largeInput(input, reuseOnly = true)) {
                  Some(Join(input, relation, LeftSemi, Some(EqualTo(column, key)), semiHint))
                } else {
                  def attachSemiToFact(p: LogicalPlan): Option[LogicalPlan] = p match {
                    case _ if largeInput(p, reuseOnly = true) &&
                        p.outputSet.intersect(relation.outputSet).isEmpty =>
                      Some(Join(p, relation, LeftSemi, Some(EqualTo(column, key)), semiHint))
                    case pr @ Project(cols, child)
                        if pr.outputSet.contains(column) &&
                           cols.forall(_.isInstanceOf[Attribute]) =>
                      attachSemiToFact(child).map(c => pr.copy(child = c))
                    case j @ Join(jl, jr, Inner | LeftSemi,
                        Some(EqualTo(_: Attribute, _: Attribute)), jHint)
                        if !j.expressions.flatMap(_.references).contains(column) =>
                      if (jl.outputSet.contains(column) &&
                          (jHint == JoinHint.NONE || (hintedOnly && jHint.leftHint.isEmpty)) &&
                          (jr.stats.sizeInBytes <= broadcastLimit ||
                            (hintedOnly && jHint.rightHint.isDefined))) {
                        attachSemiToFact(jl).map(nl => j.copy(left = nl))
                      } else if (jr.outputSet.contains(column) && j.joinType == Inner &&
                          (jHint == JoinHint.NONE || (hintedOnly && jHint.rightHint.isEmpty)) &&
                          (jl.stats.sizeInBytes <= broadcastLimit ||
                            (hintedOnly && jHint.leftHint.isDefined))) {
                        attachSemiToFact(jr).map(nr => j.copy(right = nr))
                      } else {
                        None
                      }
                    case a @ Aggregate(groups, _, child, _)
                        if Grouped.prunable(a) && groups.exists(_.semanticEquals(column)) =>
                      attachSemiToFact(child).map(nc => a.copy(child = nc))
                    case _ => None
                  }
                  attachSemiToFact(input)
                }
              }
            } yield {
              layers.foldLeft[LogicalPlan](prunedInput) { case (child, (layer, agg)) =>
                Grouped.rebuild(layer, agg, child)
              }
            }
          case _ => None
        }.nextOption()
      }
    }

    // Test membership before the lookup as well as the shuffle. An optional
    // lookup can duplicate a fact row or add null dimension values, but the
    // preserved fact key is unchanged even for rows without a match.
    def pruneBeforeLookup(
        probe: LogicalPlan,
        target: LogicalPlan,
        keys: Seq[(Attribute, Attribute)]): Option[LogicalPlan] = target match {
      case p @ Project(cols, join @ Join(l, r, kind @ (Inner | LeftOuter | RightOuter),
          Some(EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE))
          if cols.forall(_.isInstanceOf[Attribute]) && join.duplicateResolved =>
        val factOnLeft = kind == LeftOuter ||
          (kind == Inner && r.stats.sizeInBytes <= broadcastLimit)
        val (fact, dim) = if (factOnLeft) (l, r) else (r, l)
        if (dim.stats.sizeInBytes <= broadcastLimit && fact.stats.sizeInBytes > broadcastLimit &&
            (keys.size == 1 || probe.stats.sizeInBytes > broadcastLimit)) {
          // Any equality in a composite key can rule out a match. Skip keys
          // supplied by the dimension or already constrained by a lookup, so
          // a second pass cannot feed a semi join back into its own source.
          val factKeys = keys.filter { case (a, b) =>
            val key = if (probe.outputSet.contains(a)) b else a
            fact.outputSet.contains(key) && lookup(p, key).isEmpty
          }
          // Walk a chain of lookups only while the same fact key survives
          // every projection. Require a reusable broadcast even if a composite
          // key still has multiple candidates at the scan.
          val pruned = fact match {
            case Project(_, _: Join) if factKeys.nonEmpty =>
              pruneBeforeLookup(probe, fact, factKeys)
            case _ if factKeys.nonEmpty && largeInput(fact, reuseOnly = true) =>
              prune(probe, fact, factKeys, requireReuse = true)
            case _ => None
          }
          pruned.map { next =>
            p.copy(child = if (factOnLeft) join.copy(left = next) else join.copy(right = next))
          }
        } else {
          None
        }
      case _ => prune(probe, target, keys, requireReuse = keys.size == 1)
    }

    // A later lookup restricts both inputs of an inner join on the same key.
    // For outer, semi and anti joins it must constrain the preserved side.
    // Keep every possible match for a surviving key, including for anti joins.
    def pruneJoin(
        join: Join,
        dim: LogicalPlan,
        key: Attribute): Option[Join] = join match {
      case Join(left, right, kind @ (Inner | LeftOuter | RightOuter | LeftSemi | LeftAnti),
          Some(JoinKeys(pairs)), JoinHint.NONE)
          if join.duplicateResolved && ((kind != RightOuter && left.outputSet.contains(key)) ||
            ((kind == Inner || kind == RightOuter) && right.outputSet.contains(key))) &&
            left.outputSet.intersect(dim.outputSet).isEmpty &&
            right.outputSet.intersect(dim.outputSet).isEmpty =>
        val fromLeft = left.outputSet.contains(key)
        val (probe, target) = if (fromLeft) (left, right) else (right, left)
        // Either branch can itself contain joins. Follow a required equality
        // across this edge before descending into both subtrees. Even for
        // null-safe equality the final inner lookup rejects null keys.
        val targetKey = pairs.collectFirst {
          case (a, b) if a.semanticEquals(key) && target.outputSet.contains(b) => b
          case (a, b) if b.semanticEquals(key) && target.outputSet.contains(a) => a
        }
        targetKey match {
          case Some(other) if isIntegralOrDateType(key.dataType) &&
              (pairs.size == 1 || probe.stats.sizeInBytes > broadcastLimit) =>
            for {
              matches <- pruneChain(target, dim, other)
              reduced <- pruneChain(probe, dim, key)
            } yield {
              if (fromLeft) join.copy(left = reduced, right = matches)
              else join.copy(left = matches, right = reduced)
            }
          // An intervening join on a different key cannot introduce new
          // probe values. For outer, semi and anti joins the guard above
          // admits only the preserved side. Leave the other input
          // intact, including matches that exclude rows in an anti join.
          // For an outer shuffle we can also filter a large preserved
          // scan directly when the lookup key is independent of the join condition.
          case None if joinProbe(probe) || ((kind == LeftOuter || kind == RightOuter) &&
              !join.references.contains(key) &&
              target.stats.sizeInBytes > broadcastLimit && largeInput(probe, reuseOnly = true)) =>
            pruneChain(probe, dim, key).map { reduced =>
              if (fromLeft) join.copy(left = reduced) else join.copy(right = reduced)
            }
          case _ => None
        }
      case _ => None
    }

    object ProjectedJoin {
      def unapply(input: LogicalPlan): Option[(Join, Option[Filter])] = input match {
        case j @ Join(_, _, Inner | LeftSemi | LeftAnti | RightOuter, Some(_), JoinHint.NONE) =>
          Some((j, None))
        case _ => OuterInput.unapply(input)
      }
    }

    def pruneChain(
        input: LogicalPlan,
        dim: LogicalPlan,
        key: Attribute): Option[LogicalPlan] = input match {
      case j @ Join(_, _, Inner | LeftSemi | LeftAnti, _, _) =>
        pruneJoin(j, dim, key)
      case p @ Project(cols, ProjectedJoin(join, filter))
          if filter.forall(_.condition.deterministic) && p.outputSet.contains(key) &&
            cols.forall {
              case _: Attribute | Alias(_: Attribute, _) => true
              case _ => false
            } =>
        val source = renamedKey(cols, key).getOrElse(key)
        pruneJoin(join, dim, source).map { pruned =>
          p.copy(child = filter.map(_.copy(child = pruned)).getOrElse(pruned))
        }
      // A lookup on a preserved grouping key rejects whole groups. Test it
      // before the shuffle, keeping HAVING and every surviving group intact.
      case Grouped(a) if Grouped.prunable(a) =>
        Grouped.inputKey(a, key).flatMap(pruneChain(a.child, dim, _))
          .map(Grouped.rebuild(input, a, _))
      case _ if largeInput(input, reuseOnly = true) &&
          input.outputSet.intersect(dim.outputSet).isEmpty =>
        Some(Join(input, dim, LeftSemi, Some(EqualTo(key, dim.output.head)), JoinHint.NONE))
      // UNION ALL preserves every branch's multiplicity. Resolve the lookup
      // key by position before following each branch's own joins and aliases.
      // Keep the original union if any branch cannot safely use the broadcast.
      case u: Union if !u.byName && u.children.size > 1 &&
          u.outputSet.size == u.output.size && u.outputSet.contains(key) =>
        val index = u.output.indexWhere(_.semanticEquals(key))
        val branches = u.children.map { child =>
          pruneChain(child, dim, child.output(index))
        }
        Option.when(branches.forall(_.isDefined))(u.copy(children = branches.flatten))
      case _ => None
    }

    // Enter through joins or summaries of joins, leaving standalone aggregates alone.
    def joinProbe(input: LogicalPlan): Boolean = input match {
      case u: Union if !u.byName && u.children.size > 1 => u.children.forall(joinProbe)
      case Project(_, ProjectedJoin(_, _)) | Join(_, _, Inner | LeftSemi | LeftAnti, _, _) => true
      case Grouped(a) => joinProbe(a.child)
      case _ => false
    }

    // An inner lookup can appear on either side. Only rewrite its probe
    // subtree so the final join retains its output order and multiplicity.
    def lateLookup(probe: LogicalPlan, dim: LogicalPlan, eq: EqualTo): Boolean =
      !hintedOnly && joinProbe(probe) && eq.references.intersect(dim.outputSet).size == 1 &&
        dim.stats.sizeInBytes <= broadcastLimit && selectiveLookup(dim)

    def pruneWithLookup(
        probe: LogicalPlan,
        dim: LogicalPlan,
        a: Attribute,
        b: Attribute): Option[LogicalPlan] = {
      val (key, buildKey) = if (dim.outputSet.contains(a)) (b, a) else (a, b)
      // Share only the keys when the lookup also supplies payload columns.
      val members = dim match {
        case Project(cols, filtered: Filter) if cols.size > 1 =>
          Project(Seq(buildKey), filtered)
        case _ => dim
      }
      if (reusable(members)) pruneChain(probe, members, key) else None
    }

    val rewrite: PartialFunction[LogicalPlan, LogicalPlan] = {
      // Spark can move the lookup below the fact join late in optimization.
      // Broadcasting a wide lookup after it has consumed another broadcast
      // serializes both builds ahead of the fact scan. Keep the first broadcast
      // but let the large probe shuffle concurrently with the lookup instead.
      case join @ Join(left, build @ Project(cols, Join(
          wide @ Project(fields, Filter(checks, scan: LogicalRelation)),
          dim @ Project(Seq(_), Filter(_, _: LogicalRelation)), Inner,
          Some(key @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)), Inner,
          Some(pair @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)
          if hintedOnly && join.conf.adaptiveExecutionEnabled &&
            cols.forall(_.isInstanceOf[Attribute]) &&
            cols.exists(_.dataType.isInstanceOf[StringType]) &&
            fields.forall(_.isInstanceOf[Attribute]) && parquet(scan) &&
            eligibleFilter(checks, allowRange = false) &&
            pair.references.intersect(wide.outputSet).size == 1 &&
            pair.references.intersect(left.outputSet).size == 1 &&
            key.references.intersect(wide.outputSet).size == 1 &&
            key.references.intersect(dim.outputSet).size == 1 &&
            largeInput(left, reuseOnly = false) && selectiveLookup(dim) &&
            dim.stats.sizeInBytes <= broadcastLimit && wide.stats.sizeInBytes > broadcastLimit &&
            build.stats.sizeInBytes > dim.stats.sizeInBytes &&
            build.deterministic =>
        import org.apache.spark.sql.catalyst.plans.logical.NO_BROADCAST_HASH
        val partitioned = HintInfo(strategy = Some(NO_BROADCAST_HASH))
        join.copy(hint = JoinHint(None, Some(partitioned)))

      // A late membership test can arrive above a composite inner join.
      // Duplicates do not affect a semi join. Broadcast the projected keys
      // directly when they fit, avoiding a DISTINCT shuffle and its AQE stage.
      case join @ Join(p @ Project(cols, facts @ Join(left, right, Inner,
          Some(JoinKeys(pairs)), JoinHint.NONE)),
          Aggregate(Seq(group: Attribute), Seq(out: Attribute),
            keys @ Project(Seq(key: Attribute), _: Filter), _),
          LeftSemi, Some(EqualTo(a: Attribute, b: Attribute)), JoinHint.NONE)
          if pairs.size > 1 && join.duplicateResolved && cols.forall(_.isInstanceOf[Attribute]) &&
            group.semanticEquals(key) && out.semanticEquals(key) && reusable(keys) &&
            selectiveLookup(keys) && keys.stats.sizeInBytes <= broadcastLimit &&
            largeInput(left, reuseOnly = true) && largeInput(right, reuseOnly = true) &&
            ((key.semanticEquals(a) && p.outputSet.contains(b)) ||
              (key.semanticEquals(b) && p.outputSet.contains(a))) =>
        val probe = if (key.semanticEquals(a)) b else a
        pruneJoin(facts, keys, probe).map(next => p.copy(child = next)).getOrElse(join)
      case join @ Join(p, dim, Inner,
          Some(JoinKeys.LookupKey(eq @ EqualTo(a: Attribute, b: Attribute))), JoinHint.NONE)
          if lateLookup(p, dim, eq) && join.duplicateResolved =>
        pruneWithLookup(p, dim, a, b).map(next => join.copy(left = next)).getOrElse(join)
      case join @ Join(dim, p, Inner,
          Some(JoinKeys.LookupKey(eq @ EqualTo(a: Attribute, b: Attribute))), JoinHint.NONE)
          if lateLookup(p, dim, eq) && join.duplicateResolved =>
        pruneWithLookup(p, dim, a, b).map(next => join.copy(right = next)).getOrElse(join)
      // A shared key can restrict whole groups on the other side. For outer
      // joins only the non-preserved side can lose groups.
      case j @ Join(l @ Grouped(left), r @ Grouped(right), Inner | LeftOuter | RightOuter,
          Some(cond @ JoinKeys(Seq(eq))), JoinHint.NONE) if j.duplicateResolved =>
        (left.groupingExpressions.size, right.groupingExpressions.size) match {
          // A residual comparison may reject some pairs within a key. Keep it
          // on the join and require broadcast reuse even for a summary lookup.
          case (m, n) if m > 0 && n > 0 &&
              (cond.isInstanceOf[And] || (m == 1) == (n == 1)) =>
            // Either side may have finer groups than the join key. Reuse a
            // key-only broadcast before grouping, leaving the original join
            // to produce every matching pair of detail groups.
            def pruneRight = prune(l, r, Seq(eq), requireReuse = true)
              .map(next => j.copy(right = next))
            def pruneLeft = prune(r, l, Seq(eq), requireReuse = true)
              .map(next => j.copy(left = next))
            j.joinType match {
              case LeftOuter => pruneRight.getOrElse(j)
              case RightOuter => pruneLeft.getOrElse(j)
              case _ => pruneRight.orElse(pruneLeft).getOrElse(j)
            }
          case (1, n) if n > 1 && j.joinType != RightOuter =>
            prune(l, r, Seq(eq)).map(p => j.copy(right = p)).getOrElse(j)
          case (n, 1) if n > 1 && j.joinType != LeftOuter =>
            prune(r, l, Seq(eq)).map(p => j.copy(left = p)).getOrElse(j)
          case _ => j
        }
      case j @ Join(l, r, Inner | LeftOuter | RightOuter | LeftSemi | LeftAnti,
          Some(JoinKeys(keys)), JoinHint.NONE) if j.duplicateResolved &&
            (keys.size > 1 || !hintedOnly || (l.stats.sizeInBytes > broadcastLimit &&
              r.stats.sizeInBytes > broadcastLimit)) =>
        // Reuse a key-only broadcast for a single automatic key. Without an
        // aggregation shuffle to prune, skip joins that can broadcast either
        // legal build side. Only inner joins can build on the probe here.
        def restrict(probe: LogicalPlan, target: LogicalPlan): Option[LogicalPlan] = {
          if (hintedOnly) {
            prune(probe, target, keys)
          } else if (keys.size > 1) {
            pruneBeforeLookup(probe, target, keys)
          } else {
            target match {
              case Grouped(_) => prune(probe, target, keys, requireReuse = true)
              // A range comparison can reject equal-key pairs, but cannot
              // match a missing key. Keep all comparisons on the original join.
              case _ if target.stats.sizeInBytes > broadcastLimit &&
                  (j.joinType != Inner || probe.stats.sizeInBytes > broadcastLimit) =>
                pruneBeforeLookup(probe, target, keys)
              case _ => None
            }
          }
        }
        // For semi and anti joins only the existence of a match matters. Removing
        // impossible matches on the right preserves that test even for null left keys.
        def pruneRight = restrict(l, r).map(next => j.copy(right = next))
        def pruneLeft = restrict(r, l).map(next => j.copy(left = next))
        j.joinType match {
          case LeftOuter | LeftSemi | LeftAnti => pruneRight.getOrElse(j)
          case RightOuter => pruneLeft.getOrElse(j)
          case _ => pruneRight.orElse(pruneLeft).getOrElse(j)
        }
    }
    // At physical planning time Spark visits each join individually. Only reconsider
    // the root, and only reuse a broadcast of the exact same projection.
    if (hintedOnly) rewrite.applyOrElse(plan, identity[LogicalPlan]) else plan.transformUp(rewrite)
  }

  private def constrainFactPairs(plan: LogicalPlan): LogicalPlan = {
    lazy val enabled = {
      val conf = new RapidsConf(SQLConf.get)
      SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
        PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf)
    }
    def simple(e: Expression): Boolean = e match {
      case And(l, r) => simple(l) && simple(r)
      case IsNotNull(_: Attribute) | EqualTo(_: Attribute, _: Literal) => true
      case _ => false
    }
    // The filtered lookup is read twice. Do not clone a sample, limit, or
    // arbitrary computation whose second evaluation might omit matching keys.
    def smallLookup(p: LogicalPlan, filtered: Boolean): Boolean = p match {
      case Project(cols, Filter(cond, scan: LogicalRelation)) if simple(cond) &&
          cols.forall(_.isInstanceOf[Attribute]) &&
          (!filtered || cond.exists(_.isInstanceOf[EqualTo])) &&
          p.stats.sizeInBytes <= SQLConf.get.autoBroadcastJoinThreshold =>
        scan.relation match {
          case fs: HadoopFsRelation => fs.fileFormat.isInstanceOf[ParquetFileFormat]
          case _ => false
        }
      case _ => false
    }
    // The extra equality can skip evaluation of the original residual predicate.
    def safePair(e: Expression): Boolean = e match {
      case And(l, r) => safePair(l) && safePair(r)
      case _: EqualTo | _: LessThan | _: GreaterThan => e.children.forall {
        case _: Attribute => true
        case c: Cast => c.child.isInstanceOf[Attribute] && c.child.dataType == IntegerType &&
          c.dataType == LongType
        case _ => false
      }
      case _ => false
    }

    plan.transformUp {
      case outer @ Project(cols, Join(input, dim, Inner,
          Some(And(first: EqualTo, second: EqualTo)), JoinHint.NONE))
          if cols.forall(_.isInstanceOf[Attribute]) && outer.references.subsetOf(input.outputSet) &&
            enabled && smallLookup(dim, filtered = false) && outer.deterministic =>
        val pairs = Seq(first, second).flatMap {
          case EqualTo(a: Attribute, b: Attribute) if input.outputSet.contains(a) &&
              dim.outputSet.contains(b) => Some((a, b))
          case EqualTo(a: Attribute, b: Attribute) if input.outputSet.contains(b) &&
              dim.outputSet.contains(a) => Some((b, a))
          case _ => None
        }
        val keys = AttributeSet(pairs.map(_._1))
        def push(node: LogicalPlan): Option[LogicalPlan] = node match {
          case p @ Project(attrs, child) if attrs.forall(_.isInstanceOf[Attribute]) =>
            push(child).map(next => p.copy(child = next))
          case j @ Join(left, _, Inner, Some(EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)
              if keys.subsetOf(left.outputSet) =>
            push(left).map(next => j.copy(left = next))
          case lookup @ Join(Project(attrs, facts @ Join(left, right, Inner, Some(pair),
              JoinHint.NONE)), domain, Inner, Some(eq @ EqualTo(_: Attribute, _: Attribute)),
              JoinHint.NONE) if attrs.forall(_.isInstanceOf[Attribute]) &&
              eq.references.intersect(left.outputSet).size == 1 &&
              eq.references.intersect(domain.outputSet).size == 1 &&
              // The projection can hide a colliding ID on either fact. Both
              // outputs are visible when the lookup moves below that projection.
              facts.outputSet.intersect(domain.outputSet).isEmpty &&
              domain.outputSet.intersect(dim.outputSet).isEmpty &&
              facts.outputSet.intersect(dim.outputSet).isEmpty &&
              safePair(pair) && pair.exists(_.isInstanceOf[EqualTo]) &&
              smallLookup(domain, filtered = true) =>
            for {
              (lk, shared) <- pairs.find(p => domain.outputSet.contains(p._1))
              (rk, local) <- pairs.find(p => right.outputSet.contains(p._1))
            } yield {
              val same = EqualTo(lk, shared)
              // Prune impossible keys without multiplying by domain duplicates.
              // Both original lookups remain inner to preserve multiplicities.
              val eligible = Join(dim, domain, LeftSemi, Some(same), JoinHint.NONE)
              val mapped = Join(right, eligible, Inner, Some(EqualTo(rk, local)), JoinHint.NONE)
              val joined = facts.copy(left = lookup.copy(left = left),
                right = Project(right.output :+ shared, mapped), condition = Some(And(pair, same)))
              Project(lookup.output, joined)
            }
          case _ => None
        }
        if (keys.size == 2) {
          push(input).map(next => outer.copy(child = next)).getOrElse(outer)
        } else {
          outer
        }
    }
  }

  // A rollup repeats each input row once per grouping set. Compute an invariant
  // decimal measure before expansion, leaving the aggregate and its precision intact.
  private[sql] def projectRollupMeasure(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Coalesce, Multiply}
    import org.apache.spark.sql.catalyst.plans.logical.Expand
    import org.apache.spark.sql.types.DecimalType

    lazy val enabled = {
      val conf = new RapidsConf(SQLConf.get)
      SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
        PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf)
    }

    // Only move exact products. A narrowing cast or an overflowing product
    // could otherwise change which exception an ANSI query reports first.
    def decimal(e: Expression): Boolean = e match {
      case a: Attribute => a.dataType.isInstanceOf[DecimalType]
      case c: Cast if c.child.isInstanceOf[Attribute] =>
        (c.child.dataType == LongType || c.child.dataType == IntegerType) &&
          c.dataType == DecimalType(20, 0)
      case _ => false
    }

    def product(e: Expression): Boolean = e match {
      case m: Multiply if decimal(m.left) && decimal(m.right) =>
        val left = m.left.dataType.asInstanceOf[DecimalType]
        val right = m.right.dataType.asInstanceOf[DecimalType]
        left.precision + right.precision + 1 <= DecimalType.MAX_PRECISION
      case Coalesce(Seq(m: Multiply, _: Literal)) => product(m)
      case _ => false
    }

    // An unobserved grouping mask only distinguishes grouping sets. Preserve
    // its equality classes, including repeated masks, with a narrower key.
    def compactKey(agg: Aggregate, expand: Expand): Aggregate = {
      val keys = agg.groupingExpressions
      val index = expand.output.indexWhere(a => keys.lastOption.exists(_.semanticEquals(a)))
      if (index < 0 || expand.output(index).dataType != LongType ||
          expand.projections.size > Byte.MaxValue + 1 ||
          keys.init.exists(_.references.contains(expand.output(index))) ||
          agg.aggregateExpressions.exists(_.references.contains(expand.output(index)))) {
        agg.copy(child = expand)
      } else {
        val masks = expand.projections.map(_(index))
        if (!masks.forall {
            case Literal(_: Long, LongType) => true
            case _ => false
          }) {
          agg.copy(child = expand)
        } else {
          val codes = masks.distinct.zipWithIndex.toMap
          val key = AttributeReference("_set_ordinal", ByteType, nullable = false)()
          val projections = expand.projections.map { row =>
            row.updated(index, Literal(codes(row(index)).toByte))
          }
          agg.copy(groupingExpressions = keys.init :+ key, child = expand.copy(
            projections = projections, output = expand.output.updated(index, key)))
        }
      }
    }

    plan.transformUp {
      case agg: Aggregate if agg.child.isInstanceOf[Expand] && enabled =>
        val expand = agg.child.asInstanceOf[Expand]
        val invariant = AttributeSet(expand.output.zipWithIndex.collect {
          case (a, i) if expand.projections.forall(_(i) == a) => a
        })
        agg.aggregateExpressions.flatMap(_.collect { case a: AggregateExpression => a }) match {
          case Seq(a) if a.filter.isEmpty && !a.isDistinct &&
              a.aggregateFunction.isInstanceOf[Sum] && expand.projections.size >= 4 &&
              expand.outputSet.size == expand.output.size &&
              product(a.aggregateFunction.children.head) && a.references.subsetOf(invariant) =>
            val sum = a.aggregateFunction.asInstanceOf[Sum]
            val measure = Alias(sum.child, "_rollup_measure")()
            val attr = measure.toAttribute
            val input = Project(expand.child.output :+ measure, expand.child)
            val next = expand.copy(projections = expand.projections.map(_ :+ attr),
              output = expand.output :+ attr, child = input)
            compactKey(agg, next).transformExpressionsUp {
              case e: AggregateExpression if e == a =>
                e.copy(aggregateFunction = sum.copy(child = attr))
            }
          case _ => agg
        }
    }
  }

  // MergeSubplans can replace several global aggregates with fields of one scalar
  // subquery. Each projection still produces exactly one row even for a null scalar.
  // Carry the original aliases into one projection to avoid broadcasting each field set.
  private[sql] def collapseScalarProducts(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{GetStructField, NamedExpression,
      ScalarSubquery}
    import org.apache.spark.sql.catalyst.plans.Cross
    import org.apache.spark.sql.catalyst.plans.logical.OneRowRelation

    def scalarField(expr: NamedExpression): Boolean = expr match {
      case Alias(GetStructField(s: ScalarSubquery, _, _), _) =>
        !s.isCorrelated && s.deterministic
      case _ => false
    }

    plan.transformUp {
      case j @ Join(Project(left, one: OneRowRelation), Project(right, _: OneRowRelation),
          Inner | Cross, None, JoinHint.NONE)
          if j.resolved && !j.isStreaming && left.nonEmpty && right.nonEmpty &&
            left.forall(scalarField) && right.forall(scalarField) =>
        Project(left ++ right, one)
    }
  }

  // Merge a pair of grouped sums over the same fact scan, each restricted
  // by a different small set of keys, before adding semi-join broadcast hints.
  private def combineMembershipSums(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{BitwiseAnd, EvalMode, If}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Complete
    import org.apache.spark.sql.types.DecimalType

    lazy val enabled = {
      val conf = new RapidsConf(SQLConf.get)
      SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
        PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf)
    }
    def scan(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scan(child)
      case Filter(cond, child) if cond.deterministic && !SubqueryExpression.hasSubquery(cond) =>
        scan(child)
      case r: LogicalRelation => r.relation match {
        case fs: HadoopFsRelation => fs.fileFormat.isInstanceOf[ParquetFileFormat]
        case _ => false
      }
      case _ => false
    }

    case class Branch(fact: LogicalPlan, keys: LogicalPlan, probe: Attribute, group: Attribute,
        key: Alias, total: Alias, sum: Sum)

    def branch(a: Aggregate): Option[Branch] = a.child match {
      case Project(cols, Join(fact, keys, LeftSemi, Some(EqualTo(probe: Attribute,
          build: Attribute)), JoinHint.NONE)) if cols.forall(_.isInstanceOf[Attribute]) &&
            fact.outputSet.contains(probe) && keys.output.size == 1 &&
            keys.outputSet.contains(build) &&
            probe.dataType == LongType && scan(fact) && scan(keys) =>
        a.aggregateExpressions match {
          case Seq(k @ Alias(g: Attribute, _), t @ Alias(AggregateExpression(
              s: Sum, Complete, false, None, _), _)) if a.groupingExpressions.size == 1 &&
                a.groupingExpressions.head.semanticEquals(g) &&
                g.dataType == LongType && s.child.dataType.isInstanceOf[DecimalType] &&
                s.evalContext.evalMode == EvalMode.LEGACY && s.child.deterministic &&
                !SubqueryExpression.hasSubquery(s.child) =>
            Some(Branch(fact, keys, probe, g, k, t, s))
          case _ => None
        }
      case _ => None
    }

    // HAVING is optional on either side. Keep each predicate above the combined
    // aggregate so a present group with a null total still participates in the join.
    object Summary {
      def unapply(p: LogicalPlan): Option[(Aggregate, Option[Expression])] = p match {
        case a: Aggregate => Some((a, None))
        case Filter(pred, a: Aggregate) if pred.deterministic &&
            !SubqueryExpression.hasSubquery(pred) => Some((a, Some(pred)))
        case _ => None
      }
    }

    def merge(l: Branch, r: Branch, predicates: Seq[Expression]): LogicalPlan = {
      // A lookup key may occur repeatedly or in both sets. One mask per key
      // preserves the two independent semi joins without multiplying fact rows.
      def tagged(keys: LogicalPlan, bit: Int): LogicalPlan =
        Project(keys.output :+ Alias(Literal(bit), "_set_bit")(), keys)
      val union = Union(Seq(tagged(l.keys, 1), tagged(r.keys, 2)))
      val id = union.output.head
      val mask = Alias(BitOrAgg(union.output.last).toAggregateExpression(), "_set_mask")()
      val lookup = Aggregate(Seq(id), Seq(id, mask), union)
      val input = Join(l.fact, lookup, Inner, Some(EqualTo(l.probe, id)), JoinHint.NONE)
      def total(b: Branch, bit: Int): Expression = {
        val member = EqualTo(BitwiseAnd(mask.toAttribute, Literal(bit)), Literal(bit))
        val value = l.sum.child
        val term = If(member, value, Literal.create(null, value.dataType))
        // Inlined CTEs can share an aggregate result ID across separate plans.
        // Each conditional sum needs its own slot in the combined aggregate.
        b.sum.copy(child = term).toAggregateExpression()
      }
      // A null sum does not prove absence. Only the union of the matched
      // membership bits determines whether the original inner join had a row.
      val seen = Alias(BitOrAgg(mask.toAttribute).toAggregateExpression(), "_seen_sets")()
      def replace(a: Alias, child: Expression): Alias =
        Alias(child, a.name)(a.exprId, a.qualifier, Some(a.metadata))
      val sums = Aggregate(Seq(l.group), Seq(l.key, replace(l.total, total(l, 1)),
        replace(r.key, l.group), replace(r.total, total(r, 2)), seen), input)
      val keep = And(EqualTo(seen.toAttribute, Literal(3)), IsNotNull(l.key.toAttribute))
      val filtered = predicates.foldLeft(Filter(keep, sums))((child, pred) => Filter(pred, child))
      Project(sums.output.dropRight(1), filtered)
    }

    def pair(a: Aggregate, b: Aggregate, predicates: Seq[Expression])(
        connected: (Attribute, Attribute) => Boolean): Option[LogicalPlan] = {
      for {
        l <- branch(a)
        r <- branch(b)
        if connected(l.key.toAttribute, r.key.toAttribute)
        if l.fact.sameResult(r.fact) && l.fact.output.size == r.fact.output.size
        if l.fact.outputSet.size == l.fact.output.size &&
          r.fact.outputSet.size == r.fact.output.size
        mapping = r.fact.output.zip(l.fact.output).map { case (x, y) => x.exprId -> y }.toMap
        if mapping.get(r.group.exprId).exists(_.semanticEquals(l.group)) &&
          mapping.get(r.probe.exprId).exists(_.semanticEquals(l.probe))
        if r.sum.transformUp { case x: Attribute => mapping(x.exprId) }.semanticEquals(l.sum)
        size = l.keys.stats.sizeInBytes + r.keys.stats.sizeInBytes
        if size <= plan.conf.autoBroadcastJoinThreshold
      } yield merge(l, r, predicates)
    }

    // In (base JOIN a ON x = a.key) JOIN b ON x = b.key the two group keys
    // must be equal and non-null. Merge only the summaries, retaining all
    // duplicates from base and any additional predicates on the second join.
    def conjuncts(e: Expression): Seq[Expression] = e match {
      case And(l, r) => conjuncts(l) ++ conjuncts(r)
      case _ => Seq(e)
    }

    def connects(cond: Expression, x: Attribute, key: Attribute): Boolean = cond match {
      case eq @ EqualTo(_: Attribute, _: Attribute) => eq.references == AttributeSet(Seq(x, key))
      case _ => false
    }

    // Fusion makes the two group keys equal and non-null. Keep all other
    // join conditions above the combined totals, including null-aware comparisons.
    def applyResidual(input: LogicalPlan, terms: Seq[Expression],
        x: Attribute, key: Attribute): LogicalPlan = {
      val residual = terms.filterNot(connects(_, x, key))
      residual.reduceLeftOption(And).map(Filter(_, input)).getOrElse(input)
    }

    // A chain of shuffle hash joins can retain the first join's strategy
    // when both summaries request the same build strategy. The outer left
    // side (base joined with the first summary) disappears during fusion.
    def compatibleHints(inner: JoinHint, outer: JoinHint): Boolean = {
      import org.apache.spark.sql.catalyst.plans.logical.{HintInfo, SHUFFLE_HASH}
      val shuffle = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
      (inner == JoinHint.NONE && outer == JoinHint.NONE) ||
        (inner.rightHint == shuffle && outer.rightHint == shuffle &&
          (outer.leftHint.isEmpty || outer.leftHint == inner.leftHint) &&
          (inner.leftHint.isEmpty || inner.leftHint == shuffle))
    }

    def nested(input: LogicalPlan, b: Aggregate, rightPred: Option[Expression],
        cond: Expression, outerHint: JoinHint): Option[LogicalPlan] =
      input match {
        case left @ Join(base, Summary(a, leftPred), Inner,
            Some(eq @ EqualTo(_: Attribute, _: Attribute)), hint)
            if compatibleHints(hint, outerHint) && left.outputSet.intersect(b.outputSet).isEmpty =>
            eq.references.find(base.outputSet.contains).flatMap { x =>
              val terms = conjuncts(cond)
              val merged = pair(a, b, leftPred.toSeq ++ rightPred) { (l, r) =>
                connects(eq, x, l) && terms.exists(connects(_, x, r))
              }
              merged.map { sums =>
                val joined = left.copy(right = sums)
                // Both key aliases now name the same group. Keeping the
                // second equality would repartition on a duplicate key.
                applyResidual(joined, terms, x, b.output.head)
              }
            }
        case _ => None
      }

    plan.transformUp {
      case j @ Join(Summary(a, leftPred), Summary(b, rightPred), Inner,
          Some(cond), _) if enabled && !j.isStreaming && cond.deterministic &&
            !SubqueryExpression.hasSubquery(cond) =>
        val terms = conjuncts(cond)
        pair(a, b, leftPred.toSeq ++ rightPred) { (l, r) =>
          terms.exists(connects(_, l, r))
        }.map(applyResidual(_, terms, a.output.head, b.output.head)).getOrElse(j)
      case j @ Join(input, Summary(b, rightPred), Inner, Some(cond), hint)
          if enabled && !j.isStreaming && cond.deterministic &&
            !SubqueryExpression.hasSubquery(cond) =>
        input match {
          // Column pruning often drops the first summary's join key. Restore
          // the original output order after evaluating all join predicates.
          case Project(cols, left: Join) if cols.forall(_.isInstanceOf[Attribute]) =>
            nested(left, b, rightPred, cond, hint).map(Project(j.output, _)).getOrElse(j)
          case _ => nested(input, b, rightPred, cond, hint).getOrElse(j)
        }
    }
  }

  // If the detail groups already pass a membership test, a summary joined on
  // that same key need only aggregate those groups. Keep the original test:
  // the new semi join prunes whole groups without multiplying duplicate keys.
  private[sql] def restrictGroupedSummary(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.PredicateHelper

    def groupedKey(agg: Aggregate, output: Attribute): Option[Attribute] =
      agg.aggregateExpressions.find(_.exprId == output.exprId).collect {
        case key: Attribute => key
        case Alias(key: Attribute, _) => key
      }.filter(key => agg.groupingExpressions.exists(_.semanticEquals(key)))

    def groups(p: LogicalPlan): Option[Aggregate] = p match {
      case a: Aggregate => Some(a)
      case Filter(_, a: Aggregate) => Some(a)
      case _ => None
    }

    object Keys extends PredicateHelper {
      def lookup(j: Join): Option[Attribute] = j.right match {
        case Project(Seq(key: Attribute), Filter(pred, relation: LogicalRelation))
            if relation.relation.isInstanceOf[HadoopFsRelation] &&
              relation.relation.asInstanceOf[HadoopFsRelation]
                .fileFormat.isInstanceOf[ParquetFileFormat] &&
              j.right.stats.sizeInBytes <= j.conf.autoBroadcastJoinThreshold =>
          val terms = splitConjunctivePredicates(pred)
          // Duplicating an arbitrary lookup (e.g. LIMIT) could pick different keys.
          val tests = terms.filterNot(_.isInstanceOf[IsNotNull])
          Option.when(tests.nonEmpty && tests.forall {
            case EqualTo(_: Attribute, _: Literal) => true
            case _ => false
          } && j.right.deterministic && j.right.subqueriesAll.isEmpty)(key)
        case _ => None
      }

      def restrict(j: Join, cond: Expression): Option[Join] = for {
        detail <- groups(j.left)
        summary <- groups(j.right)
        nested <- Some(summary.child).collect { case a: Aggregate => a }
        if nested.groupingExpressions.size > summary.groupingExpressions.size
        semi <- Some(detail.child).collect {
          case s @ Join(_, _, LeftSemi, Some(EqualTo(_: Attribute, _: Attribute)), _) => s
        }
        dimKey <- lookup(semi)
        eq <- splitConjunctivePredicates(cond).collectFirst {
          case e @ EqualTo(_: Attribute, _: Attribute) => e
        }
        l <- eq.references.find(detail.outputSet.contains)
        r <- eq.references.find(summary.outputSet.contains)
        if isIntegralOrDateType(l.dataType) && l.dataType == r.dataType
        probe <- groupedKey(detail, l)
        if semi.condition.exists(e => e.references.contains(probe) &&
          e.references.contains(dimKey))
        outer <- groupedKey(summary, r)
        key <- groupedKey(nested, outer)
        input = nested.child
        if input.isInstanceOf[Project] && input.outputSet.intersect(semi.right.outputSet).isEmpty
        if input.stats.sizeInBytes > j.conf.autoBroadcastJoinThreshold && j.right.deterministic
      } yield {
        val pruned = Join(input, semi.right, LeftSemi, Some(EqualTo(key, dimKey)), JoinHint.NONE)
        val updated = summary.copy(child = nested.copy(child = pruned))
        j.copy(right = j.right match {
          case f: Filter => f.copy(child = updated)
          case _ => updated
        })
      }
    }

    plan.transformUp {
      case j @ Join(_, _, Inner, Some(cond), JoinHint.NONE) if j.duplicateResolved =>
        Keys.restrict(j, cond).getOrElse(j)
    }
  }

  // A detail aggregate can reject whole groups that a summary of the same
  // input still needs. Share an existing wider partial aggregate or compute
  // just the union of the groups required by differently filtered branches.
  private[sql] def shareGroupedInputs(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{EvalMode, MakeDecimal, PredicateHelper, UnscaledValue}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Max, Min}
    import org.apache.spark.sql.catalyst.optimizer.DecimalAggregates
    import org.apache.spark.sql.catalyst.plans.logical.Expand
    import org.apache.spark.sql.types.{BooleanType, DecimalType}

    def measure(e: Expression): Boolean = e match {
      case MakeDecimal(child, _, _, true) => measure(child)
      case AggregateExpression(fn, Complete, false, None, _) => fn match {
        case Count(Seq(_: Attribute)) | Count(Seq(_: Literal)) => true
        case Min(a: Attribute) => isIntegralOrDateType(a.dataType)
        case Max(a: Attribute) => isIntegralOrDateType(a.dataType)
        case s: Sum if s.evalContext.evalMode == EvalMode.LEGACY =>
          s.child match {
            case UnscaledValue(_: Attribute) => true
            case a: Attribute =>
              isIntegralOrDateType(a.dataType) || a.dataType.isInstanceOf[DecimalType]
            case _ => false
          }
        case _ => false
      }
      case _ => false
    }

    // The final projections may expose different keys. Compare the grouping
    // order, measures and complete input by ordinal, including both sides of joins.
    def signature(a: Aggregate): Option[LogicalPlan] = {
      val measures = a.aggregateExpressions.filterNot {
        case _: Attribute | Alias(_: Attribute, _) => true
        case _ => false
      }
      Option.when(measures.nonEmpty && measures.forall {
        case Alias(e, _) => measure(e)
        case _ => false
      }) {
        // A decorrelated subquery may already have unscaled its decimal sums.
        // Normalize only the comparison plan using Spark's own precision rules.
        val partial = a.copy(aggregateExpressions = measures)
        val normalized = if (measures.exists(_.dataType.isInstanceOf[DecimalType])) {
          DecimalAggregates(partial)
        } else {
          partial
        }
        normalized.canonicalized
      }
    }

    object Lift extends PredicateHelper {
      def apply(
          p: LogicalPlan,
          keys: AttributeSet): Option[(LogicalPlan, Expression)] = p match {
        case pr @ Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
          apply(child, keys).map { case (base, test) => (pr.copy(child = base), test) }
        // Only lift a test on the fact side. An inner join may duplicate rows,
        // but every copy of a group has the same key and the join stays intact.
        case j @ Join(left, _, Inner | LeftSemi, Some(EqualTo(_: Attribute, _: Attribute)), _)
            if keys.intersect(left.outputSet).nonEmpty =>
          apply(left, keys).map { case (base, test) => (j.copy(left = base), test) }
        case Filter(cond, scan: LogicalRelation) if canFuseWithDomain(cond) &&
            scan.relation.isInstanceOf[HadoopFsRelation] &&
            scan.relation.asInstanceOf[HadoopFsRelation]
              .fileFormat.getClass == classOf[ParquetFileFormat] =>
          val (tests, others) = splitConjunctivePredicates(cond).partition { e =>
            e.references.subsetOf(keys)
          }
          tests.reduceLeftOption(And).map { test =>
            (others.reduceLeftOption(And).map(Filter(_, scan)).getOrElse(scan), test)
          }
        case _ => None
      }
    }

    // Avoid canonicalizing unrelated joins and nested aggregations.
    def scanInput(p: LogicalPlan): Boolean = p match {
      case Project(_, child) => scanInput(child)
      case Join(left, _, Inner | LeftSemi, _, _) => scanInput(left)
      case Filter(_, _: LogicalRelation) | _: LogicalRelation => true
      case _ => false
    }

    val groups = plan.collect {
      case a: Aggregate if a.groupingExpressions.nonEmpty && scanInput(a.child) &&
          a.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
          a.deterministic && a.subqueriesAll.isEmpty => a
    }.distinct
    if (groups.size < 2 || !SQLConf.get.exchangeReuseEnabled) {
      plan
    } else {
      val peers = groups.flatMap(signature).toSet
      def keysOf(a: Aggregate): Seq[Attribute] =
        a.groupingExpressions.collect { case k: Attribute => k }

      case class Candidate(
          original: Aggregate,
          wider: Aggregate,
          test: Expression,
          input: LogicalPlan) {
        def existing: Boolean = peers.contains(input)
        def restrict(condition: Expression): Candidate =
          copy(wider = wider.copy(child = Filter(condition, wider.child)))
      }

      // First prefer an existing shuffle. Try individual keys if a common
      // predicate on another key must stay below the aggregate.
      val candidates = groups.iterator.flatMap { a =>
        val keys = keysOf(a)
        def lift(selected: AttributeSet): Option[Candidate] =
          for {
            (base, test) <- Lift(a.child, selected)
            wider = a.copy(child = base)
            sig <- signature(wider)
          } yield Candidate(a, wider, test, sig)

        lift(AttributeSet(keys)).map { full =>
          if (keys.size == 1 || full.existing) {
            full
          } else {
            keys.iterator.flatMap(k => lift(AttributeSet(Seq(k))))
              .find(_.existing).getOrElse(full)
          }
        }
      }.toSeq

      // Each consumer carries a copy of the combined predicate until exchange
      // reuse. Bound the quadratic plan growth for large families of aggregates.
      val maxConsumers = 8
      val (existing, unmatched) = candidates.partition(_.existing)
      val combined = unmatched.groupBy(_.input).valuesIterator.flatMap {
        case branches if branches.size >= 2 && branches.size <= maxConsumers =>
          // Compare tests in one key space, then bind the same disjunction
          // back to each branch. Preserve plan order for stable expressions.
          def bind(e: Expression, from: Aggregate, to: Aggregate): Expression = {
            val mapping = org.apache.spark.sql.catalyst.expressions.AttributeMap(
              keysOf(from).zip(keysOf(to)))
            e.transform { case k: Attribute => mapping(k) }
          }
          val first = branches.head.original
          val tests = branches.map(c => bind(c.test, c.original, first))
            .distinctBy(_.canonicalized)
          if (tests.size == 1) {
            // Identical filters already allow exchange reuse.
            Nil
          } else {
            val any = tests.reduceLeft(org.apache.spark.sql.catalyst.expressions.Or.apply)
            branches.map(c => c.restrict(bind(any, first, c.original)))
          }
        case _ => Nil
      }
      val shared = (existing.iterator ++ combined).map(c => c.original -> c).toMap
      plan.transformUp {
        case a: Aggregate if shared.contains(a) =>
          val Candidate(_, wider, test, _) = shared(a)
          // A grouping column need not be visible in the result. Carry
          // missing keys only as far as the group test, preserving duplicate
          // result rows when distinct groups have identical visible values.
          val visible = wider.aggregateExpressions.map {
            case k: Attribute => Alias(k, k.name)()
            case expr => expr.newInstance()
          }
          val projected = visible.collect { case Alias(k: Attribute, _) => k }
          val hidden = (test.references -- AttributeSet(projected)).toSeq
          val outputs = visible ++ hidden.map(k => Alias(k, k.name)())
          val fresh = wider.copy(aggregateExpressions = outputs)
          val bindings = org.apache.spark.sql.catalyst.expressions.AttributeMap(
            outputs.collect { case alias @ Alias(k: Attribute, _) => k -> alias.toAttribute })
          val check = test.transform { case k: Attribute => bindings(k) }
          // Expand prevents PushDownPredicates from undoing the rewrite.
          val keep = AttributeReference("_keep_group", BooleanType)()
          val rows = Expand(Seq(fresh.output.take(visible.size) :+ check),
            a.output :+ keep, fresh)
          Project(a.output, Filter(keep, rows))
      }
    }
  }

  private[sql] def foldGroupedSelfJoinThresholds(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Ascending, CurrentRow, Descending,
      ExprId, KnownFloatingPointNormalized, MakeDecimal, NamedExpression,
      NullsLast, PredicateHelper, Rank, RowFrame, SpecifiedWindowFrame,
      UnboundedFollowing, UnboundedPreceding, UnscaledValue, WindowExpression,
      WindowSpecDefinition}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Average, Complete, Count, Max, Min}
    import org.apache.spark.sql.catalyst.optimizer.{DecimalAggregates, NormalizeNaNAndZero}
    import org.apache.spark.sql.catalyst.plans.logical.{Expand, RebalancePartitions,
      RepartitionByExpression, SubqueryAlias, Window, WindowGroupLimit}
    import org.apache.spark.sql.catalyst.trees.TreePattern.{AGGREGATE, PLAN_EXPRESSION}
    import org.apache.spark.sql.types.{DecimalType, DoubleType, FloatType}

    if (!plan.containsPattern(AGGREGATE)) {
      plan
    } else {
      val allowExactDoubleSum =
        SQLConf.get.getConfString("spark.cudf.sql.optimizer.integralAccumulation.enabled",
          "false").toBoolean && new RapidsConf(SQLConf.get).isFloatAggEnabled

      def pureDetExpr(e: Expression): Boolean =
        e.deterministic && !SubqueryExpression.hasSubquery(e)

      def exactGroupedMeasure(e: Expression, allowDouble: Boolean): Boolean = e match {
        case _: Attribute => true
        case Alias(ch, _) => exactGroupedMeasure(ch, allowDouble)
        case MakeDecimal(ch, _, _, true) => exactGroupedMeasure(ch, allowDouble)
        case AggregateExpression(fn, Complete, false, None, _) => fn match {
          case Count(_) => true
          case Min(_) | Max(_) => true
          case Average(ch, _) =>
            ch.dataType.isInstanceOf[IntegralType] || ch.dataType.isInstanceOf[DecimalType]
          case s: Sum =>
            s.child match {
              case UnscaledValue(_) => true
              case ch =>
                ch.dataType.isInstanceOf[IntegralType] ||
                  ch.dataType.isInstanceOf[DecimalType] ||
                  (allowDouble && ch.dataType == DoubleType)
            }
          case _ => false
        }
        case _ => false
      }

      def repeatableGroupedAgg(agg: Aggregate, allowDouble: Boolean): Boolean = {
        agg.groupingExpressions.nonEmpty &&
          agg.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
          agg.deterministic && !agg.containsPattern(PLAN_EXPRESSION) &&
          agg.aggregateExpressions.forall(exactGroupedMeasure(_, allowDouble)) &&
          !agg.child.exists {
            case r: LogicalRelation => !r.relation.isInstanceOf[HadoopFsRelation]
            case _: Project | _: Filter => false
            case Join(_, _, Inner | LeftSemi, _, _) => false
            case innerAgg: Aggregate =>
              !innerAgg.aggregateExpressions.forall(exactGroupedMeasure(_, allowDouble = false))
            case _ => true
          }
      }

      def unwrapLeftGrouped(
          p: LogicalPlan,
          allowDouble: Boolean): Option[(
            Aggregate,
            Map[ExprId, Expression],
            Seq[Expression],
            Seq[(LogicalPlan, Expression)])] =
        p match {
          case a: Aggregate if repeatableGroupedAgg(a, allowDouble) =>
            Some((a, a.output.map(x => x.exprId -> (x: Expression)).toMap, Nil, Nil))
          case rb: RebalancePartitions =>
            unwrapLeftGrouped(rb.child, allowDouble)
          case rpe: RepartitionByExpression if rpe.partitionExpressions.isEmpty =>
            unwrapLeftGrouped(rpe.child, allowDouble)
          case SubqueryAlias(_, ch) =>
            unwrapLeftGrouped(ch, allowDouble)
          case Join(ch, semiRight, LeftSemi, Some(sc), jh)
              if jh.leftHint.isEmpty && pureDetExpr(sc) &&
                 semiRight.deterministic && !semiRight.containsPattern(PLAN_EXPRESSION) =>
            unwrapLeftGrouped(ch, allowDouble).flatMap { case (a, m, preds, semis) =>
              val lRefs = sc.references -- semiRight.outputSet
              if (lRefs.nonEmpty && lRefs.forall(r => m.contains(r.exprId))) {
                val mappedSc = sc.transform {
                  case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                }
                Some((a, m, preds, semis :+ ((semiRight, mappedSc))))
              } else {
                None
              }
            }
          case Expand(Seq(row), expOut, ch)
              if row.length == expOut.length && row.nonEmpty && row.forall(pureDetExpr) =>
            unwrapLeftGrouped(ch, allowDouble).flatMap { case (a, m, preds, semis) =>
              if (row.forall(_.references.forall(r => m.contains(r.exprId)))) {
                val nextMap = expOut.zip(row).map { case (outAttr, rExpr) =>
                  outAttr.exprId -> rExpr.transform {
                    case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                  }
                }.toMap
                Some((a, nextMap, preds, semis))
              } else {
                None
              }
            }
          case Filter(fc, ch) if pureDetExpr(fc) =>
            unwrapLeftGrouped(ch, allowDouble).flatMap { case (a, m, preds, semis) =>
              if (fc.references.forall(r => m.contains(r.exprId))) {
                val mapped = fc.transform {
                  case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                }
                Some((a, m, preds :+ mapped, semis))
              } else {
                None
              }
            }
          case Project(cols, ch) if cols.forall(pureDetExpr) =>
            unwrapLeftGrouped(ch, allowDouble).flatMap { case (a, m, preds, semis) =>
              if (cols.forall(_.references.forall(r => m.contains(r.exprId)))) {
                val nextMap = cols.map { ne =>
                  val body = ne match {
                    case al: Alias => al.child
                    case other => other
                  }
                  ne.exprId -> body.transform {
                    case x: Attribute if m.contains(x.exprId) => m(x.exprId)
                  }
                }.toMap
                Some((a, nextMap, preds, semis))
              } else {
                None
              }
            }
          case _ => None
        }

      def isAttrOrColAlias(ne: Expression): Boolean = ne match {
        case _: Attribute | Alias(_: Attribute, _) => true
        case _ => false
      }

      def isKeyOutputExpr(ne: NamedExpression, groupSet: AttributeSet): Boolean = ne match {
        case a: Attribute => groupSet.contains(a)
        case Alias(a: Attribute, _) => groupSet.contains(a)
        case _ => false
      }

      def groupedMeasuresSignature(
          agg: Aggregate): Option[(LogicalPlan, Seq[Attribute], Seq[Attribute])] = {
        val groupKeys = agg.groupingExpressions.collect { case a: Attribute => a }
        if (groupKeys.length != agg.groupingExpressions.length) {
          None
        } else {
          val groupSet = AttributeSet(groupKeys)
          val measureExprs = agg.aggregateExpressions.filterNot(isKeyOutputExpr(_, groupSet))
          if (measureExprs.isEmpty) {
            None
          } else {
            val partial = agg.copy(aggregateExpressions = measureExprs)
            val norm = if (measureExprs.exists(_.dataType.isInstanceOf[DecimalType])) {
              DecimalAggregates(partial)
            } else {
              partial
            }
            Some((norm.canonicalized, groupKeys, measureExprs.map(_.toAttribute)))
          }
        }
      }

      def findOutputAttrForGroupKey(agg: Aggregate, gKey: Attribute): Option[Attribute] = {
        agg.aggregateExpressions.collectFirst {
          case a: Attribute if a.exprId == gKey.exprId => a
          case al @ Alias(a: Attribute, _) if a.exprId == gKey.exprId => al.toAttribute
        }
      }

      def unwrapPureProjectToAttr(
          p: LogicalPlan,
          allowDouble: Boolean): Option[(Aggregate, Map[ExprId, Attribute])] = p match {
        case a: Aggregate if repeatableGroupedAgg(a, allowDouble) =>
          Some((a, a.output.map(at => at.exprId -> at).toMap))
        case rb: RebalancePartitions =>
          unwrapPureProjectToAttr(rb.child, allowDouble)
        case rpe: RepartitionByExpression if rpe.partitionExpressions.isEmpty =>
          unwrapPureProjectToAttr(rpe.child, allowDouble)
        case SubqueryAlias(_, ch) =>
          unwrapPureProjectToAttr(ch, allowDouble)
        case Project(cols, ch) if cols.forall(isAttrOrColAlias) =>
          unwrapPureProjectToAttr(ch, allowDouble).flatMap { case (a, m) =>
            val pairs = cols.flatMap {
              case at: Attribute => m.get(at.exprId).map(at.exprId -> _)
              case al @ Alias(at: Attribute, _) => m.get(at.exprId).map(al.exprId -> _)
              case _ => None
            }
            if (pairs.length == cols.length) Some((a, pairs.toMap)) else None
          }
        case _ => None
      }

      def unwrapRightOuter(
          p: LogicalPlan): Option[(Aggregate, Map[ExprId, Attribute], Seq[Expression])] = p match {
        case a: Aggregate =>
          Some((a, a.output.map(x => x.exprId -> x).toMap, Nil))
        case rb: RebalancePartitions =>
          unwrapRightOuter(rb.child)
        case rpe: RepartitionByExpression if rpe.partitionExpressions.isEmpty =>
          unwrapRightOuter(rpe.child)
        case SubqueryAlias(_, ch) =>
          unwrapRightOuter(ch)
        case Filter(fc, ch) if pureDetExpr(fc) =>
          unwrapRightOuter(ch).flatMap { case (a, m, preds) =>
            if (fc.references.forall(r => m.contains(r.exprId))) {
              val mapped = fc.transform {
                case x: Attribute if m.contains(x.exprId) => m(x.exprId)
              }
              Some((a, m, preds :+ mapped))
            } else {
              None
            }
          }
        case Project(cols, ch) if cols.forall(isAttrOrColAlias) =>
          unwrapRightOuter(ch).flatMap { case (a, m, preds) =>
            val pairs = cols.flatMap {
              case at: Attribute => m.get(at.exprId).map(at.exprId -> _)
              case al @ Alias(at: Attribute, _) => m.get(at.exprId).map(al.exprId -> _)
              case _ => None
            }
            if (pairs.length == cols.length) Some((a, pairs.toMap, preds)) else None
          }
        case _ => None
      }

      def stripFloatNorm(e: Expression): Expression = e match {
        case KnownFloatingPointNormalized(ch) => stripFloatNorm(ch)
        case NormalizeNaNAndZero(ch) => stripFloatNorm(ch)
        case other => other
      }

      object Helper extends PredicateHelper {
        def split(e: Expression): Seq[Expression] = splitConjunctivePredicates(e)
      }

      def tryFoldPartitioned(j: Join, cond: Expression): Option[LogicalPlan] = {
        for {
          (leftAgg, lMap, lPostPreds, lSemis) <- unwrapLeftGrouped(j.left, allowDouble = false)
          (lSig, lGroupKeys, lMeasAttrs) <- groupedMeasuresSignature(leftAgg)
          (rSumAgg, rOutMap, rHavingPreds) <- unwrapRightOuter(j.right)
          if rSumAgg.groupingExpressions.length == 1 &&
             rSumAgg.groupingExpressions.head.isInstanceOf[Attribute] &&
             rSumAgg.aggregateExpressions.length == 2
          rPartKey = rSumAgg.groupingExpressions.head.asInstanceOf[Attribute]
          (rightAgg, rMidAttr) <- unwrapPureProjectToAttr(rSumAgg.child, allowDouble = false)
          (rSig, rGroupKeys, rMeasAttrs) <- groupedMeasuresSignature(rightAgg)
          if lGroupKeys.length == rGroupKeys.length &&
             lMeasAttrs.length == rMeasAttrs.length &&
             lSig == rSig
          rPartAggOut <- rMidAttr.get(rPartKey.exprId)
          partKeyIdx = rGroupKeys.indexWhere { gk =>
            findOutputAttrForGroupKey(rightAgg, gk).exists(_.exprId == rPartAggOut.exprId)
          }
          if partKeyIdx >= 0
          rawPartGroupKey = lGroupKeys(partKeyIdx)
          lPartKey <- findOutputAttrForGroupKey(leftAgg, rawPartGroupKey)
          if rawPartGroupKey.dataType.isInstanceOf[IntegralType] &&
             lSemis.forall { case (semiRight, sc) =>
               (sc.references -- semiRight.outputSet).subsetOf(AttributeSet(Seq(lPartKey)))
             } &&
             (lSemis.nonEmpty || leftAgg.child.exists {
               case Join(_, _, LeftSemi, Some(jc), _) =>
                 jc.references.exists(_.exprId == rawPartGroupKey.exprId)
               case _ => false
             })
          keyExprs = rSumAgg.aggregateExpressions.filter {
            case at: Attribute => at.exprId == rPartKey.exprId
            case Alias(at: Attribute, _) => at.exprId == rPartKey.exprId
            case _ => false
          }
          if keyExprs.length == 1
          rGroupOutAttr = keyExprs.head.toAttribute
          otherExprs = rSumAgg.aggregateExpressions.filterNot(_.exprId == rGroupOutAttr.exprId)
          if otherExprs.length == 1 && otherExprs.head.isInstanceOf[Alias]
          thrAlias = otherExprs.head.asInstanceOf[Alias]
          aggExprs = thrAlias.child.collect { case ae: AggregateExpression => ae }
          if aggExprs.length == 1
          targetAggExpr = aggExprs.head
          rMeasIn <- targetAggExpr match {
            case AggregateExpression(fn, Complete, false, None, _) => fn match {
              case Average(a: Attribute, _) => Some(a)
              case Sum(a: Attribute, _) => Some(a)
              case Min(a: Attribute) => Some(a)
              case Max(a: Attribute) => Some(a)
              case _ => None
            }
            case _ => None
          }
          rMeasAggOut <- rMidAttr.get(rMeasIn.exprId)
          measIdx = rMeasAttrs.indexWhere(_.exprId == rMeasAggOut.exprId)
          if measIdx >= 0
          lMeas = lMeasAttrs(measIdx)
          strippedThr = thrAlias.child.transformDown {
            case ae: AggregateExpression if ae eq targetAggExpr => Literal(0)
          }
          if pureDetExpr(strippedThr) &&
             strippedThr.references.subsetOf(AttributeSet(Seq(rPartKey)))
          conjuncts = Helper.split(cond)
          if conjuncts.forall(pureDetExpr)
          eqMatches = conjuncts.flatMap {
            case eq @ EqualTo(a: Attribute, b: Attribute) =>
              if (rOutMap.get(a.exprId).exists(_.exprId == rGroupOutAttr.exprId) &&
                  lMap.get(b.exprId).exists(_.semanticEquals(lPartKey))) {
                Some(eq)
              } else if (rOutMap.get(b.exprId).exists(_.exprId == rGroupOutAttr.exprId) &&
                  lMap.get(a.exprId).exists(_.semanticEquals(lPartKey))) {
                Some(eq)
              } else {
                None
              }
            case _ => None
          }
          if eqMatches.length == 1
          eqPred = eqMatches.head
          residuals = conjuncts.filterNot(_ eq eqPred)
          if residuals.nonEmpty
        } yield {
          val mappedAgg = targetAggExpr.transform {
            case a: Attribute if a.exprId == rMeasIn.exprId => lMeas
          }.asInstanceOf[AggregateExpression]
          val winInput = lSemis.foldLeft(leftAgg: LogicalPlan) {
            case (acc, (semiRight, sc)) =>
              Join(acc, semiRight, LeftSemi, Some(sc), JoinHint.NONE)
          }
          val frame = SpecifiedWindowFrame(RowFrame, UnboundedPreceding, UnboundedFollowing)
          val winSpec = WindowSpecDefinition(Seq(lPartKey), Nil, frame)
          val winAlias = Alias(WindowExpression(mappedAgg, winSpec), "_grouped_corr_win")()
          val winPlan = Window(Seq(winAlias), Seq(lPartKey), Nil, winInput)
          val mappedThrBody = thrAlias.child.transformDown {
            case ae: AggregateExpression if ae eq targetAggExpr => winAlias.toAttribute
            case a: Attribute if a.exprId == rPartKey.exprId => lPartKey
          }
          val thrOutAlias = Alias(mappedThrBody, thrAlias.name)(
            exprId = thrAlias.exprId,
            qualifier = thrAlias.qualifier,
            explicitMetadata = thrAlias.explicitMetadata)
          val withThr = Project(leftAgg.output :+ thrOutAlias, winPlan)
          val rSumBind: Map[ExprId, Expression] = Map(
            rGroupOutAttr.exprId -> lPartKey,
            thrAlias.exprId -> thrOutAlias.toAttribute)
          val fullBind: Map[ExprId, Expression] = lMap ++ rOutMap.map { case (outId, sumAttr) =>
            outId -> rSumBind(sumAttr.exprId)
          }
          val mappedHaving = rHavingPreds.map(_.transform {
            case a: Attribute if rSumBind.contains(a.exprId) => rSumBind(a.exprId)
          })
          val mappedResiduals = residuals.map(_.transform {
            case a: Attribute if fullBind.contains(a.exprId) => fullBind(a.exprId)
          })
          val allPreds =
            Seq(IsNotNull(lPartKey)) ++ lPostPreds ++ mappedHaving ++ mappedResiduals
          val filtered = Filter(allPreds.reduceLeft(And), withThr)
          val projCols: Seq[NamedExpression] = j.output.map { outAttr =>
            fullBind(outAttr.exprId) match {
              case same: Attribute if same.exprId == outAttr.exprId => same
              case expr =>
                Alias(expr, outAttr.name)(
                  exprId = outAttr.exprId,
                  qualifier = outAttr.qualifier,
                  explicitMetadata = Some(outAttr.metadata))
            }
          }
          Project(projCols, filtered)
        }
      }

      def tryFoldGlobalExtremum(j: Join, cond: Expression): Option[LogicalPlan] = {
        for {
          (leftAgg, lMap, lPostPreds, lSemis) <- unwrapLeftGrouped(j.left, allowExactDoubleSum)
          if lSemis.isEmpty
          (lSig, _, lMeasAttrs) <- groupedMeasuresSignature(leftAgg)
          (rExtAgg, rOutMap, rHavingPreds) <- unwrapRightOuter(j.right)
          if rExtAgg.groupingExpressions.isEmpty &&
             rExtAgg.aggregateExpressions.length == 1 &&
             rExtAgg.aggregateExpressions.head.isInstanceOf[Alias]
          extAlias = rExtAgg.aggregateExpressions.head.asInstanceOf[Alias]
          (isMax, rMeasIn) <- extAlias.child match {
            case AggregateExpression(Max(a: Attribute), Complete, false, None, _) =>
              Some((true, a))
            case AggregateExpression(Min(a: Attribute), Complete, false, None, _) =>
              Some((false, a))
            case _ => None
          }
          (rightAgg, rMidAttr) <- unwrapPureProjectToAttr(rExtAgg.child, allowExactDoubleSum)
          (rSig, _, rMeasAttrs) <- groupedMeasuresSignature(rightAgg)
          if lMeasAttrs.length == rMeasAttrs.length && lSig == rSig
          rMeasAggOut <- rMidAttr.get(rMeasIn.exprId)
          measIdx = rMeasAttrs.indexWhere(_.exprId == rMeasAggOut.exprId)
          if measIdx >= 0
          lMeas = lMeasAttrs(measIdx)
          conjuncts = Helper.split(cond)
          if conjuncts.length == 1
          _ <- conjuncts.head match {
            case EqualTo(lhs, rhs) =>
              (stripFloatNorm(lhs), stripFloatNorm(rhs)) match {
                case (a: Attribute, b: Attribute)
                    if (rOutMap.get(a.exprId).exists(_.exprId == extAlias.exprId) &&
                        lMap.get(b.exprId).exists(_.semanticEquals(lMeas))) ||
                       (rOutMap.get(b.exprId).exists(_.exprId == extAlias.exprId) &&
                        lMap.get(a.exprId).exists(_.semanticEquals(lMeas))) =>
                  Some(())
                case _ => None
              }
            case _ => None
          }
        } yield {
          val nonNullBase = Filter(IsNotNull(lMeas), leftAgg)
          val (sortInput, sortKeyAttr): (LogicalPlan, Attribute) = lMeas.dataType match {
            case FloatType | DoubleType =>
              val normAl = Alias(
                KnownFloatingPointNormalized(NormalizeNaNAndZero(lMeas)),
                "_norm_ext_key")()
              (Project(nonNullBase.output :+ normAl, nonNullBase), normAl.toAttribute)
            case _ =>
              (nonNullBase, lMeas)
          }
          val dir = if (isMax) Descending else Ascending
          val orderSpec = Seq(SortOrder(sortKeyAttr, dir, NullsLast, Nil))
          val rankFn = Rank(Seq(sortKeyAttr))
          val limited = WindowGroupLimit(Nil, orderSpec, rankFn, 1, sortInput)
          val rnkFrame = SpecifiedWindowFrame(RowFrame, UnboundedPreceding, CurrentRow)
          val rnkAlias = Alias(
            WindowExpression(rankFn, WindowSpecDefinition(Nil, orderSpec, rnkFrame)),
            "_global_ext_rnk")()
          val win = Window(Seq(rnkAlias), Nil, orderSpec, limited)
          val rExtBind: Map[ExprId, Expression] = Map(extAlias.exprId -> lMeas)
          val fullBind: Map[ExprId, Expression] = lMap ++ rOutMap.map { case (outId, sumAttr) =>
            outId -> rExtBind(sumAttr.exprId)
          }
          val mappedHaving = rHavingPreds.map(_.transform {
            case a: Attribute if rExtBind.contains(a.exprId) => rExtBind(a.exprId)
          })
          val postRankPreds =
            Seq(EqualTo(rnkAlias.toAttribute, Literal(1))) ++ lPostPreds ++ mappedHaving
          val filtered = Filter(postRankPreds.reduceLeft(And), win)
          val projCols: Seq[NamedExpression] = j.output.map { outAttr =>
            fullBind(outAttr.exprId) match {
              case same: Attribute if same.exprId == outAttr.exprId => same
              case expr =>
                Alias(expr, outAttr.name)(
                  exprId = outAttr.exprId,
                  qualifier = outAttr.qualifier,
                  explicitMetadata = Some(outAttr.metadata))
            }
          }
          Project(projCols, filtered)
        }
      }

      plan.transformUp {
        case j @ Join(_, _, Inner, Some(cond), jHint)
            if jHint.leftHint.isEmpty && j.duplicateResolved =>
          tryFoldPartitioned(j, cond)
            .orElse(tryFoldGlobalExtremum(j, cond))
            .getOrElse(j)
      }
    }
  }

  private[sql] def simplifyUnmatchedRows(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Add, BinaryArithmetic, BinaryComparison, BitwiseAnd, BitwiseOr, BitwiseXor, Coalesce, EqualNullSafe, EvalMode, If, In, InSet, IntegralDivide, IsNull, Multiply, Not, Or, Pmod, PredicateHelper, Remainder, Subtract}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Max, Min}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, LeftOuter, RightOuter}

    // With ordinary equality, a matched row cannot have a null build key.
    // We need just one witness per key. For example,
    // some build value exceeds the probe iff the maximum exceeds it. An
    // all-null group cannot match, and neither can its null extremum.
    object Lookup extends PredicateHelper {
      def apply(j: Join, cond: Expression, nullFilter: Option[Expression]): Option[Join] = {
        val left = j.left.outputSet
        val right = j.right.outputSet

        // These operators return null exactly when an operand is null. Only
        // legacy integer arithmetic wraps on overflow. ANSI can throw and TRY
        // can produce a null even when both operands are present.
        def wrapping(op: BinaryArithmetic): Boolean =
          (op.dataType == LongType || op.dataType == IntegerType) &&
            op.evalContext.evalMode == EvalMode.LEGACY

        def strictBinary(e: Expression): Boolean = e match {
          case _: BitwiseAnd | _: BitwiseOr | _: BitwiseXor => true
          case op: Add => wrapping(op)
          case op: Subtract => wrapping(op)
          case op: Multiply => wrapping(op)
          case _ => false
        }

        // Group by every build input of the key, including fallback columns.
        // Several groups can map to the same key since only existence matters.
        def supportedKey(
            e: Expression,
            side: AttributeSet,
            allowDefaults: Boolean = true): Boolean = e match {
          case a: Attribute => side.contains(a)
          case _: Literal => allowDefaults
          // Widening and legacy narrowing preserve nulls in both directions.
          // Keep the cast in the join since narrowing can map distinct keys
          // to the same value. ANSI narrowing can throw and TRY can add nulls.
          case c: Cast if c.child.dataType.isInstanceOf[IntegralType] &&
              c.dataType.isInstanceOf[IntegralType] &&
              (c.evalMode == EvalMode.LEGACY || Cast.canUpCast(c.child.dataType, c.dataType)) =>
            supportedKey(c.child, side, allowDefaults)
          case Coalesce(inputs) => inputs.forall(supportedKey(_, side, allowDefaults))
          // A null result identifies a specific null operand only when
          // the other operand is a non-null constant.
          case op if strictBinary(op) =>
            if (allowDefaults) {
              op.children.forall(supportedKey(_, side))
            } else {
              op.children match {
                case Seq(input, constant: Literal) if constant.value != null =>
                  supportedKey(input, side, allowDefaults = false)
                case Seq(constant: Literal, input) if constant.value != null =>
                  supportedKey(input, side, allowDefaults = false)
                case _ => false
              }
            }
          // Remainder and pmod differ on negative inputs. Preserve each original
          // expression, including when the two sides use different operators.
          case bucket @ (_: IntegralDivide | _: Remainder | _: Pmod) =>
            bucket.children match {
              case Seq(input, Literal(width: Long, LongType))
                  if input.dataType == LongType && width > 0 =>
                supportedKey(input, side, allowDefaults)
              case _ => false
            }
          case _ => false
        }

        def lookupKeys(l: Expression, r: Expression): Boolean =
          l.references.nonEmpty && r.references.nonEmpty &&
            ((supportedKey(l, left) && supportedKey(r, right)) ||
              (supportedKey(l, right) && supportedKey(r, left)))

        val (equalities, residual) = splitConjunctivePredicates(cond).partition {
          case EqualTo(l, r) => lookupKeys(l, r)
          case EqualNullSafe(l, r) => lookupKeys(l, r)
          case _ => false
        }
        val keys = j.right.output.filter(a => equalities.exists(_.references.contains(a)))
        val limit = j.conf.autoBroadcastJoinThreshold
        // A match requires both operands of ordinary equality to be non-null.
        // A bucket propagates nulls, but COALESCE can use any non-null alternative.
        // Only inspect expressions already validated by supportedKey.
        def forcedNull(e: Expression, knownNull: Expression => Boolean): Boolean =
          knownNull(e) || (e match {
            case Coalesce(inputs) => inputs.forall(forcedNull(_, knownNull))
            case op if strictBinary(op) => op.children.exists(forcedNull(_, knownNull))
            case op @ (_: Cast | _: IntegralDivide | _: Remainder | _: Pmod) =>
              forcedNull(op.children.head, knownNull)
            case _ => false
          })

        // A null-safe equality can only match a null build key if the probe
        // key can also be null. Keep the original comparison in the anti join.
        lazy val required = equalities.flatMap {
          case eq: EqualTo => eq.children
          case EqualNullSafe(l, r) =>
            val (probe, build) = if (l.references.subsetOf(left)) (l, r) else (r, l)
            Option.when(!probe.nullable || j.left.constraints.contains(IsNotNull(probe)))(build)
          case _ => None
        }

        // A null test can combine inputs from separate join keys. For example,
        // a + b cannot be null on a match if both a and b are required, even
        // though a null sum does not identify which operand was missing.
        def presentOnMatch(e: Expression): Boolean =
          required.exists(forcedNull(_, _.semanticEquals(e))) || (e match {
            case a: Attribute => j.right.constraints.contains(IsNotNull(a))
            case lit: Literal => lit.value != null
            case Coalesce(inputs) => inputs.exists(presentOnMatch)
            case op if strictBinary(op) => op.children.forall(presentOnMatch)
            case op @ (_: Cast | _: IntegralDivide | _: Remainder | _: Pmod) =>
              presentOnMatch(op.children.head)
            case _ => false
          })

        def impossible(missing: Seq[Expression]): Boolean = {
          // A null bucket with a positive divisor or a strict binary operation
          // with one non-null constant implies a null input. A null COALESCE
          // implies every alternative is null.
          val nulls = AttributeSet(missing.filter(supportedKey(_, right, allowDefaults = false))
            .flatMap(_.references))
          // A computed operand can be null without identifying which input
          // was null. Propagate this fact through enclosing keys as well.
          def knownNull(e: Expression): Boolean = e match {
            case a: Attribute => nulls.contains(a)
            case _ => missing.exists(_.semanticEquals(e))
          }
          required.exists(forcedNull(_, knownNull)) ||
            missing.exists(presentOnMatch)
        }

        // Every supported test must pass on a null-extended row. Track expressions
        // forced null together so separate conjuncts can rule out a fallback key.
        // For OR, each branch must reject matches independently.
        def rejectsMatches(test: Expression): Option[Boolean] = {
          val terms = splitConjunctivePredicates(test)
          val missing = terms.collect {
            case IsNull(e) if supportedKey(e, right) &&
                forcedNull(e, _.isInstanceOf[Attribute]) => e
          }
          val alternatives = terms.collect { case Or(l, r) =>
            rejectsMatches(l).flatMap(x => rejectsMatches(r).map(x && _))
          }
          Option.when(missing.size + alternatives.size == terms.size &&
              alternatives.forall(_.isDefined)) {
            alternatives.exists(_.contains(true)) || impossible(missing)
          }
        }

        // Grouping treats nulls as equal, just like <=>. Even when every key is
        // null-safe, a separate non-null build column can still witness a match.
        if (keys.isEmpty || !nullFilter.forall(test => rejectsMatches(test).contains(true))) {
          None
        } else if (j.right.stats.sizeInBytes <= limit) {
          Option.when(nullFilter.isDefined && residual.isEmpty)(j)
        } else if (limit > 0 && j.conf.cboEnabled && j.left.stats.sizeInBytes > limit) {
          def broadcast(summary: Aggregate, test: Expression): Option[Join] =
            Option.when(summary.stats.sizeInBytes <= limit) {
              j.copy(right = summary, condition = Some(test))
            }

          def range(test: Expression): Option[(Expression, Boolean)] = {
            // Evaluate the entire conditional per row before taking the extremum.
            // Branch order matters when guards overlap, and no branch may read
            // the other side or throw on rows that would never join.
            def supportedValue(e: Expression, side: AttributeSet): Boolean = e match {
              case If(test, yes, no) =>
                isGuard(test, side) && supportedValue(yes, side) && supportedValue(no, side)
              case org.apache.spark.sql.catalyst.expressions.CaseWhen(branches, otherwise) =>
                branches.forall { case (test, value) =>
                  isGuard(test, side) && supportedValue(value, side)
                } && otherwise.forall(supportedValue(_, side))
              case _ => supportedKey(e, side)
            }

            // The flag selects MIN when the build value is the lower operand.
            // Only move side-local, non-throwing expressions into the aggregate.
            // Take the extremum of the result, since the expression need not
            // preserve the input order (e.g. subtraction or remainder).
            def bound(low: Expression, high: Expression): Option[(Expression, Boolean)] =
              Option.when(low.dataType == high.dataType && isIntegralOrDateType(low.dataType) &&
                  low.references.nonEmpty && high.references.nonEmpty &&
                  ((supportedValue(low, left) && supportedValue(high, right)) ||
                    (supportedValue(low, right) && supportedValue(high, left)))) {
                if (low.references.subsetOf(right)) (low, true) else (high, false)
              }

            test match {
              case LessThan(a, b) => bound(a, b)
              case LessThanOrEqual(a, b) => bound(a, b)
              case GreaterThan(a, b) => bound(b, a)
              case GreaterThanOrEqual(a, b) => bound(b, a)
              case _ => None
            }
          }

          // A build-side guard within an OR branch cannot filter the whole build.
          // Only move simple tests that are safe to evaluate on every row.
          def isGuard(term: Expression, side: AttributeSet): Boolean = term match {
            // Keep a side-local disjunction intact. Its branches can overlap
            // and must mask the same row without expanding the range tests.
            case Or(l, r) => isGuard(l, side) && isGuard(r, side)
            case And(l, r) => isGuard(l, side) && isGuard(r, side)
            // Keep membership intact, including null list elements. Catalyst
            // may already have converted a literal IN list to a hash set.
            case In(a: Attribute, values) =>
              side.contains(a) && isIntegralOrDateType(a.dataType) &&
                values.forall(_.isInstanceOf[Literal])
            case InSet(a: Attribute, _) =>
              side.contains(a) && isIntegralOrDateType(a.dataType)
            case IsNull(a: Attribute) => side.contains(a)
            case IsNotNull(a: Attribute) => side.contains(a)
            case cmp: BinaryComparison =>
              def safe(a: Expression, b: Expression): Boolean = (a, b) match {
                case (attr: Attribute, lit: Literal) =>
                  side.contains(attr) && attr.dataType == lit.dataType &&
                    isIntegralOrDateType(attr.dataType)
                case _ => false
              }
              safe(cmp.left, cmp.right) || safe(cmp.right, cmp.left)
            case _ => false
          }

          // An AND needs one build row satisfying every comparison. Compute the
          // extremum over just the rows passing this branch's guards. If none
          // qualify, the null bound cannot satisfy any range comparison.
          def witnessesFor(test: Expression): Seq[(Alias, Expression)] = {
            val (guards, terms) = splitConjunctivePredicates(test).partition(isGuard(_, right))
            val (probeGuards, comparisons) = terms.partition(isGuard(_, left))
            val result = if (guards.nonEmpty && comparisons.isEmpty) {
              val flag = Max(If(guards.reduceLeft(And), Literal(1), Literal(0)))
              val witness = Alias(flag.toAggregateExpression(), "witness")()
              Seq(witness -> EqualTo(witness.toAttribute, Literal(1)))
            } else {
              comparisons match {
                case Seq(Not(cmp: EqualTo)) => differenceWitnesses(guards, cmp)
                case Seq(Not(cmp: EqualNullSafe)) => differenceWitnesses(guards, cmp)
                case _ => rangeWitnesses(guards, comparisons)
              }
            }
            // A probe test is constant across all build rows for this probe.
            // Keep it inside its OR branch, including when testing an extremum.
            // Pushing it below an anti join would discard unmatched probes.
            result.map { case (witness, matched) =>
              witness -> probeGuards.foldLeft[Expression](matched)(And.apply)
            }
          }

          def rangeWitnesses(
              guards: Seq[Expression],
              terms: Seq[Expression]): Seq[(Alias, Expression)] = {
            import org.apache.spark.sql.catalyst.expressions.{Greatest, Least}

            def summarize(value: Expression, minimum: Boolean, filters: Seq[Expression],
                test: Expression, replace: Expression): (Alias, Expression) = {
              val input = filters.reduceLeftOption(And).fold[Expression](value) { guard =>
                If(guard, value, Literal.create(null, value.dataType))
              }
              val fn = if (minimum) Min(input) else Max(input)
              val witness = Alias(fn.toAggregateExpression(), "witness")()
              val comparison = test.transformDown {
                case e if e == replace => witness.toAttribute
              }
              witness -> comparison
            }

            // Optional limits (b IS NULL OR b < x) constrain only rows with
            // a value. Combine them on each row before grouping, without
            // expanding all combinations of missing limits into OR branches.
            def optional(test: Expression): Option[Expression] = test match {
              case Or(IsNull(v: Attribute), cmp) if range(cmp).exists(_._1 == v) => Some(cmp)
              case Or(cmp, IsNull(v: Attribute)) if range(cmp).exists(_._1 == v) => Some(cmp)
              case _ => None
            }

            val optionalTests = terms.map(optional)
            val tests = terms.zip(optionalTests).map { case (term, cmp) => cmp.getOrElse(term) }
            val bounds = tests.flatMap(range)
            bounds.headOption.toSeq.flatMap { case (value, minimum) =>
              val values = bounds.map(_._1).distinct
              val probe = tests.head.children.find(_.references.subsetOf(left))
              if (bounds.size != tests.size || !bounds.forall(_._2 == minimum)) {
                Seq.empty
              } else if (values.size == 1 && optionalTests.forall(_.isEmpty)) {
                Seq(summarize(value, minimum, guards, tests.reduceLeft(And), value))
              } else if (values.size > 1 &&
                  probe.exists(p => tests.forall(_.children.contains(p)))) {
                // LEAST and GREATEST skip absent limits. Only required comparisons
                // must reject the whole row when their operand is null.
                val required = bounds.zip(optionalTests).collect {
                  case ((v, _), None) => v
                }.distinct
                val complete = guards ++ required.filter(_.nullable).map(IsNotNull.apply)
                // With no required limits, an unrestricted row matches even a null probe.
                val unrestricted = if (required.isEmpty) {
                  witnessesFor((guards ++ values.map(IsNull.apply)).reduceLeft(And))
                } else {
                  Seq.empty
                }
                def limit(inputs: Seq[Expression]): Expression = inputs.distinct match {
                  case Seq(single) => single
                  case many => if (minimum) Greatest(many) else Least(many)
                }
                val (strict, inclusive) = tests.zip(bounds.map(_._1)).partition {
                  case (test, _) => test.isInstanceOf[LessThan] || test.isInstanceOf[GreaterThan]
                }
                val constrained = if (strict.isEmpty || inclusive.isEmpty) {
                  Seq(summarize(limit(values), minimum, complete, tests.head, value))
                } else {
                  // For b < x AND c <= x, use b < x on rows where b >= c and
                  // c <= x elsewhere. Group the two sets separately and OR the
                  // results. This avoids incrementing a bound that could overflow.
                  val open = limit(strict.map(_._2))
                  val closed = limit(inclusive.map(_._2))
                  val useOpen = if (minimum) GreaterThanOrEqual(open, closed)
                    else LessThanOrEqual(open, closed)
                  // When one side has no limit, use the other. If both are
                  // absent, neither null contributes to MIN or MAX.
                  def select(other: Expression, wins: Expression): Expression =
                    if (optionalTests.exists(_.isDefined)) Or(IsNull(other), wins) else wins
                  Seq(summarize(open, minimum, complete :+ select(closed, useOpen),
                      strict.head._1, strict.head._2),
                    summarize(closed, minimum, complete :+ select(open, Not(useOpen)),
                      inclusive.head._1, inclusive.head._2))
                }
                constrained ++ unrestricted
              } else {
                Seq.empty
              }
            }
          }

          // A non-null value differs from the probe iff it is smaller or larger.
          // For null-safe inequality a null probe also matches any non-null bound.
          // Track actual nulls separately: an empty guarded set has null extrema
          // but must never match, even when the probe is non-null.
          def differenceWitnesses(
              guards: Seq[Expression],
              comparison: BinaryComparison): Seq[(Alias, Expression)] = {
            val (value, probe) = if (comparison.left.references.subsetOf(right)) {
              (comparison.left, comparison.right)
            } else {
              (comparison.right, comparison.left)
            }
            val minimum = rangeWitnesses(guards, Seq(LessThan(value, probe)))
            val maximum = rangeWitnesses(guards, Seq(GreaterThan(value, probe)))
            (minimum, maximum) match {
              case (Seq(lo), Seq(hi)) if comparison.isInstanceOf[EqualNullSafe] =>
                val hasNull = guards.foldLeft[Expression](IsNull(value))(And.apply)
                val flag = Max(If(hasNull, Literal(1), Literal(0)))
                val found = Alias(flag.toAggregateExpression(), "witness")()
                val mismatch = Or(And(IsNull(probe), IsNotNull(lo._1.toAttribute)),
                  And(IsNotNull(probe), EqualTo(found.toAttribute, Literal(1))))
                Seq(lo, hi, found -> mismatch)
              case (Seq(lo), Seq(hi)) => Seq(lo, hi)
              case _ => Seq.empty
            }
          }

          // Reporting periods often start at an offset from the stored key.
          // Propagate bounds through sums and differences in BigInt. If any
          // intermediate can wrap, its endpoints no longer bound the result.
          def longBounds(e: Expression): Option[(BigInt, BigInt)] = e match {
            case Literal(n: Long, LongType) => Some(BigInt(n) -> BigInt(n))
            case input: Attribute => for {
              stats <- j.right.stats.attributeStats.get(input)
              min <- stats.min.collect { case n: Long => BigInt(n) }
              max <- stats.max.collect { case n: Long => BigInt(n) }
              if min <= max
            } yield (min, max)
            case op @ (_: Add | _: Subtract) if op.dataType == LongType => for {
              (lMin, lMax) <- longBounds(op.children.head)
              (rMin, rMax) <- longBounds(op.children.last)
              (min, max) = op match {
                case _: Add => (lMin + rMin, lMax + rMax)
                case _ => (lMin - rMax, lMax - rMin)
              }
              if min.isValidLong && max.isValidLong
            } yield (min, max)
            case _ => None
          }

          // Group by the computed key when many inputs can share a witness.
          // Estimate the number of non-null values without changing how Spark
          // evaluates the key. In particular, % preserves the dividend's sign.
          def bucketSize(key: Expression): Option[BigInt] = key match {
            case a: Attribute if isIntegralOrDateType(a.dataType) =>
              j.right.stats.attributeStats.get(a).flatMap(_.distinctCount)
            case Literal(value, LongType) => Some(BigInt(if (value == null) 0 else 1))
            // COALESCE can only select a value from one of its inputs. Count
            // overlapping domains separately and let bucketSummary add null
            // once. An unknown fallback must disable the broadcast estimate.
            case Coalesce(inputs) =>
              val sizes = inputs.flatMap(bucketSize)
              Option.when(sizes.size == inputs.size)(sizes.sum)
            case BitwiseAnd(_, Literal(n: Long, LongType)) if n >= 0 =>
              Some(BigInt(1) << java.lang.Long.bitCount(n))
            // DIV by a positive constant is monotone. Divide each endpoint
            // separately to truncate toward zero, even across zero. Subtract
            // in BigInt since the span can exceed Long.MaxValue.
            case op @ IntegralDivide(input, _, _) => for {
              width <- positiveDivisor(op)
              (min, max) <- longBounds(input)
            } yield max / width - min / width + 1
            case op: Pmod => positiveDivisor(op)
            case op: Remainder => positiveDivisor(op).map(_ * 2 - 1)
            case _ => None
          }

          def positiveDivisor(op: BinaryArithmetic): Option[BigInt] = op.right match {
            case Literal(n: Long, LongType) if n > 0 => Some(BigInt(n))
            case _ => None
          }

          def bucketSummary(bounds: Seq[Alias], test: Expression): Option[Join] = {
            val inputs = equalities.flatMap(_.children.filter(_.references.subsetOf(right)))
              .distinct
            val groups = inputs.flatMap { key =>
              bucketSize(key).map { size =>
                val output = key match {
                  case a: Attribute => a
                  case _ => Alias(key, "bucket_key")()
                }
                output -> size
              }
            }
            val (outputs, sizes) = groups.unzip
            if (outputs.size != inputs.size || !outputs.exists(_.isInstanceOf[Alias])) {
              None
            } else {
              // Include a possible null group for each key, including <=>.
              val maxGroups = sizes.map(_ + 1).product
              val summary = Aggregate(inputs, outputs ++ bounds, j.right)
              // Spark's row estimate includes eight bytes of overhead.
              val width = 8L + summary.output.map(_.dataType.defaultSize.toLong).sum
              Option.when(maxGroups * width <= limit) {
                val replacements = inputs.zip(outputs.map(_.toAttribute)).toMap
                val condition = test.transformDown {
                  case e if replacements.contains(e) => replacements(e)
                }
                j.copy(right = summary, condition = Some(condition))
              }
            }
          }

          // A guard on a disjunction must restrict every witness. Distribute
          // only side-local guards over a single OR, so two disjunctions never
          // produce a cross product of alternatives.
          def guardedAlternatives(test: Expression): Seq[Expression] = {
            val (guards, rest) = splitConjunctivePredicates(test).partition { e =>
              isGuard(e, left) || isGuard(e, right)
            }
            rest match {
              case Seq(options: Or) if guards.nonEmpty =>
                val guard = guards.reduceLeft(And)
                splitDisjunctivePredicates(options).map(And(guard, _))
              case _ => Seq(test)
            }
          }

          // Each OR alternative can have its own witness on a different build row.
          def alternatives(tests: Seq[Expression]): Option[Join] = {
            // For a probe-only alternative the group itself proves a build row
            // exists. Keep the test on the join so an absent key never matches.
            val (probeOnly, remaining) = tests.flatMap(guardedAlternatives).partition { test =>
              splitConjunctivePredicates(test).forall(isGuard(_, left))
            }
            val witnesses = remaining.map(witnessesFor)
            if (witnesses.exists(_.isEmpty)) {
              None
            } else {
              val (bounds, comparisons) = witnesses.flatten.unzip
              val test = And(equalities.reduceLeft(And), (probeOnly ++ comparisons).reduceLeft(Or))
              broadcast(Aggregate(keys, keys ++ bounds, j.right), test)
                .orElse(bucketSummary(bounds, test))
            }
          }

          residual match {
            case Seq() =>
              // Group by the computed equality keys when the raw inputs have
              // too many distinct tuples. Catalyst lacks NDV statistics for
              // these expressions and may otherwise shuffle both sides even
              // after bucketSummary has checked the broadcast budget.
              val distinct = broadcast(Aggregate(keys, keys, j.right), cond).orElse {
                import org.apache.spark.sql.catalyst.plans.logical.{BROADCAST, HintInfo}
                bucketSummary(Seq.empty, cond).map { reduced =>
                  reduced.copy(hint = JoinHint(None, Some(HintInfo(strategy = Some(BROADCAST)))))
                }
              }
              distinct.orElse {
                // A shuffled anti join builds on the right. The outer join may
                // carry payload columns that become null literals above the anti
                // join. Check the key-only build before rejecting it as too large.
                Option.when(nullFilter.isDefined)(j).flatMap { anti =>
                  val probeSize = anti.left.stats.sizeInBytes
                  if (anti.right.stats.sizeInBytes <= probeSize) {
                    Some(anti)
                  } else {
                    val build = Project(keys, anti.right)
                    Option.when(keys.size < anti.right.output.size &&
                      build.stats.sizeInBytes < probeSize)(anti.copy(right = build))
                  }
                }
              }
            case Seq(test) => alternatives(splitDisjunctivePredicates(test))
            case terms => alternatives(Seq(terms.reduceLeft(And)))
          }
        } else {
          None
        }
      }
    }

    plan.transformUp {
      case p @ Project(_, Filter(test,
          j @ Join(left, right, kind @ (LeftOuter | RightOuter), Some(cond), JoinHint.NONE)))
          if j.duplicateResolved && test.references.nonEmpty =>
        // The preserved input must probe the anti join. The condition and projection
        // reference attributes by ID, so neither depends on the original input order.
        val (probe, build) = if (kind == LeftOuter) (left, right) else (right, left)
        val exclusion = j.copy(left = probe, right = build, joinType = LeftAnti)
        Lookup(exclusion, cond, Some(test)).map { anti =>
          // The null test rejects every match, so all projected build columns are
          // null. Restore them below the original projection to preserve expressions
          // such as coalesce(build.value, probe.value) and their output identities.
          val missing = build.output.filter(p.references.contains).map { a =>
            Alias(Literal.create(null, a.dataType), a.name)(exprId = a.exprId,
              qualifier = a.qualifier, explicitMetadata = Some(a.metadata))
          }
          val child = if (missing.isEmpty) anti else Project(probe.output ++ missing, anti)
          p.copy(child = child)
        }.getOrElse(p)

      // Explicit semi and anti joins already discard build columns and multiplicity.
      // Preserve their polarity and only group when it enables a broadcast.
      case j @ Join(_, _, LeftSemi | LeftAnti, Some(cond), JoinHint.NONE)
          if j.duplicateResolved && j.conf.cboEnabled && j.conf.autoBroadcastJoinThreshold > 0 =>
        Lookup(j, cond, None).getOrElse(j)
    }
  }

  // Move distinct branch labels below matching grouped aggregates. Grouping by
  // the label keeps identical keys in different branches separate. Require a
  // single shared scan so we don't trade parallel scans for a larger shuffle.
  private def mergeGroupedScans(u: Union): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.PredicateHelper
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Max, Min}

    case class Grouped(
        template: Aggregate,
        position: Int,
        label: Int,
        input: Project,
        filter: Filter,
        scan: LogicalRelation) extends PredicateHelper {
      val keys: Seq[Attribute] = template.groupingExpressions.collect { case a: Attribute => a }
      // Only key tests can be deferred until after grouping. Compare the other
      // conjuncts in scan context so column ordinals survive new expression IDs.
      private lazy val (keyTests, rowTests) = {
        val keySet = AttributeSet(keys)
        splitConjunctivePredicates(filter.condition).partition(_.references.subsetOf(keySet))
      }
      lazy val rowFilter: Option[Expression] = rowTests.reduceLeftOption(And)
      lazy val filteredScan: LogicalPlan = rowFilter.map(Filter(_, scan)).getOrElse(scan)

      def bind(target: Seq[Attribute]): Expression = {
        val mapping = org.apache.spark.sql.catalyst.expressions.AttributeMap(keys.zip(target))
        keyTests.reduceLeftOption(And).getOrElse(Literal.TrueLiteral).transform {
          case a: Attribute => mapping(a)
        }
      }
    }

    def supported(e: Expression): Boolean = e match {
      case _: Attribute | Alias(_: Attribute, _) => true
      case Alias(AggregateExpression(fn, Complete, false, None, _), _) => fn match {
        case Count(Seq(_: Attribute)) | Count(Seq(_: Literal)) => true
        case Min(a: Attribute) => isIntegralOrDateType(a.dataType)
        case Max(a: Attribute) => isIntegralOrDateType(a.dataType)
        case _ => false
      }
      case _ => false
    }

    def grouped(child: LogicalPlan): Option[Grouped] = child match {
      // A global aggregate must still emit a row for an empty branch.
      case a @ Aggregate(keys, outputs,
          p @ Project(cols, f @ Filter(_, scan: LogicalRelation)), None)
          if keys.nonEmpty && keys.forall(_.isInstanceOf[Attribute]) &&
            cols.forall(_.isInstanceOf[Attribute]) =>
        outputs.zipWithIndex.collectFirst {
          case (alias @ Alias(Literal(id: Int, IntegerType), _), i)
              if outputs.patch(i, Nil, 1).forall(supported) =>
            // Compare the grouping and measures by input ordinal. The scan
            // merger separately checks the original filters and file identity.
            val template = a.copy(aggregateExpressions = outputs.patch(i, Nil, 1),
              child = p.copy(child = scan))
            Grouped(template, i, id, p.copy(projectList = cols :+ alias), f, scan)
        }
      case _ => None
    }

    // A predicate on grouping keys accepts or rejects a whole group. For
    // overlapping windows, aggregate the union of the selected rows once,
    // then emit each group once per matching label. No per-row masks or
    // separate aggregate buffers are needed for the individual windows.
    def shareKeyGroups(groups: Seq[Grouped]): Option[LogicalPlan] = {
      import org.apache.spark.sql.catalyst.plans.logical.Expand
      import org.apache.spark.sql.types.BooleanType

      val first = groups.head
      val template = first.template
      val keys = first.keys
      val maxWindows = 8
      val parquet = first.scan.relation match {
        case fs: HadoopFsRelation => fs.fileFormat.getClass == classOf[ParquetFileFormat]
        case _ => false
      }
      if (!parquet || groups.size > maxWindows || !groups.forall { g =>
          (g.scan.relation eq first.scan.relation) && canFuseWithDomain(g.filter.condition) &&
            g.filteredScan.sameResult(first.filteredScan)
        }) {
        None
      } else {
        // Matching templates establish grouping order across expression IDs.
        val selected = groups.map(_.bind(keys)).reduceLeft(
          org.apache.spark.sql.catalyst.expressions.Or)
        val input = first.input.copy(projectList = first.input.projectList.dropRight(1),
          child = first.filter.copy(condition = first.rowFilter.map(And(_, selected))
            .getOrElse(selected)))
        // Keep hidden grouping keys available to the filter and give Expand
        // fresh inputs even when a visible key supplies a union output ID.
        val outputs = template.aggregateExpressions.map {
          case a: Attribute => Alias(a, a.name)()
          case measure => measure.newInstance()
        }
        val agg = template.copy(aggregateExpressions = keys.map(k => Alias(k, k.name)()) ++
          outputs, child = input)
        val (hidden, visible) = agg.output.splitAt(keys.size)
        val rows = groups.map { g =>
          visible.patch(g.position, Seq(Literal(g.label)), 0) :+ g.bind(hidden)
        }
        val keep = AttributeReference("_matches_group", BooleanType)()
        val expanded = Expand(rows, u.output :+ keep, agg)
        Some(Project(u.output, Filter(keep, expanded)))
      }
    }

    val groups = u.children.flatMap(grouped)
    groups.headOption match {
      case Some(first) if groups.size == u.children.size &&
          groups.map(_.label).distinct.size == groups.size &&
          groups.tail.forall(g => g.position == first.position &&
            g.template.sameResult(first.template)) =>
        mergeDisjointScans(u.copy(children = groups.map(_.input))) match {
          case scan: Project =>
            val label = scan.output.last
            val agg = first.template
            agg.copy(groupingExpressions = agg.groupingExpressions :+ label,
              aggregateExpressions = agg.aggregateExpressions.patch(first.position, Seq(label), 0),
              child = scan)
          case _ => shareKeyGroups(groups).getOrElse(u)
        }
      case _ => u
    }
  }

  // A single scan preserves UNION ALL multiplicity only if each input row
  // qualifies for at most one branch. Keep duplicate rows within each branch.
  private def mergeDisjointScans(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{BinaryComparison, CaseWhen, In, PredicateHelper}
    import org.apache.spark.sql.catalyst.trees.TreePattern.UNION

    case class Interval(key: Attribute, lo: Literal, hi: Literal) {
      def lower: Long = lo.value.asInstanceOf[Number].longValue()
      def upper: Long = hi.value.asInstanceOf[Number].longValue()
    }
    def relabel(a: Alias, value: Expression): Alias =
      a.copy(child = value)(a.exprId, a.qualifier, a.explicitMetadata, a.nonInheritableMetadataKeys)

    case class Branch(
        project: Project,
        scan: LogicalRelation,
        bounds: Seq[(Int, Interval)],
        condition: Expression,
        terms: Seq[Expression]) {
      def keyOrdinal: Int = bounds.head._1
      def interval: Interval = bounds.head._2
      // Only the selected interval subsumes the null check and bounds on its key.
      lazy val residual: Option[Expression] =
        terms.filterNot(_.references.contains(interval.key)).reduceLeftOption(And)

      // A different column may separate each pair of branches. Match columns
      // by scan ordinal because the relation references have distinct IDs.
      def disjoint(other: Branch): Boolean = bounds.exists { case (index, a) =>
        other.bounds.exists { case (j, b) =>
          index == j && (a.upper < b.lower || b.upper < a.lower)
        }
      }

      // UNION aligns columns by position. Compare label types and positions
      // independently of the values, which are recovered from the scan key.
      def columns(varying: Set[Int]): Project = {
        val fixed = project.projectList.zipWithIndex.collect {
          case (col, i) if !varying(i) => col
        }
        project.copy(projectList = fixed.map {
          case Alias(a: Attribute, _) => a
          case a @ Alias(v: Literal, _) => relabel(a, Literal(null, v.dataType))
          case other => other
        }, child = scan)
      }

      def valueAt(index: Int, target: LogicalRelation): Expression =
        project.projectList(index).children.head match {
          case a: Attribute => target.output(scan.output.indexWhere(_.exprId == a.exprId))
          case label => label
        }

      // Compare residuals in their scan context so matching column positions
      // compare equal across different expression IDs.
      lazy val filteredScan: LogicalPlan = residual.map(Filter(_, scan)).getOrElse(scan)
    }

    def interval(condition: Expression): Option[Interval] = condition match {
      case EqualTo(k: Attribute, v: Literal) => Some(Interval(k, v, v))
      case EqualTo(v: Literal, k: Attribute) => Some(Interval(k, v, v))
      case And(GreaterThanOrEqual(k: Attribute, lo: Literal),
          LessThanOrEqual(a: Attribute, hi: Literal)) if k.semanticEquals(a) =>
        Some(Interval(k, lo, hi))
      case And(GreaterThanOrEqual(k: Attribute, lo: Literal),
          LessThan(a: Attribute, hi: Literal)) if k.semanticEquals(a) &&
          isIntegralOrDateType(k.dataType) && lo.dataType == k.dataType &&
          hi.dataType == k.dataType && lo.value != null && hi.value != null =>
        // Check for an empty interval before subtracting at the type minimum.
        val span = Interval(k, lo, hi)
        Option.when(span.lower < span.upper) {
          span.copy(hi = toIntegralOrDateLiteral(span.upper - 1, k.dataType))
        }
      case _ => None
    }

    val maxScanRanges = 8
    object Predicates extends PredicateHelper {
      // Keep each residual paired with its own range. A branch may refer to
      // different columns or use different expression IDs for the same column.
      def tests(branches: Seq[Branch], scan: LogicalRelation): Seq[Expression] = {
        import org.apache.spark.sql.catalyst.expressions.AttributeMap

        branches.map { b =>
          val mapping = AttributeMap(b.scan.output.zip(scan.output))
          b.condition.transform { case a: Attribute => mapping(a) }
        }
      }

      def combined(tests: Seq[Expression]): Expression =
        buildBalancedPredicate(tests, org.apache.spark.sql.catalyst.expressions.Or.apply)

      def split(project: Project, condition: Expression, scan: LogicalRelation): Option[Branch] = {
        val terms = splitConjunctivePredicates(condition)
        // Sharing can change evaluation order. Only accept non-throwing tests
        // on scan columns, never casts, UDFs or subqueries.
        def safe(term: Expression): Boolean = term match {
          case IsNotNull(_: Attribute) => true
          case c: BinaryComparison => (c.left, c.right) match {
            case (a: Attribute, _: Literal) => isIntegralOrDateType(a.dataType)
            case (_: Literal, a: Attribute) => isIntegralOrDateType(a.dataType)
            case _ => false
          }
          case _ => false
        }
        if (terms.forall(safe)) {
          // Choose in schema order, independent of the branch's expression IDs.
          val byKey = terms.groupBy(_.references.head.exprId)
          val bounds = scan.output.zipWithIndex.flatMap { case (a, index) =>
            byKey.get(a.exprId).flatMap { tests =>
              // The interval itself already rejects nulls on this key.
              tests.filterNot(_.isInstanceOf[IsNotNull]).reduceLeftOption(And)
                .flatMap(interval).collect {
                  case i @ Interval(k, lo, hi) if isIntegralOrDateType(k.dataType) &&
                      lo.dataType == k.dataType && hi.dataType == k.dataType &&
                      lo.value != null && hi.value != null && i.lower <= i.upper =>
                    index -> i
                }
            }
          }
          Option.when(bounds.nonEmpty)(Branch(project, scan, bounds, condition, terms))
        } else None
      }
    }

    // The peak number of overlapping intervals is the number of scans needed
    // when routing rows by one key. It can increase only at a lower endpoint.
    // Try every common key for small unions, retaining schema order on ties.
    def chooseKey(group: IndexedSeq[Branch]): IndexedSeq[Branch] = {
      if (group.size > maxScanRanges || group.exists(_.bounds.size == 1)) {
        group
      } else {
        val byKey = group.flatMap(_.bounds).groupMap(_._1)(_._2)
        val common = byKey.iterator.filter(_._2.size == group.size)
        val ordinal = common.minBy { case (index, spans) =>
          val peak = spans.map { s =>
            spans.count(i => i.lower <= s.lower && s.lower <= i.upper)
          }.max
          (peak, index)
        }._1
        if (ordinal == group.head.keyOrdinal) group
        else group.map(b => b.copy(bounds = b.bounds.sortBy(_._1 != ordinal)))
      }
    }

    def branch(child: LogicalPlan): Option[Branch] = child match {
      case p @ Project(cols, Filter(cond, scan: LogicalRelation)) if cols.forall {
          case _: Attribute | Alias(_: Attribute, _) => true
          case Alias(v: Literal, _) => v.value != null &&
            (isIntegralOrDateType(v.dataType) || v.dataType == StringType)
          case _ => false
        } =>
        scan.relation match {
          case fs: HadoopFsRelation if fs.fileFormat.getClass == classOf[ParquetFileFormat] =>
            Predicates.split(p, cond, scan)
          case _ => None
        }
      case _ => None
    }

    plan.transformUpWithPruning(_.containsPattern(UNION)) {
      case u: Union if !u.byName && !u.allowMissingCol && u.children.size > 1 &&
          u.children.forall(_.isInstanceOf[Aggregate]) =>
        mergeGroupedScans(u)
      case u: Union if !u.byName && u.children.size > 1 =>
        // A different source, projection or unsupported branch ends a run,
        // but should not prevent sharing in the rest of the union.
        val original = u.children.toIndexedSeq
        val inputs = original.map(branch)
        // Bound the number of complete predicates evaluated per row. Larger
        // unions may still use the compact IN or range with a common residual.
        val requireCommon = inputs.size > maxScanRanges
        // Only aliases have an output ID independent of the source column.
        // Keep bare attributes fixed, even when a later branch uses an alias.
        val varying = if (requireCommon) Set.empty[Int] else {
          u.output.zipWithIndex.collect {
            case (out, i) if isIntegralOrDateType(out.dataType) && inputs.forall {
              case Some(b) => b.project.projectList(i) match {
                case Alias(a: Attribute, _) =>
                  a.dataType == out.dataType && b.scan.outputSet.contains(a)
                case _ => false
              }
              case None => false
            } => i
          }.toSet
        }
        val result = Seq.newBuilder[LogicalPlan]
        var start = 0
        while (start < inputs.size) {
          var end = start + 1
          inputs(start).foreach { first =>
            val ordinal = first.keyOrdinal
            val columns = first.columns(varying)
            // Require the same file listing and options. Compare columns by
            // position because each reference can have different attribute IDs.
            def compatible(b: Branch): Boolean =
              (b.scan.relation eq first.scan.relation) &&
                b.keyOrdinal == ordinal && b.columns(varying).sameResult(columns) &&
                (!requireCommon || b.filteredScan.sameResult(first.filteredScan))

            while (ordinal >= 0 && end < inputs.size && inputs(end).exists(compatible)) {
              end += 1
            }
          }
          if (end == start + 1) {
            result += original(start)
          } else {
            val branches = chooseKey(inputs.slice(start, end).flatten)
            val ordered = branches.indices.sortBy(i => branches(i).interval.lower)

            def shared(
                indices: Seq[Int],
                ranges: Seq[(Literal, Literal)],
                multiKey: Boolean = false): Project = {
              // Sort by key for label selection, but take the output attributes
              // from the earliest original branch in this scan.
              val first = branches(indices.min)
              val key = first.interval.key
              val sorted = indices.map(branches)
              val spans = sorted.map(_.interval)
              lazy val tests = Predicates.tests(sorted, first.scan)
              lazy val condition = if (ranges.isEmpty) {
                In(key, spans.map(_.lo))
              } else {
                ranges.map[Expression] { case (lo, hi) =>
                  And(GreaterThanOrEqual(key, lo), LessThanOrEqual(key, hi))
                }.reduceLeft(org.apache.spark.sql.catalyst.expressions.Or)
              }
              // Only matching, non-null keys survive the filter. For disjoint
              // intervals the first matching upper bound identifies the branch,
              // even for a sparse IN list. Keep the original output IDs.
              val outputs = first.project.projectList.zipWithIndex.map {
                case (a: Alias, index) if varying(index) || a.child.isInstanceOf[Literal] =>
                  val values = sorted.map(_.valueAt(index, first.scan))
                  if (values.forall(_.semanticEquals(a.child))) a
                  else {
                    // With overlapping primary ranges only the complete filter
                    // identifies the matching branch, including null semantics.
                    val guards = if (multiKey) tests.init
                      else spans.init.map(span => LessThanOrEqual(key, span.hi))
                    val cases = guards.zip(values.init)
                    // CASE does not inherit the source column's metadata.
                    a.copy(child = CaseWhen(cases, Some(values.last)))(a.exprId, a.qualifier,
                      Some(a.metadata), a.nonInheritableMetadataKeys)
                  }
                case (other, _) => other
              }
              val predicate = if (multiKey || (!requireCommon &&
                  sorted.exists(b => !b.filteredScan.sameResult(first.filteredScan)))) {
                Predicates.combined(tests)
              } else {
                first.residual.map(And(condition, _)).getOrElse(condition)
              }
              Project(outputs, Filter(predicate, first.scan))
            }
            val spans = ordered.map(i => branches(i).interval)
            if (spans.forall(i => i.lower == i.upper) &&
                spans.map(_.lower).distinct.size == spans.size) {
              result += shared(ordered, Nil)
            } else {
              // Each chain covers a contiguous range exactly once. Multiple
              // chains can end at the same key.
              val chains = mutable.ArrayBuffer.empty[mutable.ArrayBuffer[Int]]
              val waiting = mutable.HashMap.empty[Long, List[Int]]
              ordered.foreach { i =>
                val span = branches(i).interval
                val chain = waiting.getOrElse(span.lower, Nil) match {
                  case id :: rest =>
                    waiting(span.lower) = rest
                    id
                  case Nil =>
                    chains += mutable.ArrayBuffer.empty[Int]
                    chains.size - 1
                }
                chains(chain) += i
                if (span.upper < Long.MaxValue) {
                  val next = span.upper + 1
                  waiting(next) = chain :: waiting.getOrElse(next, Nil)
                }
              }
              // Chains start in key order. Share a scan across gaps only if no
              // row can match two chains. Bound the per-row OR predicate and
              // retain one pair of comparisons per contiguous run.
              def bounds(chain: mutable.ArrayBuffer[Int]): (Literal, Literal) =
                (branches(chain.head).interval.lo, branches(chain.last).interval.hi)

              if (chains.size <= maxScanRanges && chains.indices.drop(1).forall { i =>
                  branches(chains(i - 1).last).interval.upper <
                    branches(chains(i).head).interval.lower
                }) {
                result += shared(ordered, chains.map(bounds).toSeq)
              } else if (!requireCommon && branches.combinations(2).forall { pair =>
                  pair.head.disjoint(pair.last)
                }) {
                result += shared(ordered, Nil, multiKey = true)
              } else if (!requireCommon) {
                // Overlapping windows need separate scans only where they overlap.
                // In lower-bound order, start a scan only when every existing
                // scan still covers this key. This preserves UNION ALL duplicates
                // with one scan per level of overlap, even across gaps.
                // Keep adjacent intervals together for compact range filters.
                type Chain = mutable.ArrayBuffer[Int]
                val scans = mutable.ArrayBuffer.empty[mutable.ArrayBuffer[Chain]]
                chains.foreach { chain =>
                  val lower = branches(chain.head).interval.lower
                  scans.find(s => branches(s.last.last).interval.upper < lower) match {
                    case Some(scan) => scan += chain
                    case None => scans += mutable.ArrayBuffer(chain)
                  }
                }
                // The earliest branch supplies the union's output attributes.
                scans.sortBy(_.iterator.flatten.min).foreach { scan =>
                  val indices = scan.toSeq.flatten
                  if (indices.size == 1) result += original(start + indices.head)
                  else result += shared(indices, scan.toSeq.map(bounds))
                }
              } else {
                chains.sortBy(_.min).foreach { indices =>
                  if (indices.size == 1) result += original(start + indices.head)
                  else result += shared(indices.toSeq, Seq(bounds(indices)))
                }
              }
            }
          }
          start = end
        }
        val children = result.result()
        if (children.size == u.children.size) u
        else if (children.size == 1) children.head
        else u.copy(children = children)
    }
  }

  // Put the union on the producer side of a private group shuffle. Keep the
  // branch ordinal in the group: summing all rows directly would change the
  // per-branch decimal overflow and null semantics of the original two sums.
  private def groupUnionSums(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.EvalMode
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}
    import org.apache.spark.sql.catalyst.plans.logical.{GlobalLimit, LocalLimit, Sort}
    import org.apache.spark.sql.types.DecimalType

    lazy val conf = new RapidsConf(SQLConf.get)
    case class Branch(agg: Aggregate, keys: Seq[Attribute], value: Attribute)
    def projectsKey(out: Expression, key: Attribute): Boolean = out match {
      case Alias(a: Attribute, _) => key.semanticEquals(a)
      case a: Attribute => key.semanticEquals(a)
      case _ => false
    }
    // COUNT(*) needs no input column. Do not substitute it for a nullable measure count.
    def rowCount(expr: Expression): Boolean = expr match {
      case Alias(AggregateExpression(Count(Seq(Literal(1, IntegerType))),
          Complete, false, None, _), _) => true
      case _ => false
    }
    def branch(p: LogicalPlan, width: Int): Option[Branch] = p match {
      case a @ Aggregate(groups, outputs, _, None) if groups.size == width =>
        val keys = groups.collect { case k: Attribute => k }
        val (projected, measures) = outputs.splitAt(width)
        measures.headOption match {
          case Some(Alias(AggregateExpression(s @ Sum(v: Attribute, _),
              Complete, false, None, _), _)) if keys.size == width &&
              projected.zip(keys).forall { case (out, k) => projectsKey(out, k) } &&
              !keys.exists(_.semanticEquals(v)) && v.dataType.isInstanceOf[DecimalType] &&
              s.evalContext.evalMode == EvalMode.LEGACY &&
              measures.size <= 2 && measures.tail.forall(rowCount) =>
            Some(Branch(a, keys, v))
          case _ => None
        }
      case _ => None
    }

    // Only the terminal top-k path can align the two reader stages below.
    plan match {
      case limit @ GlobalLimit(Literal(n: Int, _), local @ LocalLimit(_, sort @ Sort(_, true,
          outer @ Aggregate(keys, _, u: Union, None), _)))
          if n > 0 && n < SQLConf.get.topKSortFallbackThreshold &&
            u.children.size >= 2 && !u.byName && !u.allowMissingCol && u.deterministic &&
            keys.nonEmpty && keys.size < u.output.size &&
            keys.zip(u.output).forall { case (k, out) => k.semanticEquals(out) } &&
            plan.subqueriesAll.isEmpty &&
            SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
            SQLConf.get.coalesceShufflePartitionsEnabled &&
            SQLConf.get.pipelinedShuffleFullPlanAQEEnabled &&
            !SQLConf.get.getConf(SQLConf.REQUIRE_ALL_CLUSTER_KEYS_FOR_DISTRIBUTION) &&
            PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf) =>
        val width = keys.size
        val inputs = u.children.flatMap(branch(_, width))
        inputs.headOption match {
          case Some(Branch(first, groups, v)) if inputs.size == u.children.size &&
              inputs.forall { b =>
                b.keys.zip(groups).forall { case (a, k) =>
                  a.dataType == k.dataType && a.nullable == k.nullable
                } && b.value.dataType == v.dataType && b.value.nullable == v.nullable
              } =>
            val tagged = Union(inputs.zipWithIndex.map { case (b, i) =>
              val projected = b.agg.aggregateExpressions.take(width)
              Project(projected ++ Seq(b.value, Alias(Literal(i), "_source_group")()), b.agg.child)
            })
            // Bind both aggregates to the projected keys, including their original alias IDs.
            val projected = tagged.output.take(width)
            val grouped = first.copy(
              groupingExpressions = projected :+ tagged.output.last,
              aggregateExpressions = projected ++ first.aggregateExpressions.drop(width),
              child = tagged)
            limit.copy(child = local.copy(child = sort.copy(child = outer.copy(child = grouped))))
          case _ => plan
        }
      case _ => plan
    }
  }

  // Inferred bounds can make an unselective lookup look selective and induce a semi join
  // below the aggregate. Remove only bounds already guaranteed by the other inner join key.
  private def pruneImpliedLookupBounds(plan: LogicalPlan): LogicalPlan = {
    lazy val enabled = {
      val conf = new RapidsConf(SQLConf.get)
      SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
        PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf)
    }

    plan.transformUp {
      case j @ Join(left, p @ Project(cols, f @ Filter(cond: And, _: LogicalRelation)), Inner,
          Some(EqualTo(key: Attribute, lookup: Attribute)), hint)
          if hint.rightHint.exists(_.strategy.contains(
            org.apache.spark.sql.catalyst.plans.logical.SHUFFLE_HASH)) &&
            cols.forall(_.isInstanceOf[Attribute]) && p.outputSet.contains(lookup) &&
            left.outputSet.contains(key) && key.dataType == lookup.dataType &&
            (key.dataType == IntegerType || key.dataType == LongType) && enabled &&
            left.exists(_.isInstanceOf[Aggregate]) =>
        def implied(e: Expression): Boolean = e match {
          case And(a, b) => implied(a) && implied(b)
          case IsNotNull(a: Attribute) => a.semanticEquals(lookup)
          case GreaterThanOrEqual(a: Attribute, v: Literal) =>
            a.semanticEquals(lookup) && left.constraints.contains(GreaterThanOrEqual(key, v))
          case LessThanOrEqual(a: Attribute, v: Literal) =>
            a.semanticEquals(lookup) && left.constraints.contains(LessThanOrEqual(key, v))
          case _ => false
        }
        if (implied(cond)) {
          j.copy(right = p.copy(child = f.copy(condition = IsNotNull(lookup))))
        } else {
          j
        }
    }
  }

  private def safeCountInput(x: Expression): Boolean =
    x.deterministic && !x.throwable && !SubqueryExpression.hasSubquery(x)

  // Duplicates cannot change a zero test. Count complete rows with a single
  // nullable marker so even wide tuples need no distinct keys in the shuffle.
  private object PresenceCount {
    import org.apache.spark.sql.catalyst.expressions.If
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}

    def unapply(e: Expression): Option[AggregateExpression] = e match {
      case AggregateExpression(Count(xs), Complete, true, filter, _) if xs.nonEmpty &&
          xs.forall(safeCountInput) && filter.forall(safeCountInput) =>
        val complete = xs.map(x => IsNotNull(x): Expression).reduceLeft(And)
        val eligible = filter.fold(complete)(And(_, complete))
        val marker = If(eligible, Literal(1), Literal.create(null, IntegerType))
        Some(Count(Seq(marker)).toAggregateExpression())
      case _ => None
    }
  }

  private object PresenceTest {
    // Before constant folding, SQL integer literals are widened to match COUNT.
    private object Threshold {
      def unapply(e: Expression): Option[Long] = e match {
        case Literal(n: Long, _) => Some(n)
        case Cast(Literal(n: Int, _), LongType, _, _) => Some(n.toLong)
        case _ => None
      }
    }

    def unapply(e: Expression): Option[Expression] = e match {
      case EqualTo(n, Threshold(0L)) => Some(n)
      case GreaterThan(n, Threshold(0L)) => Some(n)
      case GreaterThanOrEqual(n, Threshold(1L)) => Some(n)
      case _ => None
    }
  }

  private object BooleanCount {
    import org.apache.spark.sql.catalyst.expressions.If
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}
    import org.apache.spark.sql.types.BooleanType

    def unapply(e: Expression): Option[Expression] = e match {
      case AggregateExpression(Count(Seq(x)), Complete, true, filter, _)
          if x.dataType == BooleanType && safeCountInput(x) && filter.forall(safeCountInput) =>
        // Mask rejected rows before both extrema. A null filter also rejects the row.
        Some(filter.fold(x)(If(_, x, Literal.create(null, BooleanType))))
      case _ => None
    }
  }

  private def countsGroupingKeys(agg: Aggregate, e: Expression): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}

    e match {
      case AggregateExpression(Count(xs), Complete, true, filter, _) =>
        filter.forall(safeCountInput) && xs.nonEmpty && xs.forall {
          case x: Attribute => agg.groupingExpressions.exists(_.semanticEquals(x))
          case _ => false
        }
      case _ => false
    }
  }

  private def replaceBoundedCounts(agg: Aggregate): Aggregate = {
    import org.apache.spark.sql.catalyst.expressions.If
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Max, Min}

    agg.copy(aggregateExpressions = agg.aggregateExpressions.map {
      case out @ Alias(e @ PresenceCount(rows), _) if countsGroupingKeys(agg, e) =>
        // At most one tuple per group. Count it only when a complete tuple
        // passes the filter, including when the group contains duplicate rows.
        val count = If(GreaterThan(rows, Literal(0L)), Literal(1L), Literal(0L))
        out.copy(child = count)(out.exprId, out.qualifier, out.explicitMetadata,
          out.nonInheritableMetadataKeys)
      case a @ Alias(test @ PresenceTest(PresenceCount(count)), _) =>
        val flag = test.withNewChildren(Seq(count, test.children.last))
        a.copy(child = flag)(a.exprId, a.qualifier, a.explicitMetadata,
          a.nonInheritableMetadataKeys)
      case out @ Alias(BooleanCount(x), _) =>
        // Both extrema ignore nulls. Equal non-null extrema mean one state.
        val lo = Min(x).toAggregateExpression()
        val hi = Max(x).toAggregateExpression()
        val count = If(IsNotNull(lo), If(EqualTo(lo, hi), Literal(1L), Literal(2L)), Literal(0L))
        out.copy(child = count)(out.exprId, out.qualifier, out.explicitMetadata,
          out.nonInheritableMetadataKeys)
      case out @ Alias(a @ AggregateExpression(Count(Seq(x: Attribute)), Complete,
          true, Some(predicate), _), _) =>
        // COUNT ignores nulls. Masking the key lets Spark deduplicate it directly
        // without expanding rows to track which duplicates passed the filter.
        val key = If(predicate, x, Literal.create(null, x.dataType))
        val count = a.copy(aggregateFunction = Count(Seq(key)), filter = None)
        out.copy(child = count)(out.exprId, out.qualifier, out.explicitMetadata,
          out.nonInheritableMetadataKeys)
      case other => other
    })
  }

  // Spark expands one row per distinct input before the pre-CBO rules run.
  // After replacing presence tests and Boolean counts with partial aggregates,
  // Spark can still deduplicate one ordinary COUNT directly, without Expand.
  def pruneBoundedDistinctSets(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}
    import org.apache.spark.sql.catalyst.trees.TreePattern.AGGREGATE

    if (!plan.containsPattern(AGGREGATE) || !plan.resolved || plan.isStreaming ||
        !new RapidsConf(SQLConf.get).isSqlEnabled) {
      plan
    } else {
      plan.transformUpWithPruning(_.containsPattern(AGGREGATE)) {
        case agg: Aggregate if agg.groupingExpressions.nonEmpty =>
          val distinct = agg.aggregateExpressions.filter(_.exists {
            case a: AggregateExpression => a.isDistinct
            case _ => false
          })
          val remaining = distinct.filterNot {
            case Alias(BooleanCount(_), _) | Alias(PresenceTest(PresenceCount(_)), _) => true
            case Alias(e, _) => countsGroupingKeys(agg, e)
            case _ => false
          }
          remaining match {
            case Seq() if distinct.size > 1 || distinct.exists {
                case Alias(e: AggregateExpression, _) =>
                  e.filter.nonEmpty && countsGroupingKeys(agg, e)
                case _ => false
              } => replaceBoundedCounts(agg)
            case Seq(Alias(AggregateExpression(Count(Seq(_: Attribute)), Complete,
                true, filter, _), _)) if (distinct.size > 1 || filter.nonEmpty) &&
                filter.forall(safeCountInput) =>
              replaceBoundedCounts(agg)
            case Seq(out @ Alias(a @ AggregateExpression(Count(xs), Complete,
                true, filter, _), _)) if xs.size > 1 && xs.forall(_.isInstanceOf[Attribute]) &&
                filter.forall(safeCountInput) =>
              // Grouping columns cannot distinguish tuples within a group. A null in
              // any of them still disqualifies the entire tuple from COUNT.
              val (fixed, varying) = xs.partition(x => agg.groupingExpressions.exists {
                case key: Attribute => key.semanticEquals(x)
                case _ => false
              })
              varying match {
                case Seq(value) =>
                  val eligible = fixed.foldLeft(filter) { (cond, key) =>
                    Some(cond.fold[Expression](IsNotNull(key))(And(_, IsNotNull(key))))
                  }
                  val count = a.copy(aggregateFunction = Count(Seq(value)), filter = eligible)
                  val narrowed = out.copy(child = count)(out.exprId, out.qualifier,
                    out.explicitMetadata, out.nonInheritableMetadataKeys)
                  replaceBoundedCounts(agg.copy(aggregateExpressions =
                    agg.aggregateExpressions.map(e => if (e eq out) narrowed else e)))
                case _ => agg
              }
            case _ => agg
          }
      }
    }
  }

  private[sql] def pruneAggregateKeys(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{CaseWhen, Coalesce, If, In, Or, PredicateHelper}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Average, Complete, Count, Max, Min, StddevSamp}

    object Predicates extends PredicateHelper {
      def contains(condition: Expression, domain: Expression): Boolean =
        splitConjunctivePredicates(condition).exists(_.semanticEquals(domain))

      def extremumBounds(cond: Expression, outputs: AttributeSet): Seq[Expression] =
        splitConjunctivePredicates(cond).filterNot {
          case IsNotNull(a: Attribute) => outputs.contains(a)
          case _ => false
        }

      private def commonDomain(branches: Seq[Seq[Expression]], key: Attribute): Option[In] = {
        val values = branches.map { branch =>
          branch.collectFirst {
            case EqualTo(a: Attribute, v: Literal) if a.semanticEquals(key) &&
                v.value != null && v.dataType == key.dataType => v
          }
        }
        Option.when(values.forall(_.isDefined))(In(key, values.flatten.distinct))
      }

      def domain(condition: Expression, key: Attribute): Option[In] =
        splitConjunctivePredicates(condition).iterator.collect { case o: Or => o }.flatMap { o =>
          commonDomain(splitDisjunctivePredicates(o).map(splitConjunctivePredicates), key)
        }.nextOption()

      // Each alternative of every metric must constrain the same key. Keep the
      // original predicates to distinguish overlapping branches and residuals.
      // Only simple comparisons can be skipped without hiding errors or changing
      // the evaluation of nondeterministic expressions.
      def contributorDomain(filters: Seq[Expression]): Option[Expression] = {
        import org.apache.spark.sql.catalyst.expressions.BinaryComparison

        val branches = filters.flatMap(splitDisjunctivePredicates).map(splitConjunctivePredicates)
        val safe = branches.forall(_.forall {
          case c: BinaryComparison => c.left.isInstanceOf[Attribute] &&
            c.right.isInstanceOf[Literal] && isIntegralOrDateType(c.left.dataType) &&
            c.left.dataType == c.right.dataType
          case _ => false
        })
        if (safe) {
          branches.headOption.iterator.flatten.collect {
            case EqualTo(key: Attribute, _: Literal) => key
          }.flatMap(commonDomain(branches, _)).nextOption().orElse {
            // For one or two simple ranges on the same column, filter by their
            // union. Each metric still applies its own condition, including on
            // rows in the overlap. Avoid duplicating complex predicates.
            val ranges = filters.distinct
            val bounded = ranges.size <= 2 && ranges.forall {
              case _: GreaterThan | _: GreaterThanOrEqual | _: LessThan | _: LessThanOrEqual =>
                true
              case _ => false
            }
            Option.when(bounded && AttributeSet(ranges).size == 1)(ranges.reduceLeft(Or))
          }
        } else {
          None
        }
      }
    }

    // Do not suppress errors from arbitrary expressions or overflowing reductions
    // on the discarded groups. Restrict moment inputs to integral columns.
    def simple(e: Expression): Boolean = e match {
      case _: Attribute | _: Literal => true
      case a: Alias => simple(a.child)
      case a: AggregateExpression if a.filter.isEmpty => a.aggregateFunction match {
        case f @ (_: Count | _: Min | _: Max) => f.children.forall(simple)
        case Average(x: Attribute, _) => isIntegralOrDateType(x.dataType)
        case s: StddevSamp => s.child match {
          case c: Cast if c.child.isInstanceOf[Attribute] => isIntegralOrDateType(c.child.dataType)
          case _ => false
        }
        case _ => false
      }
      case _ => false
    }

    // This rule runs after predicate pushdown. Reach the dimension side of
    // an inner equijoin so its broadcast can also restrict the fact scan.
    def restrict(p: LogicalPlan, domain: Expression): LogicalPlan = p match {
      case pr: Project if pr.projectList.forall(_.isInstanceOf[Attribute]) =>
        pr.copy(child = restrict(pr.child, domain))
      case j @ Join(l, r, Inner, Some(EqualTo(_: Attribute, _: Attribute)), _) =>
        if (domain.references.subsetOf(l.outputSet)) j.copy(left = restrict(l, domain))
        else j.copy(right = restrict(r, domain))
      case f: Filter if f.condition.deterministic =>
        if (Predicates.contains(f.condition, domain)) f
        else f.copy(condition = And(f.condition, domain))
      case _ => Filter(domain, p)
    }

    // For a single argument, COUNT, MIN and MAX ignore a null result on both
    // false and unknown conditions. A non-null ELSE could contribute a value.
    def conditionalFilter(a: AggregateExpression): Option[Expression] = {
      def nullLiteral(e: Expression): Boolean = e match {
        case Literal(null, _) => true
        case _ => false
      }
      a.aggregateFunction match {
        case f @ (_: Count | _: Min | _: Max) =>
          f.children match {
            case Seq(CaseWhen(Seq((cond, value)), other))
                if simple(value) && other.forall(nullLiteral) => Some(cond)
            case Seq(If(cond, value, Literal(null, _))) if simple(value) => Some(cond)
            case _ => None
          }
        case _ => None
      }
    }

    // A global aggregate still emits one row on empty input. Keep each FILTER
    // or conditional intact for rows contributing to only some reductions.
    def contributionFilter(e: Expression): Option[Expression] = e match {
      case Alias(a: AggregateExpression, _) if a.filter.isEmpty => conditionalFilter(a)
      case Alias(a: AggregateExpression, _) if simple(a.copy(filter = None)) => a.filter
      case _ => None
    }

    def restrictContributors(agg: Aggregate): Aggregate = {
      val metrics = agg.aggregateExpressions.filterNot {
        case a: Attribute => agg.groupingExpressions.exists(_.semanticEquals(a))
        case _ => false
      }
      val filters = metrics.flatMap(contributionFilter)
      if (filters.size == metrics.size && filters.nonEmpty) {
        Predicates.contributorDomain(filters).map { domain =>
          agg.copy(child = restrict(agg.child, domain))
        }.getOrElse(agg)
      } else {
        agg
      }
    }

    // Each required MAX lower bound or MIN upper bound must have a witness
    // in every surviving group. Keep the union of those rows so that different
    // rows can supply different extrema. Recheck HAVING for groups that only
    // satisfy some bounds. Other metrics could depend on discarded rows.
    def pushExtrema(cond: Expression, agg: Aggregate): Option[LogicalPlan] = {
      import org.apache.spark.sql.catalyst.expressions.BinaryComparison
      import org.apache.spark.sql.catalyst.expressions.aggregate.Complete

      val metrics = agg.aggregateExpressions.filterNot {
        case a: Attribute => agg.groupingExpressions.exists(_.semanticEquals(a))
        case _ => false
      }
      val bounds = Predicates.extremumBounds(cond, AttributeSet(metrics.map(_.toAttribute)))
      def inputBound(e: Expression): Option[Expression] = e match {
        case out @ Alias(AggregateExpression(fn, Complete, false, None, _), _)
            if isIntegralOrDateType(out.dataType) =>
          bounds.collectFirst {
            case c: BinaryComparison if c.left.semanticEquals(out.toAttribute) &&
                c.right.isInstanceOf[Literal] => c
          }.flatMap { c =>
            (fn, c) match {
              case (Max(x: Attribute), _: GreaterThan | _: GreaterThanOrEqual) =>
                Some(c.withNewChildren(Seq(x, c.right)))
              case (Min(x: Attribute), _: LessThan | _: LessThanOrEqual) =>
                Some(c.withNewChildren(Seq(x, c.right)))
              case _ => None
            }
          }
        case _ => None
      }
      val inputs = metrics.flatMap(inputBound)
      if (inputs.nonEmpty && inputs.size == metrics.size && inputs.size == bounds.size) {
        val keep = inputs.reduceLeft(Or)
        val alreadyFiltered = agg.child match {
          case Filter(existing, _) => Predicates.contains(existing, keep)
          case _ => false
        }
        Option.unless(alreadyFiltered) {
          val pruned = agg.copy(child = Filter(keep, agg.child))
          if (inputs.size == 1) pruned else Filter(cond, pruned)
        }
      } else {
        None
      }
    }

    // Removing the last row of a group is safe only when HAVING rejects the
    // result for no contributors. COUNT returns zero and extrema return null.
    def rejectsEmpty(cond: Expression, agg: Aggregate): Boolean = {
      def matches(attr: Attribute)(test: AggregateExpression => Boolean): Boolean =
        agg.aggregateExpressions.exists {
          case a @ Alias(e: AggregateExpression, _) => a.exprId == attr.exprId && test(e)
          case _ => false
        }

      cond match {
        case And(l, r) => rejectsEmpty(l, agg) || rejectsEmpty(r, agg)
        case Or(l, r) => rejectsEmpty(l, agg) && rejectsEmpty(r, agg)
        case GreaterThan(a: Attribute, Literal(n: Long, _)) if n >= 0 =>
          matches(a)(_.aggregateFunction.isInstanceOf[Count])
        case IsNotNull(a: Attribute) => matches(a) { e =>
          e.aggregateFunction.isInstanceOf[Min] || e.aggregateFunction.isInstanceOf[Max]
        }
        case _ => false
      }
    }

    // Testing for one or several distinct values only needs partial extrema,
    // avoiding the shuffle by (key, value). Keep ordinary counts and extrema
    // with their original aliases in the same partial aggregate.
    def distinctCandidates(agg: Aggregate): Seq[Expression] = {
      agg.aggregateExpressions.filterNot {
        case a: Attribute => agg.groupingExpressions.exists(_.semanticEquals(a))
        case Alias(AggregateExpression(f @ (_: Count | _: Min | _: Max),
            Complete, false, None, _), _) => f.children.forall(simple)
        case _ => false
      }
    }

    object DistinctInput {
      // Preserve the conditional inside both extrema so groups with no
      // qualifying rows still contribute to other aggregates. The predicate
      // may run twice, so only duplicate deterministic, subquery-free tests.
      def unapply(e: Expression): Option[Seq[Expression]] = e match {
        case a @ AggregateExpression(Count(Seq(x)), Complete, true, None, _)
            if isIntegralOrDateType(x.dataType) && (x.isInstanceOf[Attribute] ||
              conditionalFilter(a).exists(c => c.deterministic &&
                !SubqueryExpression.hasSubquery(c))) => Some(Seq(x))
        // COUNT(DISTINCT x, y) ignores the entire pair if either field is null.
        // Mask just the opposite field, since each extremum already ignores nulls.
        case AggregateExpression(Count(Seq(x: Attribute, y: Attribute)), Complete,
            true, None, _)
            if isIntegralOrDateType(x.dataType) && isIntegralOrDateType(y.dataType) =>
          def masked(value: Attribute, other: Attribute): Expression =
            if (other.nullable) If(IsNotNull(other), value, Literal.create(null, value.dataType))
            else value
          Some(Seq(masked(x, y), masked(y, x)))
        case _ => None
      }
    }

    object CardinalityTest {
      // A nonempty set of pairs is a singleton iff both components are constant.
      type Bounds = Seq[(Expression, Expression)]
      private def singleton(bounds: Bounds): Expression =
        bounds.map { case (hi, lo) => EqualTo(hi, lo): Expression }.reduceLeft(And)
      private def varied(bounds: Bounds): Expression =
        bounds.map { case (hi, lo) => GreaterThan(hi, lo): Expression }.reduceLeft(Or)

      def unapply(e: Expression): Option[(Expression, Bounds => Expression)] =
        e match {
          case EqualTo(n, Literal(1L, _)) => Some((n, singleton))
          case GreaterThan(n, Literal(1L, _)) => Some((n, varied))
          case GreaterThanOrEqual(n, Literal(2L, _)) => Some((n, varied))
          case _ => None
        }
    }

    def testDistinctValues(p: Project, cond: Expression, agg: Aggregate): LogicalPlan = {
      (cond, distinctCandidates(agg)) match {
        case (PresenceTest(a: Attribute), Seq(out @ Alias(PresenceCount(count), _)))
            if a.exprId == out.exprId && !p.references.contains(out.toAttribute) =>
          val fields = agg.aggregateExpressions.map {
            case e if e.exprId == out.exprId => Alias(count, out.name)(out.exprId)
            case e => e
          }
          p.copy(child = Filter(cond, agg.copy(aggregateExpressions = fields)))
        case (CardinalityTest(a: Attribute, compare), Seq(out @ Alias(DistinctInput(xs), _)))
            if a.exprId == out.exprId && !p.references.contains(out.toAttribute) =>
          val bounds = xs.map { x =>
            val lo = Alias(Min(x).toAggregateExpression(), "lo")()
            val hi = Alias(Max(x).toAggregateExpression(), "hi")()
            (hi, lo)
          }
          val retained = agg.aggregateExpressions.filterNot(_.exprId == out.exprId)
          val extrema = bounds.flatMap { case (hi, lo) => Seq(lo, hi) }
          val summary = agg.copy(aggregateExpressions = retained ++ extrema)
          val attrs = bounds.map { case (hi, lo) => (hi.toAttribute, lo.toAttribute) }
          p.copy(child = Filter(compare(attrs), summary))
        case _ => p
      }
    }

    def projectDistinctTest(agg: Aggregate): Aggregate = distinctCandidates(agg) match {
      case Seq(Alias(BooleanCount(_), _)) => replaceBoundedCounts(agg)
      case tests if tests.nonEmpty && tests.forall {
          case Alias(PresenceTest(PresenceCount(_)), _) => true
          case _ => false
        } =>
        replaceBoundedCounts(agg)
      // Share the same reductions across all tests of this input. Retain
      // the original plan if another output still needs the distinct shuffle.
      case Alias(CardinalityTest(DistinctInput(xs), _), _) +: rest if rest.forall {
          case Alias(CardinalityTest(DistinctInput(ys), _), _) =>
            xs.corresponds(ys)(_.semanticEquals(_))
          case _ => false
        } =>
        val bounds = xs.map { x =>
          (Max(x).toAggregateExpression(), Min(x).toAggregateExpression())
        }
        agg.copy(aggregateExpressions = agg.aggregateExpressions.map {
          case a @ Alias(CardinalityTest(DistinctInput(_), compare), _) =>
            // All-null groups have zero distinct values, so both tests are false.
            val flag = Coalesce(Seq(compare(bounds), Literal(false)))
            a.copy(child = flag)(a.exprId, a.qualifier, a.explicitMetadata,
              a.nonInheritableMetadataKeys)
          case other => other
        })
      case _ => agg
    }

    plan.transformUp {
      case p @ Project(fields, Filter(cond, agg: Aggregate))
          if agg.groupingExpressions.nonEmpty && fields.forall(_.isInstanceOf[Attribute]) =>
        testDistinctValues(p, cond, agg)

      case agg: Aggregate if agg.groupingExpressions.isEmpty => restrictContributors(agg)
      case agg: Aggregate => projectDistinctTest(agg)

      // A shared aggregate can have a different HAVING test for each requested key.
      // Keep those tests above the aggregate, but discard groups that cannot pass any
      // alternative before building the hash table. NULL keys cannot satisfy EqualTo.
      case f @ Filter(cond, agg: Aggregate) if cond.exists(_.isInstanceOf[Or]) &&
          cond.deterministic && !cond.throwable && !SubqueryExpression.hasSubquery(cond) &&
          agg.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
          agg.aggregateExpressions.forall(simple) =>
        val keys = agg.groupingExpressions.collect {
          case a: Attribute if agg.outputSet.contains(a) && isIntegralOrDateType(a.dataType) => a
        }
        keys.iterator.flatMap(Predicates.domain(cond, _)).nextOption().map { domain =>
          f.copy(child = agg.copy(child = restrict(agg.child, domain)))
        }.getOrElse(f)

      case f @ Filter(cond, agg: Aggregate) if agg.groupingExpressions.nonEmpty &&
          agg.groupingExpressions.forall(e => e.isInstanceOf[Attribute] &&
            isIntegralOrDateType(e.dataType)) &&
          cond.deterministic && !cond.throwable && !SubqueryExpression.hasSubquery(cond) =>
        pushExtrema(cond, agg).getOrElse {
          if (rejectsEmpty(cond, agg)) f.copy(child = restrictContributors(agg)) else f
        }
    }
  }

  def applySafeSubplanMerging(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.ScalarSubquery
    import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, LogicalPlan}
    import org.apache.spark.sql.catalyst.trees.TreePattern.{CTE, PLAN_EXPRESSION}
    import org.apache.spark.sql.execution.adaptive.LogicalQueryStage
    import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
    import org.apache.spark.sql.internal.SQLConf

    if (!plan.containsPattern(PLAN_EXPRESSION) &&
        plan.exists(_.isInstanceOf[LogicalQueryStage]) &&
        !plan.exists(_.isInstanceOf[LogicalRelation])) {
      return plan
    }

    val folded =
      if (plan.resolved && !plan.isStreaming && plan.containsPattern(PLAN_EXPRESSION)) {
        foldSelfMembership(plan)
      } else {
        plan
      }
    val semiPlan = optimizeSmallDomainSemiJoins(
      if (folded.resolved && !folded.isStreaming) {
        val combined = combineMembershipSums(filterProbeBeforeOuterJoin(folded))
        if (combined.containsPattern(PLAN_EXPRESSION) && new RapidsConf(SQLConf.get).isSqlEnabled) {
          pruneRedundantMembership(combineExistenceTests(combined))
        } else {
          combined
        }
      } else folded)
    val basePlan = if (semiPlan.resolved && !semiPlan.isStreaming) {
      val constrained = constrainFactPairs(projectRollupMeasure(semiPlan))
      if (new RapidsConf(SQLConf.get).isSqlEnabled) {
        val pruned = pruneJoinInputs(FoldRankJoins(constrained))
        val restricted = FoldCorrelatedThresholdWindow(
          restrictGroupedSummary(pruneImpliedLookupBounds(pruned)))
        val shared = foldGroupedSelfJoinThresholds(
          shareGroupedInputs(mergeDisjointScans(restricted)))
        // Try scan sharing before combining shuffles across distinct sources.
        val fused = FuseScalarAggregates(
          deferWideLookup(preAggregateLeftOuterJoinCounts(simplifyUnmatchedRows(shared))))
        val merged = com.nvidia.spark.rapids.ReassociateCoKeyedThreeWayInnerJoinRule(
          pruneAggregateKeys(groupUnionSums(fused)))
        if (SQLConf.get.getConfString("spark.cudf.sql.optimizer.integralAccumulation.enabled",
            "false").toBoolean && new RapidsConf(SQLConf.get).isFloatAggEnabled) {
          IntegralAccumulation(merged)
        } else {
          merged
        }
      } else {
        constrained
      }
    } else {
      semiPlan
    }
    if (basePlan.isStreaming || !basePlan.resolved || basePlan.containsPattern(CTE)) {
      basePlan
    } else {
      val MIN_MERGE_SCAN_BYTES = 64L * 1024L * 1024L
      val rootCounts = mutable.HashMap.empty[String, Int]
      var hasUnresolvedSub = false

      def scanPlan(lp: LogicalPlan): Unit = {
        if (!lp.resolved) {
          hasUnresolvedSub = true
        } else {
          lp match {
            case agg: Aggregate
                if agg.groupingExpressions.isEmpty &&
                   !agg.child.containsPattern(PLAN_EXPRESSION) =>
              val roots = mutable.HashSet.empty[String]
              agg.child.foreach {
                case lr: LogicalRelation =>
                  lr.relation match {
                    case fs: HadoopFsRelation
                        if fs.location.sizeInBytes >= MIN_MERGE_SCAN_BYTES =>
                      val key = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
                      if (key.nonEmpty) roots += key
                    case _ =>
                  }
                case _ =>
              }
              roots.foreach(k => rootCounts.put(k, rootCounts.getOrElse(k, 0) + 1))
            case _ =>
              lp.children.foreach(scanPlan)
              if (lp.containsPattern(PLAN_EXPRESSION)) {
                lp.expressions.foreach { expr =>
                  expr.foreach {
                    case sc: ScalarSubquery => scanPlan(sc.plan)
                    case sub: org.apache.spark.sql.catalyst.expressions.SubqueryExpression =>
                      if (!sub.plan.resolved) hasUnresolvedSub = true
                    case _ =>
                  }
                }
              }
          }
        }
      }

      scanPlan(basePlan)
      if (hasUnresolvedSub || !rootCounts.values.exists(_ >= 2)) {
        basePlan
      } else {
        val conf = SQLConf.get
        val prevSym = conf.getConf(SQLConf.MERGE_SUBPLANS_SYMMETRIC_FILTER_PROPAGATION_ENABLED)
        val prevJoin = conf.getConf(SQLConf.MERGE_SUBPLANS_FILTER_PROPAGATION_THROUGH_JOIN_ENABLED)
        try {
          conf.setConf(SQLConf.MERGE_SUBPLANS_SYMMETRIC_FILTER_PROPAGATION_ENABLED, true)
          conf.setConf(SQLConf.MERGE_SUBPLANS_FILTER_PROPAGATION_THROUGH_JOIN_ENABLED, true)
          collapseScalarProducts(
            org.apache.spark.sql.execution.planmerging.MergeSubplans(basePlan))
        } finally {
          conf.setConf(SQLConf.MERGE_SUBPLANS_SYMMETRIC_FILTER_PROPAGATION_ENABLED, prevSym)
          conf.setConf(SQLConf.MERGE_SUBPLANS_FILTER_PROPAGATION_THROUGH_JOIN_ENABLED, prevJoin)
        }
      }
    }
  }

  private def elideRedundantCteRebalance(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.plans.physical.RoundRobinPartitioning
    import org.apache.spark.sql.execution.adaptive.{AQEShuffleReadExec, ShuffleQueryStageExec}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    def completedShuffleSubtree(node: SparkPlan): Boolean = node match {
      case q: ShuffleQueryStageExec => q.isMaterialized
      case b: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec => b.isMaterialized
      case ReusedExchangeExec(_, _: BroadcastExchangeLike) => true
      case r: AQEShuffleReadExec => completedShuffleSubtree(r.child)
      case p: ProjectExec =>
        p.projectList.forall(_.deterministic) && p.subqueries.isEmpty &&
          completedShuffleSubtree(p.child)
      case f: FilterExec =>
        f.condition.deterministic && f.subqueries.isEmpty &&
          completedShuffleSubtree(f.child)
      case s: SortExec if !s.global =>
        s.sortOrder.forall(_.deterministic) && completedShuffleSubtree(s.child)
      case a: HashAggregateExec =>
        !a.isStreaming && a.expressions.forall(_.deterministic) && a.subqueries.isEmpty &&
          completedShuffleSubtree(a.child)
      case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec =>
        bhj.expressions.forall(_.deterministic) && bhj.subqueries.isEmpty &&
          completedShuffleSubtree(bhj.left) && completedShuffleSubtree(bhj.right)
      case sj: org.apache.spark.sql.execution.joins.ShuffledJoin =>
        sj.expressions.forall(_.deterministic) && sj.subqueries.isEmpty &&
          completedShuffleSubtree(sj.left) && completedShuffleSubtree(sj.right)
      case _ => false
    }

    def directInnerShuffle(node: SparkPlan): Option[ShuffleExchangeExec] = node match {
      case s: ShuffleExchangeExec if s.outputPartitioning.numPartitions > 1 => Some(s)
      case _: FileSourceScanExec | _: BroadcastExchangeLike => None
      case other if other.children.size == 1 => directInnerShuffle(other.children.head)
      case _ => None
    }

    plan.transformUp {
      case ex: ShuffleExchangeExec
          if ex.outputPartitioning.isInstanceOf[RoundRobinPartitioning] &&
             ex.shuffleOrigin == REBALANCE_PARTITIONS_BY_NONE &&
             !ex.output.exists(a =>
               a.dataType == org.apache.spark.sql.types.DoubleType ||
                 a.dataType == org.apache.spark.sql.types.FloatType) =>
        directInnerShuffle(ex.child) match {
          case Some(innerEx) =>
            val tag = EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE
            innerEx.logicalLink
              .orElse(innerEx.child.collectFirst {
                case p if p.logicalLink.isDefined => p.logicalLink.get
              })
              .foreach { lp =>
                lp.setTagValue(tag, true)
                if (innerEx.logicalLink.isEmpty) innerEx.setLogicalLink(lp)
              }
            ex.child
          // Replanning can restore the CTE rebalance after its underlying
          // shuffle was already materialized. Keep that durable owner.
          case None if ex.logicalLink.exists(_.getTagValue(
              EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true)) &&
              ex.child.exists(_.isInstanceOf[ShuffleQueryStageExec]) &&
              completedShuffleSubtree(ex.child) =>
            ex.child
          case None =>
            ex
        }
    }
  }

  private val execReuseCanonCache =
    new java.util.LinkedHashMap[String, Set[SparkPlan]](16, 0.75f, true) {
      override def removeEldestEntry(
          eldest: java.util.Map.Entry[String, Set[SparkPlan]]): Boolean = size() > 8
    }

  // A large scan without a selective predicate can fill the streaming queue
  // before its consumers are scheduled. Use regular shuffle blocks for these scans.
  private[sql] def largeScanSource(node: SparkPlan, budget: Long): Boolean = node match {
    case a: org.apache.spark.sql.execution.aggregate.HashAggregateExec
        if a.groupingExpressions.nonEmpty && a.aggregateExpressions.exists(_.mode ==
          org.apache.spark.sql.catalyst.expressions.aggregate.Complete) =>
      largeScanSource(a.child, budget)
    case ProjectExec(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
      largeScanSource(child, budget)
    case FilterExec(cond, child) if countSelectiveConjuncts(cond) == 0 =>
      largeScanSource(child, budget)
    case scan: FileSourceScanExec =>
      estimatedPlanBytes(scan) > budget
    case _ => false
  }

  // A composite anti join and a subsequent group can share a partition key.
  // Hash both join inputs on that key, keeping the complete join and grouping
  // expressions. Validate all sibling distributions together before committing.
  private[sql] def alignAntiJoinGroups(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial}
    import org.apache.spark.sql.catalyst.plans.LeftAnti
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}

    def narrow(node: SparkPlan, keys: Seq[Expression], index: Int,
        width: Int): Option[SparkPlan] = node match {
      case sort: SortExec if !sort.global =>
        narrow(sort.child, keys, index, width).map(s => sort.withNewChildren(Seq(s)))
      case s @ ShuffleExchangeExec(h: HashPartitioning, _, ENSURE_REQUIREMENTS, None, _)
          if h.expressions == keys && h.numPartitions == width =>
        val next = s.copy(outputPartitioning = h.copy(expressions = Seq(keys(index))))
        next.copyTagsFrom(s)
        next.copyPipelinedTransportStateFrom(s)
        Some(next)
      case _ => None
    }

    def align(p: HashAggregateExec, width: Int): Option[SparkPlan] = {
      val child = p.child match {
        case ProjectExec(cols, input) if cols.forall(_.isInstanceOf[Attribute]) => input
        case input => input
      }
      child match {
        case j: SortMergeJoinExec if j.joinType == LeftAnti && j.condition.isEmpty &&
            !j.isSkewJoin && j.leftKeys.size == 2 && j.leftKeys.forall {
              case a: Attribute => a.dataType == LongType || a.dataType == IntegerType
              case _ => false
            } =>
          val common = j.leftKeys.indices.filter(i =>
            p.groupingExpressions.exists(_.semanticEquals(j.leftKeys(i))))
          for {
            index <- common.headOption if common.size == 1
            left <- narrow(j.left, j.leftKeys, index, width)
            right <- narrow(j.right, j.rightKeys, index, width)
          } yield {
            val join = j.withNewChildren(Seq(left, right))
            val input = if (child eq p.child) join else p.child.withNewChildren(Seq(join))
            p.withNewChildren(Seq(input))
          }
        case _ => None
      }
    }

    def visit(node: SparkPlan): SparkPlan = node match {
      case f: HashAggregateExec if !f.isStreaming &&
          f.aggregateExpressions.forall(_.mode == Final) => f.child match {
        case ShuffleExchangeExec(h: HashPartitioning, p: HashAggregateExec,
            ENSURE_REQUIREMENTS, None, _) if !p.isStreaming && h.numPartitions > 1 &&
            h.expressions == p.groupingExpressions && h.expressions == f.groupingExpressions &&
            p.groupingExpressions.size > 1 && p.aggregateExpressions.forall(_.mode == Partial) =>
          align(p, h.numPartitions).map(a => f.withNewChildren(Seq(a))).getOrElse(f)
        case _ => f
      }
      case _: FilterExec | _: ProjectExec | _: ShuffledHashJoinExec | _: SortMergeJoinExec |
          _: SortExec if node.expressions.forall(_.deterministic) => node.mapChildren(visit)
      case _ => node
    }

    plan match {
      case top: TakeOrderedAndProjectExec if top.subqueriesAll.isEmpty =>
        val next = top.mapChildren(visit)
        if ((next ne top) && ValidateRequirements.validate(next)) next else top
      case _ => plan
    }
  }

  // Grouping, extrema and bitwise OR/AND ignore duplicate matches. Discard repeated
  // narrow probe tuples locally before the exchange, while AQE can still see
  // the scan or union and its consumer together. Keep the global reduction for
  // keys that occur in more than one partition or match multiple dimension rows.
  private[sql] def compactJoinInputs(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Add, AttributeMap, BinaryComparison, CaseWhen, Coalesce, EvalMode, If, IsNull, Multiply, Not, Subtract}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateFunction, BitAndAgg, Max, Min, Partial}
    import org.apache.spark.sql.catalyst.plans.{FullOuter, JoinType, LeftExistence, LeftOuter, RightOuter}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}

    // Spark implements null-safe equality with a defaulted key and a null flag.
    // Group the original tuple so null stays distinct from the default value.
    def simpleJoinKey(e: Expression): Boolean = e match {
      case _: Attribute | Coalesce(Seq(_: Attribute, _: Literal)) | IsNull(_: Attribute) => true
      case _ => false
    }

    def scan(child: SparkPlan): Boolean = child match {
      case _: FileSourceScanExec | FilterExec(_, _: FileSourceScanExec) => true
      case _ => false
    }

    def eligible(child: SparkPlan, partitioning: HashPartitioning,
        membership: Boolean, summarizing: Boolean = false): Boolean = {
      val keys = child.output
      if (keys.isEmpty || keys.size != child.outputSet.size ||
          !keys.forall(a => isIntegralOrDateType(a.dataType))) {
        false
      } else {
        child match {
          case _: UnionExec => true
          // For an inner join under a duplicate-insensitive aggregate, a key-only
          // input acts as a membership test. Avoid grouping payload columns that
          // could make nearly every row distinct. Keep composite keys together.
          case _ if keys.size > 2 && !summarizing => false
          case _ if !membership && !child.outputSet.subsetOf(partitioning.references) => false
          case ProjectExec(columns, input) =>
            scan(input) && columns.forall {
              case _: Attribute | Alias(_: Attribute, _) => true
              case _ => false
            }
          case _ => scan(child)
        }
      }
    }

    def compact(input: SparkPlan, membership: Boolean): SparkPlan = input match {
      case sort: SortExec if !sort.global => sort.mapChildren(compact(_, membership))
      case s @ ShuffleExchangeExec(h: HashPartitioning, child,
          ENSURE_REQUIREMENTS, None, _) if h.expressions.forall(simpleJoinKey) &&
          eligible(child, h, membership) =>
        val keys = child.output
        val local = HashAggregateExec(None, false, None, keys, Nil, Nil, 0, keys, child)
        s.withNewChildren(Seq(local))
      case other => other
    }

    def reduce(plan: SparkPlan, keys: Seq[Expression],
        summaries: Seq[(Attribute, Seq[AggregateFunction])],
        grouping: AttributeSet = AttributeSet.empty,
        nullKeys: AttributeSet = AttributeSet.empty): SparkPlan = plan match {
      case sort: SortExec if !sort.global =>
        sort.mapChildren(reduce(_, keys, summaries, grouping, nullKeys))
      case s @ ShuffleExchangeExec(h: HashPartitioning, child, ENSURE_REQUIREMENTS, None, _)
          if keys.nonEmpty && keys.forall(simpleJoinKey) && h.expressions == keys &&
            (child.outputSet -- h.references -- grouping) == AttributeSet(summaries.map(_._1)) &&
            eligible(child, h, membership = true, summarizing = true) =>
        // Rows may share a join partner but contribute to different result groups.
        // Preserve both sets of keys, once each and in the input's attribute order.
        val retained = h.references ++ grouping
        // SUM(x + y) skips the whole row if either operand is null. Group by
        // nullness so independent subtotals always cover the same contributing rows.
        val flags = child.output.collect {
          case a if a.nullable && nullKeys.contains(a) => Alias(IsNull(a), "is_null")()
        }
        val source = if (flags.isEmpty) child else ProjectExec(child.output ++ flags, child)
        val localKeys = child.output.filter(retained.contains) ++ flags.map(_.toAttribute)
        val functions = summaries.flatMap(_._2)
        val buffer = functions.flatMap(_.aggBufferAttributes)
        val local = HashAggregateExec(None, false, None, localKeys,
          functions.map(_.toAggregateExpression().copy(mode = Partial)), buffer, 0,
          localKeys ++ buffer, source)
        val columns = AttributeMap(summaries.map { case (v, fs) =>
          v -> fs.flatMap(_.aggBufferAttributes)
        })
        val rows = if (buffer.size == summaries.size) {
          ProjectExec(child.output.map { a =>
            columns.get(a).map(b => Alias(b.head, a.name)(exprId = a.exprId)).getOrElse(a)
          }, local)
        } else {
          // Pair bounds by position. Repeat singleton extrema, but contribute each
          // subtotal only once. Padding a nullable sum with zero would turn an
          // all-null group into zero. Keep non-nullable columns non-null.
          val totals = AttributeSet(summaries.collect { case (v, Seq(_: Sum)) => v })
          val projections = Seq(0, 1).map { i =>
            child.output.map { a =>
              if (i == 1 && totals.contains(a)) {
                if (a.nullable) Literal.create(null, LongType) else Literal(0L)
              } else {
                columns.get(a).map(b => b.lift(i).getOrElse(b.head)).getOrElse(a)
              }
            }
          }
          ExpandExec(projections, child.output, local)
        }
        s.withNewChildren(Seq(rows))
      case other => other
    }

    // For each probe, a match with a smaller build value also implies a match
    // with the maximum (and conversely for a lower bound). One extreme per
    // key per partition suffices. An all-null group still cannot match.
    def compactBuild(input: SparkPlan, keys: Seq[Expression],
        condition: Option[Expression]): SparkPlan = {
      type Bounds = (Attribute, Seq[AggregateFunction])
      def bound(smaller: Attribute, larger: Attribute): Option[Bounds] = {
        if (input.outputSet.contains(smaller) && !input.outputSet.contains(larger)) {
          Some((smaller, Seq(Min(smaller))))
        } else if (input.outputSet.contains(larger) && !input.outputSet.contains(smaller)) {
          Some((larger, Seq(Max(larger))))
        } else {
          None
        }
      }

      condition match {
        case None => compact(input, membership = true)
        case Some(test) =>
          val limit = test match {
            case LessThan(a: Attribute, b: Attribute) => bound(a, b)
            case LessThanOrEqual(a: Attribute, b: Attribute) => bound(a, b)
            case GreaterThan(a: Attribute, b: Attribute) => bound(b, a)
            case GreaterThanOrEqual(a: Attribute, b: Attribute) => bound(b, a)
            // A non-null probe differs from some value iff it differs from at
            // least one endpoint. Emit both under the original build attribute
            // so the join still applies SQL null semantics to the comparison.
            case Not(EqualTo(a: Attribute, b: Attribute)) =>
              bound(a, b).map { case (v, _) => (v, Seq(Min(v), Max(v))) }
            case _ => None
          }
          limit.map { case (value, extrema) => reduce(input, keys, Seq(value -> extrema)) }
            .getOrElse(input)
      }
    }

    // Keep conditional evaluation above the join. Each arm can reuse the same
    // subtotal, provided the choice of arm is fixed for every row it represents.
    def branchValues(e: Expression): Seq[Expression] = e match {
      case If(_, yes, no) => Seq(yes, no)
      case CaseWhen(branches, otherwise) =>
        branches.map(_._2) ++ otherwise
      case _ => Seq(e)
    }

    // Legacy BIGINT addition wraps, so regrouping cannot change overflow behavior.
    // ANSI and TRY sums can observe intermediate overflow.
    def longArithmetic(e: Expression): Boolean = e match {
      case _: Attribute | _: Literal => e.dataType == LongType
      case _: If | _: CaseWhen => branchValues(e).forall(longArithmetic)
      case c: Coalesce => c.children.forall(longArithmetic)
      case a: Add => a.evalContext.evalMode == EvalMode.LEGACY && a.children.forall(longArithmetic)
      case s: Subtract =>
        s.evalContext.evalMode == EvalMode.LEGACY && s.children.forall(longArithmetic)
      case m: Multiply =>
        m.evalContext.evalMode == EvalMode.LEGACY && m.children.forall(longArithmetic)
      case _ => false
    }

    // Check linearity in this input's payload without expanding products of sums.
    // For each matched row on the other side, a factor involving only that row
    // and local grouping keys is fixed. Both factors must never vary together.
    def distributes(e: Expression, payload: AttributeSet): Boolean = e match {
      case a: Attribute => payload.contains(a)
      case Literal(null | 0L, _) => true
      case _: If | _: CaseWhen => branchValues(e).forall(distributes(_, payload))
      case _: Add | _: Subtract | _: Coalesce => e.children.forall(distributes(_, payload))
      case m: Multiply =>
        (m.left.references.intersect(payload).isEmpty && distributes(m.right, payload)) ||
          (m.right.references.intersect(payload).isEmpty && distributes(m.left, payload))
      case _ => false
    }

    def partialLongSum(e: AggregateExpression): Boolean = e.aggregateFunction match {
      case s: Sum if e.mode == Partial && !e.isDistinct &&
          s.evalContext.evalMode == EvalMode.LEGACY =>
        s.child.deterministic && longArithmetic(s.child)
      case _ => false
    }

    // Retain the operands of residual comparisons as local grouping keys. Rows
    // in a group then match exactly the same partners, including when a null
    // operand causes an outer join to emit an unmatched group.
    def safeComparison(e: Expression): Boolean = e match {
      case And(l, r) => safeComparison(l) && safeComparison(r)
      case c: BinaryComparison => c.children.forall(_.isInstanceOf[Attribute])
      case _ => false
    }

    def canSummarize(kind: JoinType, condition: Option[Expression]): Boolean = kind match {
      case Inner | LeftOuter | RightOuter | FullOuter => condition.forall(safeComparison)
      case _ => false
    }

    def rewrite(child: SparkPlan, agg: HashAggregateExec): SparkPlan = {
      val sums = agg.aggregateExpressions.filter(partialLongSum).map { e =>
        e.aggregateFunction.children.head
      }
      // Retain the operands of FILTER, IF and CASE predicates. This
      // lets a condition compare columns from both sides without evaluating it
      // before an outer join has introduced nulls.
      // Include predicates inside arithmetic and nested branches as well.
      val branchKeys = sums.flatMap(_.collect {
        case If(test, _, _) => Seq(test)
        case CaseWhen(branches, _) => branches.map(_._1)
      }.flatten)
      val filterKeys = AttributeSet(agg.aggregateExpressions.flatMap(_.filter) ++ branchKeys)
      def summarize(input: SparkPlan, keys: Seq[Expression],
          condition: Option[Expression]): SparkPlan = {
        val grouping = AttributeSet(agg.groupingExpressions) ++ filterKeys ++
          condition.map(_.references).getOrElse(AttributeSet.empty)
        val payload = input.outputSet -- AttributeSet(keys) -- grouping
        // The final functions must tolerate every value emitted for their column.
        // Both extrema survive MIN/MAX, and AND/OR absorb each other's result.
        // Mixing families on the same column could introduce a new extreme.
        val summaries = input.output.filter(payload.contains).flatMap { v =>
          // Different filters can share one subtotal or bound per local group.
          val local = agg.aggregateExpressions.map(_.aggregateFunction)
            .filter(_.references.contains(v)).distinctBy(_.getClass)
          if (local.isEmpty) {
            None
          } else if (local.forall(f => f.isInstanceOf[Min] || f.isInstanceOf[Max])) {
            Some(v -> local.map {
              case _: Min => Min(v)
              case _ => Max(v)
            })
          } else if (local.forall(f => f.isInstanceOf[BitAndAgg] || f.isInstanceOf[BitOrAgg])) {
            Some(v -> local.map {
              case _: BitAndAgg => BitAndAgg(v)
              case _ => BitOrAgg(v)
            })
          } else {
            local match {
              case Seq(s: Sum) => Some(v -> Seq(s.copy(child = v)))
              case _ => None
            }
          }
        }
        val arms = sums.flatMap(branchValues)
        val reduced = if (summaries.nonEmpty && summaries.size == payload.size &&
            arms.forall(distributes(_, payload))) {
          // COALESCE chooses a value by nullness. Keep that choice constant
          // within each subtotal, including when a fallback uses another column.
          val combined = arms.flatMap { arm =>
            val inputs = arm.references.intersect(payload)
            if (inputs.size > 1 || arm.exists(_.isInstanceOf[Coalesce])) Some(inputs) else None
          }
          reduce(input, keys, summaries, grouping, combined.foldLeft(AttributeSet.empty)(_ ++ _))
        } else {
          input
        }
        // Wider unions may discard duplicate tuples only without sums.
        if (sums.isEmpty && reduced.fastEquals(input)) compact(input, membership = false)
        else reduced
      }

      child match {
        case p: ProjectExec if p.projectList.forall(_.isInstanceOf[Attribute]) =>
          p.mapChildren(rewrite(_, agg))
        case j: SortMergeJoinExec if canSummarize(j.joinType, j.condition) &&
            !j.isSkewJoin && (j.leftKeys ++ j.rightKeys).forall(simpleJoinKey) =>
          j.copy(left = summarize(j.left, j.leftKeys, j.condition),
            right = summarize(j.right, j.rightKeys, j.condition))
        case j: ShuffledHashJoinExec if canSummarize(j.joinType, j.condition) &&
            !j.isSkewJoin && (j.leftKeys ++ j.rightKeys).forall(simpleJoinKey) =>
          j.copy(left = summarize(j.left, j.leftKeys, j.condition),
            right = summarize(j.right, j.rightKeys, j.condition))
        case other => other
      }
    }

    def ignoresDuplicates(e: AggregateExpression): Boolean = {
      e.mode == Partial && !e.isDistinct &&
        e.aggregateFunction.children.forall(_.isInstanceOf[Attribute]) &&
        (e.aggregateFunction match {
          case _: BitOrAgg | _: BitAndAgg => true
          // Avoid ties with different representations, such as signed zeros.
          case f @ (_: Min | _: Max) => isIntegralOrDateType(f.dataType)
          case _ => false
        })
    }

    plan.transformUp {
      // Semi, anti and projected EXISTS joins observe only right-side membership.
      // Preserve every left row, including those that receive a false marker.
      case j: SortMergeJoinExec if LeftExistence.unapply(j.joinType).isDefined &&
          !j.isSkewJoin && j.rightKeys.forall(simpleJoinKey) =>
        j.copy(right = compactBuild(j.right, j.rightKeys, j.condition))
      case j: ShuffledHashJoinExec if LeftExistence.unapply(j.joinType).isDefined &&
          !j.isSkewJoin && j.rightKeys.forall(simpleJoinKey) =>
        j.copy(right = compactBuild(j.right, j.rightKeys, j.condition))
      case a: HashAggregateExec if !a.isStreaming &&
          (a.groupingExpressions.nonEmpty || a.aggregateExpressions.nonEmpty) &&
          a.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
          a.aggregateExpressions.forall(e => e.filter.forall(_.deterministic) &&
            (ignoresDuplicates(e) || partialLongSum(e))) =>
        a.mapChildren(rewrite(_, a))
    }
  }

  /**
   * CPU `JoinSelection` plans large joins as `SortMergeJoinExec(SortExec(Exchange), ...)`.
   * Because `AQEEnablePipelinedShuffle` runs on the CPU plan before `GpuOverrides` replaces
   * `SortMergeJoinExec` with `GpuShuffledSymmetricHashJoin` and removes both `SortExec`s, those
   * transient CPU `SortExec` nodes artificially block multi-stage pipelined shuffle across
   * multi-join spines. Rewriting symmetric-eligible `SortMergeJoinExec`s to `ShuffledHashJoinExec`
   * ahead of `AQEEnablePipelinedShuffle` exposes the true hash-join pipeline to
   * `collectDemotedKeysInTree` and `StreamingStageGroupPlanning` while preserving `logicalLink`.
   */
  private def stripTransientSortMergeJoinSortsForPipelining(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
    import org.apache.spark.sql.catalyst.plans.{FullOuter, Inner, LeftAnti, LeftOuter, LeftSemi,
      RightOuter}
    import org.apache.spark.sql.execution.SortExec
    import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}

    val rConf = new RapidsConf(plan.conf)
    if (!StreamingStageGroup.enabled(plan.conf) ||
        !rConf.isSqlEnabled ||
        !rConf.isSqlExecuteOnGPU ||
        !rConf.enableReplaceSortMergeJoin ||
        !rConf.useShuffledSymmetricHashJoin) {
      plan
    } else {
      val maxWideStreamBuildBytes = BigInt(24L * 1024L * 1024L * 1024L)
      val maxNarrowStreamBuildBytes = BigInt(4L * 1024L * 1024L * 1024L)
      def materializedShuffleBytes(node: SparkPlan): Option[BigInt] = node match {
        case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
          if (sqs.isMaterialized) {
            val sz = sqs.getRuntimeStatistics.sizeInBytes
            if (sz >= 0 && sz < MAX_REASONABLE_SCAN_BYTES) Some(sz) else None
          } else {
            None
          }
        case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
          if (bqs.isMaterialized) Some(BigInt(0)) else None
        case ReusedExchangeExec(_, child) =>
          materializedShuffleBytes(child)
        case _: Exchange =>
          None
        case leaf if leaf.children.isEmpty =>
          None
        case other =>
          var sum = BigInt(0)
          var ok = true
          val it = other.children.iterator
          while (ok && it.hasNext) {
            materializedShuffleBytes(it.next()) match {
              case Some(b) => sum += b
              case None => ok = false
            }
          }
          if (ok) Some(sum) else None
      }
      def hasMaterializedStageOnly(node: SparkPlan): Boolean = {
        val cap = if (node.outputPartitioning.numPartitions >= 16) {
          maxWideStreamBuildBytes
        } else {
          maxNarrowStreamBuildBytes
        }
        materializedShuffleBytes(node).exists(_ <= cap)
      }

      def chooseSymmetricBuildSide(lChild: SparkPlan, rChild: SparkPlan) = {
        val lMat = hasMaterializedStageOnly(lChild)
        val rMat = hasMaterializedStageOnly(rChild)
        if (lMat && !rMat) {
          BuildLeft
        } else if (rMat && !lMat) {
          BuildRight
        } else if (estimatedPlanBytes(rChild) <= estimatedPlanBytes(lChild)) {
          BuildRight
        } else {
          BuildLeft
        }
      }

      plan.transformUp {
        case smj @ SortMergeJoinExec(
            lk, rk,
            jType @ (Inner | LeftOuter | RightOuter),
            cond,
            SortExec(_, false, lChild, _),
            SortExec(_, false, rChild, _),
            false)
            if lk.nonEmpty &&
               lChild.outputPartitioning.numPartitions <= 64 &&
               rChild.outputPartitioning.numPartitions <= 64 &&
               com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec
                 .useSizedJoin(rConf, jType, lk, rk) =>
          val bSide = jType match {
            case LeftOuter => BuildRight
            case RightOuter => BuildLeft
            case _ => chooseSymmetricBuildSide(lChild, rChild)
          }
          val _ = FullOuter
          val shj = ShuffledHashJoinExec(lk, rk, jType, bSide, cond, lChild, rChild, false)
          shj.copyTagsFrom(smj)
          shj
        case smj @ SortMergeJoinExec(
            lk, rk,
            jType @ (LeftSemi | LeftAnti),
            cond,
            SortExec(_, false, lChild, _),
            SortExec(_, false, rChild, _),
            false)
            if lk.nonEmpty &&
               lChild.outputPartitioning.numPartitions <= 64 &&
               rChild.outputPartitioning.numPartitions <= 64 =>
          val shj = ShuffledHashJoinExec(lk, rk, jType, BuildRight, cond, lChild, rChild, false)
          shj.copyTagsFrom(smj)
          shj
        case shj @ ShuffledHashJoinExec(
            lk, rk, jType @ (Inner | LeftOuter | RightOuter | LeftSemi | LeftAnti),
            curBuild, _, lChild, rChild, false)
            if lk.nonEmpty &&
               lChild.outputPartitioning.numPartitions <= 64 &&
               rChild.outputPartitioning.numPartitions <= 64 &&
               (jType == LeftSemi || jType == LeftAnti ||
                 com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec
                   .useSizedJoin(rConf, jType, lk, rk)) =>
          val lMat = hasMaterializedStageOnly(lChild)
          val rMat = hasMaterializedStageOnly(rChild)
          val wantBuild = jType match {
            case Inner =>
              if (lMat && !rMat) BuildLeft
              else if (rMat && !lMat) BuildRight
              else curBuild
            case LeftOuter | LeftSemi | LeftAnti =>
              if (rMat && !lMat) BuildRight else curBuild
            case RightOuter =>
              if (lMat && !rMat) BuildLeft else curBuild
            case _ =>
              curBuild
          }
          if (wantBuild == curBuild) {
            shj
          } else {
            val reoriented = shj.copy(buildSide = wantBuild)
            reoriented.copyTagsFrom(shj)
            reoriented
          }
      }
    }
  }

  private def collapseSmallBloomFilterSubqueries(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{BloomFilterAggregate, Final, Partial}
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.CoalesceExec
    import org.apache.spark.sql.execution.aggregate.ObjectHashAggregateExec

    val maxBloomRows = BigInt(2000000L)
    val maxNarrowBloomRows = BigInt(12000000L)
    val maxBloomRawBytes = 32L * 1024L * 1024L
    def isSmallBloomScan(fs: FileSourceScanExec): Boolean = {
      val rowCap = if (fs.requiredSchema.length <= 2) maxNarrowBloomRows else maxBloomRows
      fs.relation.fileFormat.isInstanceOf[ParquetFileFormat] &&
        fs.relation.partitionSchema.isEmpty &&
        (fs.relation.location.sizeInBytes <= maxBloomRawBytes ||
          com.nvidia.spark.rapids.ParquetFooterStatsRule
            .lookupParquetRowCount(fs.relation).exists(_ <= rowCap))
    }
    def canCoalesceBloomChild(p: SparkPlan): Boolean = {
      val leaves = p.collectLeaves()
      leaves.nonEmpty && !p.exists {
        case _: ShuffleExchangeLike |
             _: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec |
             _: org.apache.spark.sql.execution.joins.ShuffledJoin => true
        case _ => false
      } && leaves.forall {
        case fs: FileSourceScanExec => isSmallBloomScan(fs)
        case _: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec |
             _: BroadcastExchangeLike => true
        case _ => false
      }
    }
    plan match {
      case aggFinal: ObjectHashAggregateExec
          if !aggFinal.isStreaming &&
             aggFinal.groupingExpressions.isEmpty &&
             aggFinal.aggregateExpressions.nonEmpty &&
             aggFinal.aggregateExpressions.forall(ae =>
               ae.mode == Final && ae.filter.isEmpty && !ae.isDistinct &&
                 ae.aggregateFunction.isInstanceOf[BloomFilterAggregate]) =>
        aggFinal.child match {
          case ShuffleExchangeExec(
              SinglePartition, aggPart: ObjectHashAggregateExec, ENSURE_REQUIREMENTS, None, _)
              if !aggPart.isStreaming &&
                 aggPart.groupingExpressions.isEmpty &&
                 aggPart.aggregateExpressions.length == aggFinal.aggregateExpressions.length &&
                 aggPart.aggregateExpressions.forall(ae =>
                   ae.mode == Partial && ae.filter.isEmpty && !ae.isDistinct &&
                     ae.aggregateFunction.isInstanceOf[BloomFilterAggregate]) &&
                 canCoalesceBloomChild(aggPart.child) =>
            val clonedChild = aggPart.child.clone()
            clonedChild.foreach {
              case scan: FileSourceScanExec =>
                scan.setTagValue(
                  org.apache.spark.sql.rapids.GpuFileSourceScanExec.singleTaskBroadcast, ())
              case _ =>
            }
            val coal = CoalesceExec(1, clonedChild)
            val newPart = aggPart.withNewChildren(Seq(coal))
            newPart.copyTagsFrom(aggPart)
            val cand = aggFinal.withNewChildren(Seq(newPart))
            cand.copyTagsFrom(aggFinal)
            if (ValidateRequirements.validate(cand)) cand else plan
          case _ => plan
        }
      case _ => plan
    }
  }

  def prepareAqeQueryStagePrep(plan: SparkPlan): SparkPlan = {
    val unwrappedCte = elideRedundantCteRebalance(plan)
    val flipped = flipLargeFactBuildBroadcastJoins(unwrappedCte)
    val elidedAgg = elideLinearHighArityPushedAggregates(flipped)
    val pruned = collapseSmallBloomFilterSubqueries(elideTinyScanBloomSubqueries(elidedAgg))
    val cleaned = if (RapidsConf.COMPACT_SCAN_RANGES.get(pruned.conf)) {
      pruned.transformUp {
        case f @ FilterExec(condition, scan: FileSourceScanExec)
            if scan.relation.fileFormat.isInstanceOf[ParquetFileFormat] =>
          compactScanRanges(condition) match {
            case Some((bounds, true)) => f.copy(condition = bounds)
            case Some((bounds, false)) => f.copy(child = FilterExec(bounds, scan))
            case None =>
              val compact = compactNumericRanges(condition)
              if (compact eq condition) f else f.copy(condition = compact)
          }
      }
    } else {
      pruned
    }
    val conf = cleaned.conf
    if (isUcxPipelinedEligible(cleaned, conf) &&
        org.apache.spark.SparkContext.getActive.exists(!_.isLocal)) {
      val groups = alignAntiJoinGroups(DisjointParquetAggregation(cleaned))
      val stripped = collapseSmallGlobalSortExchange(
        stripTransientSortMergeJoinSortsForPipelining(compactJoinInputs(groups)))
      val local = if (conf.coalesceShufflePartitionsEnabled &&
          conf.pipelinedShuffleFullPlanAQEEnabled) {
        coalesceLookupGroups(stripped)
      } else {
        stripped
      }
      val deduped = ReuseExchangeAndSubquery.reuseShufflesAndSubqueries(local)
      val mustMaterializeCanon = mutable.HashSet.empty[SparkPlan]
      val execIdOpt = org.apache.spark.SparkContext.getActive.flatMap(sc =>
        Option(sc.getLocalProperty(org.apache.spark.sql.execution.SQLExecution.EXECUTION_ID_KEY)))
      execIdOpt.foreach { eid =>
        execReuseCanonCache.synchronized {
          val prior = execReuseCanonCache.get(eid)
          if (prior != null) {
            mustMaterializeCanon ++= prior
          }
        }
      }

      val dedupScopes = deduped +: deduped.subqueriesAll
      // Fast hybrid scans can saturate the streaming queue. Keep other scans
      // pipelined so AQE can still drop a probe shuffle when it switches to broadcast.
      val hybridScan = RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.get(conf)
      val directByKey = mutable.HashMap.empty[Int, ShuffleExchangeExec]
      dedupScopes.foreach { scope =>
        scope.foreach {
          case s: ShuffleExchangeExec =>
            directByKey.put(s.pipelinedReuseKey, s)
            val budget = com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueueManager
              .DEFAULT_MAX_OUTPUT_BUFFER_BYTES
            if (hybridScan && s.outputPartitioning.numPartitions > 1 &&
                largeScanSource(s.child, budget)) {
              mustMaterializeCanon += s.canonicalized
            }
          case _ =>
        }
      }
      val allowCteInteriorStream = StreamingStageGroup.enabled(conf)
      def hasFloatingAggInSubtree(node: SparkPlan): Boolean = node.exists {
        case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
          agg.aggregateExpressions.exists { ae =>
            ae.aggregateFunction.dataType match {
              case org.apache.spark.sql.types.DoubleType |
                   org.apache.spark.sql.types.FloatType => true
              case _ => false
            }
          }
        case _ => false
      }
      def isDirectlyTaggableInTree(root: SparkPlan, targetCanon: SparkPlan): Boolean = {
        var taggable = false
        def check(
            node: SparkPlan,
            ancestors: List[org.apache.spark.sql.catalyst.plans.logical.LogicalPlan]): Unit = {
          val nextAnc = node.logicalLink match {
            case Some(lp) if !ancestors.exists(_ eq lp) => lp :: ancestors
            case _ => ancestors
          }
          node match {
            case s: ShuffleExchangeExec if s.canonicalized == targetCanon =>
              if (s.logicalLink.isDefined) {
                taggable = true
              } else {
                s.child.collectFirst {
                  case p if p.logicalLink.isDefined => p.logicalLink.get
                }.foreach { clp =>
                  if (!ancestors.exists(_ eq clp)) taggable = true
                }
              }
            case _ =>
          }
          if (!taggable) {
            node.children.foreach(check(_, nextAnc))
            node.subqueries.foreach(check(_, Nil))
          }
        }
        check(root, Nil)
        taggable
      }
      dedupScopes.foreach { scope =>
        scope.foreach {
          case ReusedExchangeExec(_, s: ShuffleExchangeExec)
              if s.outputPartitioning.numPartitions > 1 =>
            val target = directByKey.getOrElse(s.pipelinedReuseKey, s)
            val tCanon = target.canonicalized
            mustMaterializeCanon += tCanon
            if (!allowCteInteriorStream ||
                hasFloatingAggInSubtree(target) ||
                !isDirectlyTaggableInTree(local, tCanon)) {
              target.foreach {
                case inner: ShuffleExchangeExec if inner.outputPartitioning.numPartitions > 1 =>
                  mustMaterializeCanon += inner.canonicalized
                case _ =>
              }
            }
          case _ =>
        }
      }

      if (mustMaterializeCanon.nonEmpty) {
        val snap = mustMaterializeCanon.toSet
        execIdOpt.foreach { eid =>
          execReuseCanonCache.synchronized {
            execReuseCanonCache.put(eid, snap)
          }
        }
        tagExchangesForMaterialization(local, snap)
      }
      local
    } else {
      cleaned
    }
  }

  private val parquetColBoundsCache =
    new java.util.concurrent.ConcurrentHashMap[(String, String), Option[(Long, Long)]]()

  private def lookupParquetColLongBounds(
      fs: org.apache.spark.sql.execution.datasources.HadoopFsRelation,
      colName: String): Option[(Long, Long)] = {
    com.nvidia.spark.rapids.ParquetFooterStatsRule.lookupLongBounds(fs, colName).orElse {
      val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
      if (rootKey.isEmpty) {
        None
      } else {
        val cacheKey = (rootKey, colName)
        val cached = parquetColBoundsCache.get(cacheKey)
        if (cached != null) {
          cached
        } else {
          val computed = try {
            val allFiles = fs.location.inputFiles
            if (allFiles.isEmpty) {
              None
            } else {
              val sampleCount = math.min(8, allFiles.length)
              val step = allFiles.length.toDouble / sampleCount
              val hadoopConf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
              var lo = Long.MaxValue
              var hi = Long.MinValue
              var found = false
              var idx = 0
              while (idx < sampleCount) {
                val uri = allFiles(math.min(allFiles.length - 1, (idx * step).toInt))
                val footer = com.nvidia.spark.rapids.ParquetFooterStatsRule.getOrReadCachedFooter(
                  new org.apache.hadoop.fs.Path(uri), hadoopConf)
                val blocks = footer.getBlocks
                var b = 0
                while (b < blocks.size()) {
                  val cols = blocks.get(b).getColumns
                  var c = 0
                  while (c < cols.size()) {
                    val cm = cols.get(c)
                    val pathArr = cm.getPath.toArray
                    if (pathArr.length == 1 && pathArr(0) == colName) {
                      val st: org.apache.parquet.column.statistics.Statistics[_] = cm.getStatistics
                      if (st != null && !st.isEmpty && st.hasNonNullValue) {
                        (st.genericGetMin, st.genericGetMax) match {
                          case (nMin: Number, nMax: Number) =>
                            val vMin = nMin.longValue()
                            val vMax = nMax.longValue()
                            if (vMin < lo) lo = vMin
                            if (vMax > hi) hi = vMax
                            found = true
                          case _ =>
                        }
                      }
                    }
                    c += 1
                  }
                  b += 1
                }
                idx += 1
              }
              if (found && hi >= lo) Some((lo, hi)) else None
            }
          } catch {
            case scala.util.control.NonFatal(_) => None
          }
          parquetColBoundsCache.putIfAbsent(cacheKey, computed)
          computed
        }
      }
    }
  }
  private val SMALL_GLOBAL_SORT_MAX_BYTES: BigInt = BigInt(128L * 1024L * 1024L)
  private val MAX_BCAST_DOMAIN_ROWS: Int = 262144
  private val MAX_RANGE_SPAN_FRACTION: BigDecimal = BigDecimal("0.85")

  // Bound the cost of evaluating disjoint intervals on every probe row. Only
  // consecutive values can share an interval. Never bridge a missing key.
  private[sql] def compactBroadcastRuns(keys: Seq[Long]): Seq[(Long, Long)] = {
    val runs = mutable.ArrayBuffer.empty[(Long, Long)]
    val iter = keys.distinct.sorted.iterator
    if (iter.hasNext) {
      var start = iter.next()
      var end = start
      while (iter.hasNext) {
        val next = iter.next()
        if (next != end + 1L) {
          if (runs.size == 3) return Nil
          runs += ((start, end))
          start = next
        }
        end = next
      }
      runs += ((start, end))
    }
    runs.toList
  }

  private[sql] final case class LabelSplit(lastLowKey: Long, low: Int, high: Int)

  // Called only after proving that the keys form a dense, duplicate-free range.
  // Broadcast rows need not be sorted. Check every label in key order.
  private def labelSplit(
      cb: org.apache.spark.sql.vectorized.ColumnarBatch,
      minKey: Long): Option[LabelSplit] = {
    val keys = cb.column(0)
    val labels = cb.column(1)
    if (labels.hasNull) {
      None
    } else {
      val values = new Array[Int](cb.numRows())
      var i = 0
      while (i < values.length) {
        values((keys.getLong(i) - minKey).toInt) = labels.getInt(i)
        i += 1
      }
      val boundary = values.indexWhere(_ != values.head)
      if (boundary > 0 && values.indexWhere(_ != values.last, boundary) == -1) {
        Some(LabelSplit(minKey + (boundary - 1), values.head, values.last))
      } else {
        None
      }
    }
  }

  private final case class BroadcastKeyConstraint(
      bcKeyId: (Int, Int),
      targetExprId: org.apache.spark.sql.catalyst.expressions.ExprId,
      domain: BroadcastKeyDomain)

  private final case class CachedDictSpec(
      dt: org.apache.spark.sql.types.DataType,
      seed: Int,
      mask: Int,
      shift: Int,
      buckets: Int,
      offsets: Array[Any],
      entries: Array[Any])
  private val broadcastDictCache =
    new java.util.WeakHashMap[SerializeConcatHostBuffersDeserializeBatch,
      Map[Int, Option[CachedDictSpec]]]()
  private val broadcastUniquePairCache =
    new java.util.WeakHashMap[SerializeConcatHostBuffersDeserializeBatch,
      Map[(Int, Int), Boolean]]()
  private val broadcastDomainCache = new java.util.WeakHashMap[
    org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch,
    Map[Int, BroadcastKeyDomain]]()

  private[sql] val pushedBcBoundsTag =
    TreeNodeTag[Set[(Int, org.apache.spark.sql.catalyst.expressions.ExprId)]](
      "rapids.aqe.pushedBroadcastBounds")

  private val TINY_BCAST_JOIN_SORT_MAX_BYTES: BigInt = BigInt(4L * 1024L * 1024L)

  private def isTinyMaterializedBroadcastJoinSortInput(node: SparkPlan): Boolean = node match {
    case ProjectExec(_, child) => isTinyMaterializedBroadcastJoinSortInput(child)
    case FilterExec(_, child) => isTinyMaterializedBroadcastJoinSortInput(child)
    case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
        if bhj.joinType == org.apache.spark.sql.catalyst.plans.Inner ||
           bhj.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi =>
      val (bSide, sSide) =
        if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildLeft) {
          (bhj.left, bhj.right)
        } else {
          (bhj.right, bhj.left)
        }
      unwrapMaterializedBroadcastStage(bSide).exists { bqs =>
        val sz = bqs.getRuntimeStatistics.sizeInBytes
        sz >= 0 && sz <= TINY_BCAST_JOIN_SORT_MAX_BYTES &&
          sSide.collectLeaves().size == 1 &&
          estimatedPlanBytes(sSide) <= BigInt(2L * 1024L * 1024L * 1024L)
      }
    case _ => false
  }

  private def isSmallMaterializedSortInput(node: SparkPlan): Boolean = {
    if (isTinyMaterializedBroadcastJoinSortInput(node)) {
      true
    } else {
      val leaves = node.collectLeaves()
      if (leaves.isEmpty ||
          !leaves.forall(_.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec])) {
        false
      } else {
        val hasAmplifyingOp = node.exists {
          case _: org.apache.spark.sql.execution.joins.ShuffledJoin |
               _: org.apache.spark.sql.execution.joins.BroadcastNestedLoopJoinExec |
               _: org.apache.spark.sql.execution.joins.CartesianProductExec |
               _: org.apache.spark.sql.execution.GenerateExec |
               _: org.apache.spark.sql.execution.ExpandExec => true
          case _ => false
        }
        if (hasAmplifyingOp) {
          false
        } else {
          var allReady = true
          var totalBytes = BigInt(0)
          leaves.foreach {
            case qs: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
              if (!qs.isMaterialized) {
                allReady = false
              } else {
                val sz = qs.getRuntimeStatistics.sizeInBytes
                if (sz < 0) {
                  allReady = false
                } else {
                  totalBytes += sz
                }
              }
            case _ =>
              allReady = false
          }
          val hasFinalAgg = node.exists {
            case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
              agg.groupingExpressions.nonEmpty
            case _: com.nvidia.spark.rapids.GpuHashAggregateExec => true
            case _ => false
          }
          val effBytes = if (hasFinalAgg) (totalBytes * 35) / 100 else totalBytes
          allReady && effBytes <= SMALL_GLOBAL_SORT_MAX_BYTES
        }
      }
    }
  }

  private def collapseSmallGlobalSortExchange(plan: SparkPlan): SparkPlan = {
    val rangeCls = classOf[org.apache.spark.sql.catalyst.plans.physical.RangePartitioning]
    val singlePart = org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    plan match {
      case s: ShuffleExchangeExec
          if rangeCls.isInstance(s.outputPartitioning) &&
             s.outputPartitioning.numPartitions > 1 &&
             isSmallMaterializedSortInput(s.child) =>
        s.copy(outputPartitioning = singlePart)
      case other =>
        other.transformUp {
          case sort @ SortExec(_, true, s: ShuffleExchangeExec, _)
              if rangeCls.isInstance(s.outputPartitioning) &&
                 s.outputPartitioning.numPartitions > 1 &&
                 isSmallMaterializedSortInput(s.child) =>
            sort.copy(child = s.copy(outputPartitioning = singlePart))
        }
    }
  }

  private def isIntegralOrDateType(dt: org.apache.spark.sql.types.DataType): Boolean = dt match {
    case org.apache.spark.sql.types.ByteType |
         org.apache.spark.sql.types.ShortType |
         org.apache.spark.sql.types.IntegerType |
         org.apache.spark.sql.types.LongType |
         org.apache.spark.sql.types.DateType => true
    case _ => false
  }

  private[exchange] def toIntegralOrDateLiteral(
      v: Long,
      dt: org.apache.spark.sql.types.DataType)
    : org.apache.spark.sql.catalyst.expressions.Literal = {
    import org.apache.spark.sql.catalyst.expressions.Literal
    import org.apache.spark.sql.types._
    dt match {
      case ByteType => Literal(v.toByte, ByteType)
      case ShortType => Literal(v.toShort, ShortType)
      case IntegerType => Literal(v.toInt, IntegerType)
      case DateType => Literal(v.toInt, DateType)
      case _ => Literal(v, LongType)
    }
  }

  // A scan can have several independent unions of closed numeric ranges. Combine
  // overlapping intervals in each conjunct without moving or dropping residuals.
  // Compare the original literals with Spark ordering (including NaNs and signed
  // zero). Unlike integral ranges, endpoints must actually touch or overlap.
  private[sql] def compactNumericRanges(condition: Expression): Expression = {
    import org.apache.spark.sql.catalyst.expressions.Or
    import org.apache.spark.sql.catalyst.util.TypeUtils
    import org.apache.spark.sql.types.{DecimalType, DoubleType, FloatType}

    def branches(e: Expression): Seq[Expression] = e match {
      case Or(l, r) => branches(l) ++ branches(r)
      case _ => Seq(e)
    }

    condition match {
      case a @ And(l, r) =>
        val left = compactNumericRanges(l)
        val right = compactNumericRanges(r)
        if ((left eq l) && (right eq r)) a else And(left, right)
      case union: Or =>
        val terms = branches(union)
        val ranges = terms.collect {
          case And(GreaterThanOrEqual(a: Attribute, lo: Literal),
              LessThanOrEqual(b: Attribute, hi: Literal))
              if a.semanticEquals(b) && a.dataType == lo.dataType && a.dataType == hi.dataType &&
                lo.value != null && hi.value != null => (a, lo, hi)
        }
        if (terms.size < 3 || ranges.size != terms.size) {
          union
        } else {
          val key = ranges.head._1
          val dt = key.dataType
          if ((dt == DoubleType || dt == FloatType || dt.isInstanceOf[DecimalType]) &&
              ranges.forall(_._1.semanticEquals(key))) {
            val ord = TypeUtils.getInterpretedOrdering(dt)
            val sorted = ranges.sortBy(_._2.value)(ord)
            val lower = sorted.head._2
            var upper = sorted.head._3
            val connected = sorted.forall { case (_, lo, hi) =>
              val overlaps = ord.lteq(lo.value, hi.value) && ord.lteq(lo.value, upper.value)
              if (ord.gt(hi.value, upper.value)) upper = hi
              overlaps
            }
            if (connected) And(GreaterThanOrEqual(key, lower), LessThanOrEqual(key, upper))
            else union
          } else union
        }
      case _ => condition
    }
  }

  // Merged aggregate subqueries often scan the union of several buckets. Return
  // the common interval and whether it is exact in a WHERE clause. Restrict residuals
  // to non-throwing comparisons so early rejection cannot hide evaluation errors.
  private[sql] def compactScanRanges(condition: Expression): Option[(Expression, Boolean)] = {
    import org.apache.spark.sql.catalyst.expressions.{BinaryComparison, Or}

    def flatten(e: Expression, disjunction: Boolean): Seq[Expression] = e match {
      case Or(l, r) if disjunction => flatten(l, true) ++ flatten(r, true)
      case And(l, r) if !disjunction => flatten(l, false) ++ flatten(r, false)
      case _ => Seq(e)
    }

    def safe(e: Expression): Boolean = e match {
      case And(l, r) => safe(l) && safe(r)
      case Or(l, r) => safe(l) && safe(r)
      case b: BinaryComparison =>
        b.left.isInstanceOf[Attribute] && b.right.isInstanceOf[Literal]
      case IsNotNull(_: Attribute) => true
      case _ => false
    }

    val terms = flatten(condition, false)
    val unions = terms.collect { case o: Or => o }
    if (unions.size != 1 || !safe(condition)) return None
    val branches = flatten(unions.head, true).map(flatten(_, false))
    if (branches.size < 3) return None
    val key = branches.head.collectFirst {
      case GreaterThanOrEqual(a: Attribute, _: Literal) if isIntegralOrDateType(a.dataType) => a
    }
    key.flatMap { attr =>
      def valid(a: Expression, l: Literal): Boolean =
        a.semanticEquals(attr) && l.dataType == attr.dataType && l.value != null
      def nonNull(e: Expression): Boolean = e match {
        case IsNotNull(a) => a.semanticEquals(attr)
        case _ => false
      }
      val intervals = branches.flatMap { predicates =>
        val lo = predicates.collectFirst {
          case GreaterThanOrEqual(a, l: Literal) if valid(a, l) =>
            l.value.asInstanceOf[Number].longValue()
        }
        val hi = predicates.collectFirst {
          case LessThanOrEqual(a, l: Literal) if valid(a, l) =>
            l.value.asInstanceOf[Number].longValue()
        }
        for (l <- lo; h <- hi if l <= h) yield (l, h)
      }.sortBy(_._1)
      if (intervals.size != branches.size) {
        None
      } else {
        val lower = intervals.head._1
        var upper = intervals.head._2
        var contiguous = true
        intervals.tail.foreach { case (l, h) =>
          if (upper != Long.MaxValue && l > upper + 1) contiguous = false
          upper = math.max(upper, h)
        }
        if (!contiguous) {
          None
        } else {
          val bounds = And(IsNotNull(attr), And(
            GreaterThanOrEqual(attr, toIntegralOrDateLiteral(lower, attr.dataType)),
            LessThanOrEqual(attr, toIntegralOrDateLiteral(upper, attr.dataType))))
          val exact = terms.forall(t => (t eq unions.head) || nonNull(t)) &&
            branches.forall(_.count(e => !nonNull(e)) == 2)
          Some((bounds, exact))
        }
      }
    }
  }

  def prepareBroadcastKeyDomains(
      mode: org.apache.spark.sql.catalyst.plans.physical.BroadcastMode,
      batch: org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch)
      : Unit = {
    import org.apache.spark.sql.catalyst.expressions.BoundReference
    import org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode

    mode match {
      case HashedRelationBroadcastMode(keys, false) if batch.numRows <= MAX_BCAST_DOMAIN_ROWS =>
        // Spark may pack several keys into one expression. Only a direct column
        // identifies the same key that the adaptive join can push to a scan.
        val ordinals = keys.collect {
          case b: BoundReference if isIntegralOrDateType(b.dataType) => b.ordinal
          case Cast(b: BoundReference, LongType, _, _) if isIntegralOrDateType(b.dataType) =>
            b.ordinal
        }.distinct
        if (ordinals.nonEmpty) cacheDomains(batch, ordinals)
      case _ =>
    }
  }

  private def cacheDomains(
      batch: org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch,
      ordinals: Seq[Int]): Map[Int, BroadcastKeyDomain] = {
    try {
      val computed = com.nvidia.spark.rapids.Arm.withResource(batch.hostBatch) { cb =>
        ordinals.filter(i => i >= 0 && i < cb.numCols()).map { i =>
          val domain = BroadcastKeyDomain(cb.column(i), cb.numRows())
          val labels = if (i == 0 && domain.isDenseRange && domain.unique &&
              domain.nonNullCount == cb.numRows() && cb.numCols() == 2 &&
              cb.column(0).dataType() == LongType && cb.column(1).dataType() == IntegerType) {
            labelSplit(cb, domain.minLong)
          } else {
            None
          }
          i -> labels.fold(domain)(split => domain.copy(labels = Some(split)))
        }.toMap
      }
      broadcastDomainCache.synchronized {
        val previous = Option(broadcastDomainCache.get(batch)).getOrElse(Map.empty)
        broadcastDomainCache.put(batch, previous ++ computed)
      }
      computed
    } catch {
      // Pruning is optional. A failed host decode must not fail the broadcast.
      case scala.util.control.NonFatal(_) => Map.empty
    }
  }

  private def completedBatch(
      exchange: GpuBroadcastExchangeExec,
      maxRows: Int = MAX_BCAST_DOMAIN_ROWS): Option[SerializeConcatHostBuffersDeserializeBatch] = {
    try {
      val bc = exchange.relationFuture.get(0L, java.util.concurrent.TimeUnit.MILLISECONDS)
      Option(bc).map(_.value).collect {
        case s: SerializeConcatHostBuffersDeserializeBatch
            if s.numRows >= 0 && s.numRows <= maxRows => s
      }
    } catch {
      case scala.util.control.NonFatal(_) => None
    }
  }

  private def completedBroadcast(
      stage: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec)
      : Option[GpuBroadcastExchangeExec] = {
    val exchange = stage.plan match {
      case ReusedExchangeExec(_, child) => child
      case other => other
    }
    exchange match {
      case b: GpuBroadcastExchangeExec if b.relationFuture.isDone => Some(b)
      case _ => None
    }
  }

  private def extractBroadcastKeyDomain(
      bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec,
      colOrdinal: Int,
      dt: org.apache.spark.sql.types.DataType): Option[(Int, BroadcastKeyDomain)] = {
    if (!bqs.isMaterialized || colOrdinal < 0 || !isIntegralOrDateType(dt)) {
      None
    } else {
      completedBroadcast(bqs).flatMap { gpuBc =>
        completedBatch(gpuBc).flatMap { serBatch =>
          val cached = broadcastDomainCache.synchronized {
            Option(broadcastDomainCache.get(serBatch)).flatMap(_.get(colOrdinal))
          }
          cached.orElse(cacheDomains(serBatch, Seq(colOrdinal)).get(colOrdinal))
            .map(gpuBc.id -> _)
        }
      }
    }
  }

  private def unwrapMaterializedBroadcastStage(
      node: SparkPlan): Option[org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec] =
    node match {
      case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
          if bqs.isMaterialized =>
        Some(bqs)
      case _ =>
        None
    }

  private def buildScanDomainPredicates(
      scan: FileSourceScanExec,
      attr: Attribute,
      domain: BroadcastKeyDomain)
    : (Seq[org.apache.spark.sql.catalyst.expressions.Expression],
       Seq[org.apache.spark.sql.catalyst.expressions.Expression]) = {
    import org.apache.spark.sql.catalyst.expressions._
    val dt = attr.dataType
    if (!isIntegralOrDateType(dt)) {
      (Nil, Nil)
    } else if (domain.nonNullCount == 0) {
      val impossible = Seq(
        EqualTo(attr, toIntegralOrDateLiteral(0L, dt)),
        EqualTo(attr, toIntegralOrDateLiteral(1L, dt)))
      (impossible, impossible)
    } else if (domain.minLong == domain.maxLong) {
      val eqPred = Seq(EqualTo(attr, toIntegralOrDateLiteral(domain.minLong, dt)))
      (eqPred, eqPred)
    } else if (domain.isDenseRange) {
      val rangePreds = Seq(
        GreaterThanOrEqual(attr, toIntegralOrDateLiteral(domain.minLong, dt)),
        LessThanOrEqual(attr, toIntegralOrDateLiteral(domain.maxLong, dt)))
      // Parquet Bloom filters can disprove equality and IN, but not a range.
      // Reuse the exact keys collected while reading the materialized broadcast.
      // Keep just the cheap range comparisons in the row-level GPU predicate.
      val scanPreds = domain.exactSmallValues match {
        case Some(values) if values.nonEmpty &&
            RapidsConf.ENABLE_BROADCAST_PARQUET_IN.get(scan.conf) &&
            scan.relation.fileFormat.isInstanceOf[
              org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat] =>
          rangePreds :+ In(attr, values.map(toIntegralOrDateLiteral(_, dt)))
        case _ => rangePreds
      }
      (scanPreds, rangePreds)
    } else if (domain.runs.nonEmpty) {
      val intervals = domain.sparsePredicate(attr).toList
      (intervals, intervals)
    } else {
      val admitRange = domain.scanRanges.isEmpty && (scan.relation match {
        case fs: org.apache.spark.sql.execution.datasources.HadoopFsRelation =>
          lookupParquetColLongBounds(fs, attr.name)
            .exists { case (cLo, cHi) =>
              if (cHi <= cLo) {
                false
              } else {
                val colSpan = (BigDecimal(cHi) - BigDecimal(cLo) + 1).max(BigDecimal(1))
                val overlapLo = math.max(cLo, domain.minLong)
                val overlapHi = math.min(cHi, domain.maxLong)
                val bcSpan =
                  if (overlapHi < overlapLo) BigDecimal(0)
                  else BigDecimal(overlapHi) - BigDecimal(overlapLo) + 1
                bcSpan <= colSpan * MAX_RANGE_SPAN_FRACTION
              }
            }
        case _ => false
      })
      val rangePreds = if (admitRange) {
        Seq(
          GreaterThanOrEqual(attr, toIntegralOrDateLiteral(domain.minLong, dt)),
          LessThanOrEqual(attr, toIntegralOrDateLiteral(domain.maxLong, dt)))
      } else {
        Nil
      }
      if (domain.scanRanges.nonEmpty) {
        val intervals = domain.scanRanges.map { case (lo, hi) =>
          And(GreaterThanOrEqual(attr, toIntegralOrDateLiteral(lo, dt)),
            LessThanOrEqual(attr, toIntegralOrDateLiteral(hi, dt))): Expression
        }
        (Seq(intervals.reduceLeft(Or)), Nil)
      } else {
        val predicates = rangePreds ++ domain.sparsePredicate(attr)
        (predicates, predicates)
      }
    }
  }

  // A fused filter can evaluate both predicates on every input row, including
  // rows rejected by the broadcast domain. Only accept cheap, total checks.
  private[sql] def canFuseWithDomain(e: Expression): Boolean = e match {
    case And(l, r) => canFuseWithDomain(l) && canFuseWithDomain(r)
    case IsNotNull(_: Attribute) => true
    case c @ (_: GreaterThanOrEqual | _: LessThanOrEqual | _: GreaterThan | _: LessThan) =>
      c.children match {
        case Seq(a: Attribute, l: Literal) if a.dataType == l.dataType =>
          // Matching scales avoid a cast. Only fuse direct comparisons, never arithmetic.
          isIntegralOrDateType(a.dataType) ||
            a.dataType.isInstanceOf[org.apache.spark.sql.types.DecimalType]
        case _ => false
      }
    case _ => false
  }

  private def fuseDomainFilters(plan: SparkPlan): SparkPlan = plan.transformUp {
    case f @ FilterExec(checks, FilterExec(domain, scan: FileSourceScanExec))
        if scan.getTagValue(pushedBcBoundsTag).isDefined &&
          canFuseWithDomain(domain) && canFuseWithDomain(checks) =>
      f.copy(condition = And(domain, checks), child = scan)
  }

  private def pushBroadcastKeyBoundsToScans(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Alias, Expression}
    import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
    import org.apache.spark.sql.catalyst.plans.{Inner, LeftAnti, LeftOuter, LeftSemi, RightOuter}
    import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, ShuffledHashJoinExec, SortMergeJoinExec}

    if (!plan.exists(
        _.isInstanceOf[org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec])) {
      return plan
    }

    def mapThroughProject(
        projectList: Seq[org.apache.spark.sql.catalyst.expressions.NamedExpression],
        constraints: Seq[BroadcastKeyConstraint]): Seq[BroadcastKeyConstraint] = {
      if (constraints.isEmpty) {
        Nil
      } else {
        val exprMap = mutable.HashMap.empty[
          org.apache.spark.sql.catalyst.expressions.ExprId,
          org.apache.spark.sql.catalyst.expressions.ExprId]
        projectList.foreach {
          case a @ Alias(childAttr: AttributeReference, _) =>
            exprMap.put(a.exprId, childAttr.exprId)
          case attr: AttributeReference =>
            exprMap.put(attr.exprId, attr.exprId)
          case _ =>
        }
        constraints.flatMap { c =>
          exprMap.get(c.targetExprId).map(cid => c.copy(targetExprId = cid))
        }.distinct
      }
    }

    def propagateEquiKeys(
        lKeys: Seq[Expression],
        rKeys: Seq[Expression],
        inConstraints: Seq[BroadcastKeyConstraint]): Seq[BroadcastKeyConstraint] = {
      if (inConstraints.isEmpty) {
        Nil
      } else {
        val extra = mutable.ArrayBuffer.empty[BroadcastKeyConstraint]
        lKeys.zip(rKeys).foreach {
          case (la: AttributeReference, ra: AttributeReference)
              if la.dataType == ra.dataType =>
            inConstraints.foreach { c =>
              if (c.targetExprId == la.exprId) {
                extra += c.copy(targetExprId = ra.exprId)
              } else if (c.targetExprId == ra.exprId) {
                extra += c.copy(targetExprId = la.exprId)
              }
            }
          case _ =>
        }
        (inConstraints ++ extra).distinct
      }
    }

    def onlyNullChecks(e: Expression): Boolean = e match {
      case And(l, r) => onlyNullChecks(l) && onlyNullChecks(r)
      case IsNotNull(_: Attribute) => true
      case _ => false
    }

    // Only remove a join when the exact predicate is enforced on rows,
    // not merely offered to the Parquet reader.
    def enforcesDomain(
        node: SparkPlan,
        key: Attribute,
        domain: BroadcastKeyDomain): Boolean = node match {
      case ProjectExec(list, child) =>
        list.exists {
          case a: Attribute if a.semanticEquals(key) => enforcesDomain(child, a, domain)
          case a @ Alias(source: Attribute, _) if a.exprId == key.exprId =>
            enforcesDomain(child, source, domain)
          case _ => false
        }
      // These joins may copy or discard a probe row, but cannot change its
      // key or synthesize a null probe. Never follow a build-side attribute.
      case j: BroadcastHashJoinExec if j.buildSide == BuildRight &&
          (j.joinType == Inner || j.joinType == LeftSemi) &&
          j.left.outputSet.contains(key) && !j.right.outputSet.contains(key) =>
        enforcesDomain(j.left, key, domain)
      case FilterExec(cond, child) =>
        val low = toIntegralOrDateLiteral(domain.minLong, key.dataType)
        val high = toIntegralOrDateLiteral(domain.maxLong, key.dataType)
        def contains(e: Expression, target: Expression): Boolean = e match {
          case And(l, r) => contains(l, target) || contains(r, target)
          case other => other.semanticEquals(target)
        }
        val exact = if (!domain.isDenseRange) {
          domain.sparsePredicate(key).exists(contains(cond, _))
        } else if (domain.minLong == domain.maxLong) {
          contains(cond, EqualTo(key, low))
        } else {
          contains(cond, GreaterThanOrEqual(key, low)) &&
            contains(cond, LessThanOrEqual(key, high))
        }
        exact || enforcesDomain(child, key, domain)
      case _ => false
    }

    def rewrite(
        node: SparkPlan,
        active: Seq[BroadcastKeyConstraint],
        projectsProbeOnly: Boolean = false): SparkPlan = node match {
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
        node
      case p if active.nonEmpty && p.expressions.exists(!_.deterministic) =>
        // Filtering the input can change the value produced for a surviving row.
        rewrite(p, Nil)
      case p @ ProjectExec(projectList, child) =>
        val childActive = mapThroughProject(projectList, active)
        val probeOnly = child match {
          case j: BroadcastHashJoinExec if j.joinType == Inner && j.buildSide == BuildRight &&
              !j.isSkewJoin =>
            p.references.subsetOf(j.left.outputSet) && projectList.forall(_.deterministic)
          case _ => false
        }
        val newChild = rewrite(child, childActive, probeOnly)
        if (newChild eq child) node else ProjectExec(projectList, newChild)
      case f @ FilterExec(cond, child) =>
        rewrite(child, active) match {
          // Join null checks over a newly inserted domain filter otherwise require a
          // second GPU mask, gather and batch coalesce. Keep the nullability proofs.
          case FilterExec(domain, scan: FileSourceScanExec)
              if child.isInstanceOf[FileSourceScanExec] && onlyNullChecks(cond) =>
            f.copy(condition = And(domain, cond), child = scan)
          case same if same eq child => f
          case updated => f.copy(child = updated)
        }
      case bhj: BroadcastHashJoinExec =>
        val (streamSideIsLeft, filtersStream) = (bhj.buildSide, bhj.joinType) match {
          case (BuildRight, Inner | LeftSemi | RightOuter) => (true, true)
          case (BuildLeft, Inner | LeftOuter) => (false, true)
          case (BuildRight, _) => (true, false)
          case (BuildLeft, _) => (false, false)
        }
        val (buildPlan, streamKeys, buildKeys) = if (streamSideIsLeft) {
          (bhj.right, bhj.leftKeys, bhj.rightKeys)
        } else {
          (bhj.left, bhj.rightKeys, bhj.leftKeys)
        }
        val newConstraints = mutable.ArrayBuffer.empty[BroadcastKeyConstraint]
        if (filtersStream) {
          unwrapMaterializedBroadcastStage(buildPlan).foreach { bqs =>
            val outAttrs = bqs.output
            streamKeys.zip(buildKeys).foreach {
              case (sk: AttributeReference, bk: AttributeReference)
                  if sk.dataType == bk.dataType && isIntegralOrDateType(sk.dataType) =>
                val ord = outAttrs.indexWhere(_.exprId == bk.exprId)
                extractBroadcastKeyDomain(bqs, ord, bk.dataType).foreach {
                  case (bcId, dom) =>
                    newConstraints += BroadcastKeyConstraint((bcId, ord), sk.exprId, dom)
                }
              case _ =>
            }
          }
        }
        val propagated = bhj.joinType match {
          case Inner | LeftSemi =>
            propagateEquiKeys(bhj.leftKeys, bhj.rightKeys, active ++ newConstraints)
          case _ =>
            (active ++ newConstraints).distinct
        }
        val leftOutSet = bhj.left.outputSet
        val rightOutSet = bhj.right.outputSet
        val leftActive = bhj.joinType match {
          case Inner | LeftSemi | LeftAnti | LeftOuter =>
            propagated.filter(c => leftOutSet.exists(_.exprId == c.targetExprId))
          case RightOuter if !streamSideIsLeft =>
            propagated.filter(c => leftOutSet.exists(_.exprId == c.targetExprId))
          case _ => Nil
        }
        val rightActive = bhj.joinType match {
          case Inner | RightOuter =>
            propagated.filter(c => rightOutSet.exists(_.exprId == c.targetExprId))
          case LeftOuter if streamSideIsLeft =>
            Nil
          case _ => Nil
        }
        val newLeft = rewrite(bhj.left, leftActive)
        val newRight = rewrite(bhj.right, rightActive)
        val redundant = streamKeys match {
          case Seq(key: Attribute) if bhj.buildSide == BuildRight && bhj.condition.isEmpty &&
              (bhj.joinType == LeftSemi || projectsProbeOnly) =>
            newConstraints.exists { c =>
              val d = c.domain
              // A semi join requires membership only. Inner joins also need
              // exactly one matching build row per surviving key.
              (bhj.joinType == LeftSemi || d.unique) && enforcesDomain(newLeft, key, d)
            }
          case _ => false
        }
        def unchangedJoin: SparkPlan = {
          if ((newLeft eq bhj.left) && (newRight eq bhj.right)) bhj
          else bhj.copy(left = newLeft, right = newRight)
        }
        if (redundant) newLeft else (streamKeys, buildKeys, buildPlan.output) match {
          case (Seq(key: Attribute), Seq(bk: Attribute), Seq(id))
              if bhj.joinType == LeftOuter && bhj.buildSide == BuildRight &&
                !bhj.isSkewJoin && bhj.condition.isEmpty && bk.semanticEquals(id) &&
                key.dataType == id.dataType && isIntegralOrDateType(key.dataType) =>
            val projected = for {
              bqs <- unwrapMaterializedBroadcastStage(buildPlan)
              (_, dom) <- extractBroadcastKeyDomain(bqs, 0, id.dataType)
              if dom.unique
              matchedVal <- {
                if (dom.nonNullCount == 0) {
                  Some(Literal.create(null, id.dataType))
                } else if (dom.isDenseRange) {
                  val lo = toIntegralOrDateLiteral(dom.minLong, key.dataType)
                  val hi = toIntegralOrDateLiteral(dom.maxLong, key.dataType)
                  val inDom = if (dom.minLong == dom.maxLong) {
                    EqualTo(key, lo)
                  } else {
                    And(GreaterThanOrEqual(key, lo), LessThanOrEqual(key, hi))
                  }
                  Some(org.apache.spark.sql.catalyst.expressions.If(
                    inDom, key, Literal.create(null, id.dataType)))
                } else {
                  dom.sparsePredicate(key).map { sp =>
                    org.apache.spark.sql.catalyst.expressions.If(
                      sp, key, Literal.create(null, id.dataType))
                  }
                }
              }
            } yield {
              ProjectExec(
                newLeft.output :+
                  Alias(matchedVal, id.name)(id.exprId, id.qualifier, Some(id.metadata)),
                newLeft)
            }
            projected.getOrElse(unchangedJoin)
          case (Seq(key: Attribute), Seq(bk: Attribute), Seq(id, label))
              if bhj.joinType == Inner && bhj.buildSide == BuildRight &&
                !bhj.isSkewJoin && bhj.condition.isEmpty && bk.semanticEquals(id) &&
                key.dataType == LongType && label.dataType == IntegerType =>
            val projected = for {
              c <- newConstraints.headOption
              split <- c.domain.labels
              if enforcesDomain(newLeft, key, c.domain)
            } yield {
              // A range check and one comparison now produce the entire build row.
              val value = org.apache.spark.sql.catalyst.expressions.If(
                LessThanOrEqual(key, Literal(split.lastLowKey)),
                Literal(split.low), Literal(split.high))
              ProjectExec(newLeft.output ++ Seq(
                Alias(key, id.name)(id.exprId, id.qualifier, Some(id.metadata)),
                Alias(value, label.name)(label.exprId, label.qualifier, Some(label.metadata))),
                newLeft)
            }
            projected.getOrElse(unchangedJoin)
          case _ => unchangedJoin
        }
      case shj: ShuffledHashJoinExec =>
        val propagated = shj.joinType match {
          case Inner | LeftSemi => propagateEquiKeys(shj.leftKeys, shj.rightKeys, active)
          case _ => active
        }
        val lActive = shj.joinType match {
          case Inner | LeftSemi | LeftAnti | LeftOuter =>
            propagated.filter(c => shj.left.outputSet.exists(_.exprId == c.targetExprId))
          case _ => Nil
        }
        val rActive = shj.joinType match {
          case Inner | RightOuter =>
            propagated.filter(c => shj.right.outputSet.exists(_.exprId == c.targetExprId))
          case _ => Nil
        }
        val nl = rewrite(shj.left, lActive)
        val nr = rewrite(shj.right, rActive)
        if ((nl eq shj.left) && (nr eq shj.right)) shj else shj.copy(left = nl, right = nr)
      case smj: SortMergeJoinExec =>
        val propagated = smj.joinType match {
          case Inner | LeftSemi => propagateEquiKeys(smj.leftKeys, smj.rightKeys, active)
          case _ => active
        }
        val lActive = smj.joinType match {
          case Inner | LeftSemi | LeftAnti | LeftOuter =>
            propagated.filter(c => smj.left.outputSet.exists(_.exprId == c.targetExprId))
          case _ => Nil
        }
        val rActive = smj.joinType match {
          case Inner | RightOuter =>
            propagated.filter(c => smj.right.outputSet.exists(_.exprId == c.targetExprId))
          case _ => Nil
        }
        val nl = rewrite(smj.left, lActive)
        val nr = rewrite(smj.right, rActive)
        if ((nl eq smj.left) && (nr eq smj.right)) smj else smj.copy(left = nl, right = nr)
      case scan: FileSourceScanExec if active.nonEmpty =>
        val already = scan.getTagValue(pushedBcBoundsTag).getOrElse(Set.empty)
        val addedScanPreds = mutable.ArrayBuffer.empty[Expression]
        val addedFilterPreds = mutable.ArrayBuffer.empty[Expression]
        var nextTags = already
        active.foreach { c =>
          val tagKey = (c.bcKeyId._1 * 31 + c.bcKeyId._2, c.targetExprId)
          if (!nextTags.contains(tagKey)) {
            scan.output.find(_.exprId == c.targetExprId).foreach { attr =>
              val (sPreds, fPreds) = buildScanDomainPredicates(scan, attr, c.domain)
              if (sPreds.nonEmpty || fPreds.nonEmpty) {
                addedScanPreds ++= sPreds
                addedFilterPreds ++= fPreds
                nextTags = nextTags + tagKey
              }
            }
          }
        }
        if (addedFilterPreds.isEmpty && addedScanPreds.isEmpty) {
          scan
        } else {
          val updatedScan =
            if (addedScanPreds.nonEmpty) scan.copy(dataFilters = scan.dataFilters ++ addedScanPreds)
            else scan
          updatedScan.copyTagsFrom(scan)
          updatedScan.setTagValue(pushedBcBoundsTag, nextTags)
          if (addedFilterPreds.isEmpty) updatedScan
          else FilterExec(addedFilterPreds.reduceLeft(And), updatedScan)
        }
      case u: UnionExec if active.nonEmpty =>
        val uOut = u.output
        var changed = false
        val newChildren = u.children.map { ch =>
          val chOut = ch.output
          val mapped = if (chOut.size == uOut.size) {
            val idxMap = uOut.zip(chOut).map { case (uo, co) => uo.exprId -> co.exprId }.toMap
            active.flatMap { c =>
              idxMap.get(c.targetExprId).map(cid => c.copy(targetExprId = cid))
            }.distinct
          } else {
            Nil
          }
          val nc = rewrite(ch, mapped)
          if (nc ne ch) changed = true
          nc
        }
        if (changed) u.copy(children = newChildren) else u
      case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
        val keys = agg.groupingExpressions.collect { case a: Attribute => a.exprId }.toSet
        agg.mapChildren(ch => rewrite(ch, active.filter(c => keys.contains(c.targetExprId))))
      case _: Exchange | _: SortExec | _: CoalesceExec =>
        node.mapChildren(ch => rewrite(ch, active))
      case other =>
        // Preserving an attribute does not imply that filtering commutes with the operator
        // (e.g. Window or Limit). Still discover independent joins below this boundary.
        other.mapChildren(ch => rewrite(ch, Nil))
    }

    val hasBcastStage = plan.exists(
      _.isInstanceOf[org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec])
    if (hasBcastStage) {
      rewrite(plan, Nil)
    } else {
      plan
    }
  }

  private def compactMembershipProbes(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.catalyst.optimizer.BuildRight
    import org.apache.spark.sql.catalyst.plans.Inner
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec

    def direct(e: Expression): Boolean = e match {
      case _: Attribute | Alias(_: Attribute, _) | Alias(_: Literal, _) => true
      case _ => false
    }

    def compact(branch: SparkPlan): SparkPlan = branch match {
      case p @ ProjectExec(cols, j: BroadcastHashJoinExec)
          if cols.forall(direct) && j.joinType == Inner && j.buildSide == BuildRight &&
            j.condition.isEmpty && j.left.isInstanceOf[ProjectExec] &&
            j.left.output.size == 1 && j.leftKeys.size == 1 &&
            j.leftKeys.head.semanticEquals(j.left.output.head) &&
            j.rightKeys.forall(_.isInstanceOf[Attribute]) &&
            isIntegralOrDateType(j.left.output.head.dataType) =>
        val key = j.left.output
        val local = HashAggregateExec(None, false, None, key, Nil, Nil, 0, key, j.left)
        p.copy(child = j.copy(left = local))
      case _ => branch
    }

    // AQE may have already filtered the lookup by the very same broadcast
    // as a semi join on the probe. Every inner match then implies membership.
    // Check exchange identity, not plan equivalence or approximate key bounds.
    def sharedMembership(join: BroadcastHashJoinExec, probe: BroadcastHashJoinExec): Boolean = {
      import org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase

      def broadcast(p: SparkPlan): Option[GpuBroadcastExchangeExec] =
        unwrapMaterializedBroadcastStage(p).flatMap(completedBroadcast)

      (join.leftKeys, join.rightKeys, probe.leftKeys, probe.rightKeys) match {
        case (Seq(a: Attribute), Seq(b: Attribute), Seq(k: Attribute), Seq(v: Attribute))
            if a.semanticEquals(k) && isIntegralOrDateType(a.dataType) &&
              probe.right.output.size == 1 && v.semanticEquals(probe.right.output.head) =>
          // ReusedExchange can remap expression IDs. Follow the output ordinal
          // into the original lookup and require a direct, single-column key.
          val ordinal = join.right.output.indexWhere(_.semanticEquals(b))
          broadcast(join.right).exists { lookup =>
            lookup.child match {
              case semi: GpuBroadcastHashJoinExecBase if semi.joinType == LeftSemi &&
                  semi.condition.isEmpty && semi.leftKeys.size == 1 &&
                  semi.output.lift(ordinal).exists(semi.leftKeys.head.semanticEquals) &&
                  semi.right.output.size == 1 && semi.rightKeys.size == 1 &&
                  semi.rightKeys.head.semanticEquals(semi.right.output.head) =>
                broadcast(probe.right).exists { keys =>
                  broadcast(semi.right).exists(_ eq keys)
                }
              case _ => false
            }
          }
        case _ => false
      }
    }

    // Repeating an identical probe row cannot change a group's bitwise OR.
    // Only compact locally: the outer aggregate still combines partitions.
    plan.transformUp {
      case j: BroadcastHashJoinExec if j.joinType == Inner && j.buildSide == BuildRight &&
          j.condition.isEmpty && !j.isSkewJoin =>
        j.left match {
          case probe: BroadcastHashJoinExec if probe.joinType == LeftSemi &&
              probe.buildSide == BuildRight && probe.condition.isEmpty && !probe.isSkewJoin &&
              sharedMembership(j, probe) =>
            j.copy(left = probe.left)
          case _ => j
        }

      case a: HashAggregateExec if !a.isStreaming && a.child.isInstanceOf[UnionExec] &&
          a.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
          a.aggregateExpressions.size == 1 && a.aggregateExpressions.forall { e =>
            e.mode == Partial && e.filter.isEmpty && !e.isDistinct &&
              e.aggregateFunction.isInstanceOf[BitOrAgg] &&
              e.aggregateFunction.children.forall(_.isInstanceOf[Attribute])
          } =>
        a.copy(child = a.child.mapChildren(compact))
    }
  }

  private[sql] def smallStageWidth(bytes: BigInt, current: Int): Int = {
    val taskBytes = 8L * 1024 * 1024
    if (bytes <= 0 || bytes >= 4 * taskBytes) current
    else math.min(current, ((bytes + taskBytes - 1) / taskBytes).toInt)
  }

  // Only change an intermediate aggregate consumer bounded above by another
  // exchange. Its partitioning cannot reach a sibling join or a result stage.
  private[sql] def coalesceSmallAggregateStages(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{ArrayDistinct, CaseWhen, Concat, CreateArray, CreateMap, Explode, If, PosExplode, Stack}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    val shared = mutable.HashSet.empty[Int]
    val seen = mutable.HashSet.empty[Int]
    plan.foreachWithSubqueries {
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => shared += s.pipelinedReuseKey
      case s: ShuffleExchangeExec if !seen.add(s.pipelinedReuseKey) =>
        shared += s.pipelinedReuseKey
      case _ =>
    }
    // A conditional can change the number of generated rows per input,
    // but each branch must still have a statically bounded collection.
    def boundedCollection(e: Expression): Boolean = e match {
      case _: CreateArray | _: CreateMap | _: Literal => true
      // Concatenating arrays sums their bounds only if every input is bounded.
      case Concat(arrays) => arrays.forall(boundedCollection)
      // Removing duplicates can only reduce the input array's bound.
      case ArrayDistinct(array) => boundedCollection(array)
      case If(_, yes, no) => boundedCollection(yes) && boundedCollection(no)
      case CaseWhen(branches, otherwise) =>
        branches.forall(b => boundedCollection(b._2)) && otherwise.forall(boundedCollection)
      case _ => false
    }
    def resize(child: SparkPlan): SparkPlan = child match {
      // HAVING and computed grouping keys can separate the two aggregates.
      // Partition-dependent expressions must keep their original task layout.
      case p: ProjectExec if p.projectList.forall(_.deterministic) => p.mapChildren(resize)
      case f: FilterExec if f.condition.deterministic => f.mapChildren(resize)
      // Grouping sets expand each input row independently of its partition.
      case e: ExpandExec if e.projections.forall(_.forall(_.deterministic)) =>
        e.mapChildren(resize)
      // STACK and bounded collection explosions emit rows per input row,
      // including when Catalyst folds the collection to a literal. Other
      // generators may emit rows when the partition ends.
      case g: GenerateExec if g.generator.deterministic => g.generator match {
        case _: Stack => g.mapChildren(resize)
        case Explode(values) if boundedCollection(values) => g.mapChildren(resize)
        case PosExplode(values) if boundedCollection(values) => g.mapChildren(resize)
        case _ => g
      }
      // A second grouped aggregation usually inserts its partial step between
      // the outer shuffle and the final aggregate that consumes the small stage.
      case a: HashAggregateExec if !a.isStreaming &&
          a.requiredChildDistributionExpressions.isEmpty &&
          a.expressions.forall(_.deterministic) =>
        a.mapChildren(resize)
      case a: HashAggregateExec if !a.isStreaming &&
          a.requiredChildDistributionExpressions.exists(_.nonEmpty) =>
        a.child match {
          case s: ShuffleExchangeExec if s.pipelined && s.shuffleOrigin == ENSURE_REQUIREMENTS &&
              !shared.contains(s.pipelinedReuseKey) &&
              s.outputPartitioning.isInstanceOf[HashPartitioning] =>
            val hp = s.outputPartitioning.asInstanceOf[HashPartitioning]
            val rawBytes = estimatedPlanBytes(s.child)
            val effBytes = s.child match {
              case pAgg: HashAggregateExec
                  if !pAgg.isStreaming && pAgg.groupingExpressions.size == 1 =>
                pAgg.groupingExpressions.head match {
                  case cntAttr: Attribute =>
                    pAgg.child match {
                      case fAgg: HashAggregateExec
                          if !fAgg.isStreaming &&
                             fAgg.resultExpressions.exists {
                               case al @ Alias(ae: AggregateExpression, _)
                                   if al.exprId == cntAttr.exprId =>
                                 ae.aggregateFunction.isInstanceOf[
                                   org.apache.spark.sql.catalyst.expressions.aggregate.Count]
                               case _ => false
                             } =>
                        val inBytes = estimatedPlanBytes(fAgg.child)
                        val maxDistinctCounts =
                          BigInt(math.sqrt(math.max(1.0, inBytes.toDouble / 4.0)).toLong + 2L)
                        rawBytes.min(maxDistinctCounts * 32)
                      case _ => rawBytes
                    }
                  case _ => rawBytes
                }
              case _ => rawBytes
            }
            val width = smallStageWidth(effBytes, hp.numPartitions)
            if (width < hp.numPartitions) {
              val updated = s.copy(outputPartitioning = hp.copy(numPartitions = width))
              updated.copyTagsFrom(s)
              updated.copyPipelinedTransportStateFrom(s)
              a.withNewChildren(Seq(updated))
            } else a
          case _ => a
        }
      case _ => child
    }
    plan.transformUp {
      case outer: ShuffleExchangeExec if outer.shuffleOrigin == ENSURE_REQUIREMENTS &&
          !shared.contains(outer.pipelinedReuseKey) =>
        outer.mapChildren(resize)
    }
  }

  private def compactAggregateShuffles(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Concat, NamedExpression, Substring}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Final, Partial}
    import org.apache.spark.sql.catalyst.optimizer.BuildRight
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
    import org.apache.spark.sql.execution.window.{Partial => PartialRank, WindowGroupLimitExec}

    lazy val shared = plan.collect {
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => s.pipelinedReuseKey
    }.toSet

    // When the label is used only for grouping, a one-to-one dimension can
    // be represented by its key offset. Use only enforced row predicates for
    // the probe bounds, never sampled statistics or pushed scan predicates.
    def packedFrequency(f: HashAggregateExec, s: ShuffleExchangeExec,
        hp: HashPartitioning, project: SparkPlan): Option[SparkPlan] = {
      import org.apache.spark.sql.catalyst.expressions.{Add, ShiftLeft, ShiftRight, Subtract}

      def conjuncts(e: Expression): Seq[Expression] = e match {
        case And(l, r) => conjuncts(l) ++ conjuncts(r)
        case other => Seq(other)
      }

      // Domain pushdown can add a filter above the original predicates.
      // They are fused later, after the private shuffle has been planned.
      def predicates(node: SparkPlan): Seq[Expression] = node match {
        case FilterExec(condition, child) => conjuncts(condition) ++ predicates(child)
        case _ => Nil
      }

      project match {
        case ProjectExec(_, j: BroadcastHashJoinExec) if j.leftKeys.size == 1 &&
            j.rightKeys.size == 1 && j.left.outputSet.intersect(j.right.outputSet).isEmpty =>
          for {
            fk <- j.leftKeys.headOption.collect { case a: Attribute if a.dataType == LongType => a }
            key <- j.rightKeys.headOption.collect {
              case a: Attribute if a.dataType == LongType => a
            }
            probe <- project.output.find(j.left.outputSet.contains) if probe.dataType == LongType
            label <- project.output.find(j.right.outputSet.contains)
            if isIntegralOrDateType(label.dataType) &&
              !f.resultExpressions.exists(_.references.contains(label))
            stage <- unwrapMaterializedBroadcastStage(j.right)
            // Treat reused and original stages alike so identical subqueries
            // retain the same shuffle and can share the frequency counts.
            exchange <- completedBroadcast(stage)
            batch <- completedBatch(exchange)
            index = stage.output.indexWhere(_.semanticEquals(key))
            domain <- extractBroadcastKeyDomain(stage, index, LongType).map(_._2)
            if domain.unique && domain.isDenseRange && domain.nonNullCount > 1 &&
              domain.nonNullCount == batch.numRows
            bits = Integer.SIZE - Integer.numberOfLeadingZeros(domain.nonNullCount - 1)
            terms = predicates(j.left)
            if terms.exists(_.semanticEquals(GreaterThanOrEqual(fk, Literal(domain.minLong)))) &&
              terms.exists(_.semanticEquals(LessThanOrEqual(fk, Literal(domain.maxLong))))
            if terms.exists {
              case GreaterThanOrEqual(a, Literal(v: Long, LongType)) =>
                a.semanticEquals(probe) && v >= 0
              case _ => false
            } && terms.exists {
              case LessThanOrEqual(a, Literal(v: Long, LongType)) =>
                a.semanticEquals(probe) && v <= (Int.MaxValue >> bits)
              case _ => false
            }
            labels <- extractBroadcastKeyDomain(stage,
              stage.output.indexWhere(_.semanticEquals(label)), label.dataType).map(_._2)
            if labels.unique && labels.nonNullCount == domain.nonNullCount
          } yield {
            // The low bits distinguish labels. The remaining non-sign bits
            // recover the original probe without carrying a second column.
            val offset = Subtract(fk, Literal(domain.minLong))
            val packed = Cast(Add(ShiftLeft(probe, Literal(bits)), offset), IntegerType)
            val code = Alias(packed, "_frequency_pair")()
            val grouped = Seq(code.toAttribute)
            val shuffle = s.copy(outputPartitioning = hp.copy(expressions = grouped),
              child = ProjectExec(Seq(code), j.left))
            shuffle.copyTagsFrom(s)
            shuffle.copyPipelinedTransportStateFrom(s)
            val decoded = Cast(ShiftRight(code.toAttribute, Literal(bits)), LongType)
            val output = f.resultExpressions.map {
              case a: Attribute if a.semanticEquals(probe) =>
                Alias(decoded, a.name)(a.exprId, a.qualifier, Some(a.metadata))
              case e => e.transformDown {
                case a: Attribute if a.semanticEquals(probe) => decoded
              }.asInstanceOf[NamedExpression]
            }
            f.copy(groupingExpressions = grouped, requiredChildDistributionExpressions =
              Some(grouped), resultExpressions = output, child = shuffle)
          }
        case _ => None
      }
    }

    // A frequency test over a probe key and a dimension value often sees
    // nearly unique pairs locally. Send just the keys, not a Long count for
    // every pair. The reducer still sees every occurrence, including nulls.
    def frequencyCount(f: HashAggregateExec, tested: Attribute): SparkPlan = {
      def countsRows(a: HashAggregateExec): Boolean = a.aggregateExpressions match {
        case Seq(AggregateExpression(Count(Seq(Literal(1, IntegerType))), _, false, None, _)) =>
          !a.isStreaming
        case _ => false
      }
      def projectedPair(p: HashAggregateExec): Boolean = p.child match {
        case ProjectExec(cols, j: BroadcastHashJoinExec)
            if j.joinType == Inner && j.buildSide == BuildRight && !j.isSkewJoin &&
              j.condition.isEmpty && cols.size == 2 && cols.forall(_.isInstanceOf[Attribute]) =>
          val keys = AttributeSet(p.groupingExpressions)
          keys.size == 2 && keys == p.child.outputSet &&
            keys.intersect(j.left.outputSet).size == 1 &&
            keys.intersect(j.right.outputSet).size == 1
        case _ => false
      }
      f.child match {
        case s @ ShuffleExchangeExec(hp: HashPartitioning, p: HashAggregateExec, _, _, true)
            if f.groupingExpressions.size == 2 && f.groupingExpressions == p.groupingExpressions &&
              hp.expressions == p.groupingExpressions &&
              f.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
              countsRows(f) && countsRows(p) && f.aggregateExpressions.head.mode == Final &&
              p.aggregateExpressions.head.mode == Partial &&
              f.resultExpressions.exists {
                case a @ Alias(v: Attribute, _) => a.toAttribute.semanticEquals(tested) &&
                  f.aggregateAttributes.exists(_.semanticEquals(v))
                case _ => false
              } && projectedPair(p) && !shared.contains(s.pipelinedReuseKey) =>
          val count = f.aggregateExpressions.head.copy(mode = Complete)
          val complete = f.copy(aggregateExpressions = Seq(count), initialInputBufferOffset = 0,
            child = s.withNewChildren(Seq(p.child)))
          packedFrequency(complete, s, hp, p.child).getOrElse(complete)
        case _ => f
      }
    }

    // For a rollup below a partial rank, carry small dimension values through
    // the private aggregate shuffle at their proven width. Never use sampled
    // scan statistics here: the exact broadcast supplying the key is required.
    case class Encoding(key: Attribute, encoded: Alias, decode: Expression)

    val openedHostBatches = new java.util.IdentityHashMap[
      org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch,
      org.apache.spark.sql.vectorized.ColumnarBatch]()

    def withSharedHostBatch[T](
        data: org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch)(
        fn: org.apache.spark.sql.vectorized.ColumnarBatch => T): T = {
      var cb = openedHostBatches.get(data)
      if (cb == null) {
        cb = data.hostBatch
        openedHostBatches.put(data, cb)
      }
      fn(cb)
    }

    // For fixed-width identifiers keep only the varying middle. Verify every
    // byte: substring indexes characters, and the grouping must remain binary.
    def identifier(exchange: SparkPlan, index: Int, source: Attribute,
        out: Attribute): Option[Encoding] = {
      val batch = exchange match {
        case b: GpuBroadcastExchangeExec if b.relationFuture.isDone => completedBatch(b)
        case _ => None
      }
      batch.filter(_.numRows <= BroadcastKeyDomain.MaxDistinctValues).flatMap { data =>
        withSharedHostBatch(data) { cb =>
          val col = cb.column(index)
          val values = (0 until cb.numRows()).filterNot(col.isNullAt)
          val minSavings = 8
          val maxWidth = 128
          values.headOption.flatMap { first =>
            val base = col.getUTF8String(first)
            val width = base.numBytes()
            var start = width
            var end = 0
            val valid = width > minSavings && width <= maxWidth && values.forall { row =>
              val value = col.getUTF8String(row)
              value.numBytes() == width && (0 until width).forall { i =>
                val byte = value.getByte(i)
                if (byte != base.getByte(i)) {
                  start = math.min(start, i)
                  end = math.max(end, i + 1)
                }
                byte >= 0
              }
            }
            if (valid && end > start && width - (end - start) >= minSavings) {
              val key = AttributeReference("_compact_" + out.name, StringType, out.nullable)()
              val prefix = Literal(base.toString.substring(0, start))
              val suffix = Literal(base.toString.substring(end))
              val middle = Substring(source, Literal(start + 1), Literal(end - start))
              Some(Encoding(key, Alias(middle, key.name)(), Concat(Seq(prefix, key, suffix))))
            } else {
              None
            }
          }
        }
      }
    }

    // Borrow a non-null string only while the broadcast host batch is open. Copy
    // dictionary entries that survive the scan, never the repeated occurrences.
    def broadcastString(col: org.apache.spark.sql.vectorized.ColumnVector, row: Int):
        org.apache.spark.unsafe.types.UTF8String = {
      import org.apache.spark.unsafe.types.UTF8String
      col match {
        case host: com.nvidia.spark.rapids.RapidsHostColumnVector =>
          val base = host.getBase
          val start = base.getStartListOffset(row)
          val length = (base.getEndListOffset(row) - start).toInt
          if (length == 0) UTF8String.EMPTY_UTF8
          else UTF8String.fromAddress(null, base.getData.getAddress + start, length)
        case _ => col.getUTF8String(row)
      }
    }

    // Retain one dictionary per repeated string key. Check the entire materialized
    // broadcast, including duplicates, before using a hash as a grouping key.
    def dictionary(exchange: SparkPlan, index: Int, source: Attribute,
        out: Attribute): Option[Encoding] = {
      import org.apache.spark.sql.catalyst.expressions.{BitwiseAnd, BitwiseXor, GetArrayItem,
        If, Murmur3Hash, Murmur3HashFunction, ShiftRightUnsigned}
      import org.apache.spark.sql.catalyst.util.GenericArrayData
      import org.apache.spark.sql.types.ArrayType
      import org.apache.spark.unsafe.types.UTF8String

      val maxBroadcastBytes = 32L << 20
      val maxValueBytes = 128
      val maxKeys = 1024
      val batch = exchange match {
        case b: GpuBroadcastExchangeExec if b.relationFuture.isDone =>
          completedBatch(b, 2 * MAX_BCAST_DOMAIN_ROWS)
        case _ => None
      }
      batch.filter(_.dataLen <= maxBroadcastBytes).flatMap { data =>
        val cachedOpt = broadcastDictCache.synchronized {
          Option(broadcastDictCache.get(data)).flatMap(_.get(index))
        }
        val specOpt: Option[CachedDictSpec] = cachedOpt.getOrElse {
          val computed: Option[CachedDictSpec] =
            withSharedHostBatch(data) { cb =>
              val col = cb.column(index)
              val rowsPerSlice = 32768
              val nRows = cb.numRows()
              val slices = math.max(1, (nRows + rowsPerSlice - 1) / rowsPerSlice)
              val parts = Array.fill(slices)(mutable.HashSet.empty[UTF8String])
              def scan(slice: Int): Boolean = {
                val localSet = parts(slice)
                val end = math.min(nRows, (slice + 1) * rowsPerSlice)
                var i = slice * rowsPerSlice
                var ok = true
                while (i < end && ok) {
                  if (!col.isNullAt(i)) {
                    val value = broadcastString(col, i)
                    if (value.numBytes() > maxValueBytes) {
                      ok = false
                    } else {
                      if (!localSet.contains(value)) localSet.add(value.copy())
                      if (localSet.size > maxKeys) ok = false
                    }
                  }
                  i += 1
                }
                ok
              }
              val valid = scan(0) && (slices == 1 ||
                java.util.stream.IntStream.range(1, slices).parallel().allMatch(i => scan(i)))
              val keys = parts.head
              val complete = valid && parts.iterator.drop(1).forall { part =>
                keys ++= part
                keys.size <= maxKeys
              }
              if (!complete || keys.isEmpty) {
                None
              } else {
                val (size, dt) = if (keys.size <= 16) (128, ByteType) else (4096, ShortType)
                val mask = size - 1
                val buckets = if (keys.size <= 128) 1 else 256
                val shift = Integer.numberOfTrailingZeros(size)
                val keyArr = keys.toArray
                def place(seed: Int): Option[CachedDictSpec] = {
                  val entries = new Array[Any](size)
                  val offsets = Array.fill[Any](buckets)(0)
                  val groups = keyArr.map { value =>
                    val hash = Murmur3HashFunction.hash(value, StringType, seed).toInt
                    hash -> value
                  }.groupBy { case (hash, _) => (hash >>> shift) & (buckets - 1) }
                  val placed = groups.toSeq.sortBy { case (_, group) => -group.size }.forall {
                    case (bucket, group) =>
                      val slots = group.map { case (hash, value) => (hash & mask) -> value }
                      slots.map(_._1).distinct.size == slots.size &&
                        (0 until buckets).find { delta =>
                          slots.forall { case (i, _) => entries(i ^ delta) == null }
                        }.exists { delta =>
                          offsets(bucket) = delta
                          slots.foreach { case (i, value) => entries(i ^ delta) = value }
                          true
                        }
                  }
                  Option.when(placed)(
                    CachedDictSpec(dt, seed, mask, shift, buckets, offsets, entries))
                }
                (0 until 32).iterator.flatMap(place).nextOption()
              }
            }
          broadcastDictCache.synchronized {
            val prev = Option(broadcastDictCache.get(data)).getOrElse(Map.empty)
            broadcastDictCache.put(data, prev.updated(index, computed))
          }
          computed
        }
        specOpt.map { spec =>
          val hash = Murmur3Hash(Seq(source), spec.seed)
          val low = BitwiseAnd(hash, Literal(spec.mask))
          val slot = if (spec.buckets == 1) low else {
            val bucket = BitwiseAnd(ShiftRightUnsigned(hash, Literal(spec.shift)),
              Literal(spec.buckets - 1))
            val table = Literal(new GenericArrayData(spec.offsets), ArrayType(IntegerType))
            BitwiseXor(low, GetArrayItem(table, bucket, failOnError = false))
          }
          val key = AttributeReference("_dict_" + out.name, spec.dt, out.nullable)()
          val code = If(IsNotNull(source), Cast(slot, spec.dt), Literal.create(null, spec.dt))
          val values = Literal(new GenericArrayData(spec.entries), ArrayType(StringType))
          val decode = GetArrayItem(values, Cast(key, IntegerType), failOnError = false)
          Encoding(key, Alias(code, key.name)(), decode)
        }
      }
    }

    def encoding(node: SparkPlan, key: Attribute, out: Attribute,
        repeated: Boolean): Option[Encoding] = node match {
      case p: ProjectExec if p.outputSet.size == p.output.size && p.projectList.exists {
          case a: Attribute => a.semanticEquals(key)
          case _ => false
        } => encoding(p.child, key, out, repeated)
      case j: BroadcastHashJoinExec if j.joinType == Inner && j.buildSide == BuildRight &&
          !j.isSkewJoin && j.left.outputSet.intersect(j.right.outputSet).isEmpty =>
        if (j.left.outputSet.contains(key)) {
          encoding(j.left, key, out, repeated)
        } else {
          val index = j.right.output.indexWhere(_.semanticEquals(key))
          unwrapMaterializedBroadcastStage(j.right).flatMap { stage =>
            if (index < 0 || j.right.output(index).dataType != key.dataType) {
              None
            } else if (key.dataType == StringType) {
              if (repeated) dictionary(stage.plan, index, key, out)
              else stage.plan match {
                case b: GpuBroadcastExchangeExec if b.relationFuture.isDone &&
                    completedBatch(b).exists(_.numRows > 128) =>
                  dictionary(b, index, key, out).orElse(identifier(b, index, key, out))
                case other => identifier(other, index, key, out)
              }
            } else {
              extractBroadcastKeyDomain(stage, index, LongType).map(_._2).filter(d =>
                d.nonNullCount > 0 && d.minLong >= Short.MinValue &&
                  d.maxLong <= Short.MaxValue).map { d =>
                val dt = if (d.minLong >= Byte.MinValue && d.maxLong <= Byte.MaxValue) {
                  ByteType
                } else {
                  ShortType
                }
                val attr = AttributeReference("_compact_" + out.name, dt, out.nullable)()
                Encoding(attr, Alias(Cast(key, dt), attr.name)(), Cast(attr, LongType))
              }
            }
          }
        }
      case _ => None
    }

    // A unique label can use the build key as its grouping value. Check both
    // columns on the actual broadcast. Duplicate IDs would multiply rows when
    // restoring the label, and duplicate labels would split a group.
    case class Lookup(join: BroadcastHashJoinExec, input: ProjectExec,
        output: Attribute, code: Encoding)

    def lookup(child: SparkPlan, source: Attribute, out: Attribute): Option[Lookup] = {
      import org.apache.spark.sql.catalyst.expressions.{If, XXH64}
      import org.apache.spark.util.collection.OpenHashSet

      child match {
        case p @ ProjectExec(cols, j: BroadcastHashJoinExec)
            if j.joinType == Inner && j.buildSide == BuildRight && !j.isSkewJoin &&
              j.right.outputSet.contains(source) && j.right.outputSet.size == j.right.output.size &&
              j.left.outputSet.intersect(j.right.outputSet).isEmpty &&
              p.outputSet.size == p.output.size && cols.exists {
                case a: Attribute => a.semanticEquals(source)
                case _ => false
              } =>
          val build = j.right
          val labelIndex = build.output.indexWhere(_.semanticEquals(source))
          val maxBytes = 32L << 20
          for {
            id <- j.rightKeys match {
              case Seq(a: Attribute) if a.dataType == LongType && build.outputSet.contains(a) =>
                Some(a)
              case _ => None
            }
            stage <- unwrapMaterializedBroadcastStage(build)
            exchange <- Option(stage.plan).collect { case b: GpuBroadcastExchangeExec => b }
            batch <- completedBatch(exchange, 2 * MAX_BCAST_DOMAIN_ROWS)
            if batch.dataLen <= maxBytes && batch.numRows > 128
            idIndex = build.output.indexWhere(_.semanticEquals(id))
            if {
              val cachedPair = broadcastUniquePairCache.synchronized {
                Option(broadcastUniquePairCache.get(batch)).flatMap(_.get((idIndex, labelIndex)))
              }
              cachedPair.getOrElse {
                val ok = withSharedHostBatch(batch) { cb =>
                  val ids = cb.column(idIndex)
                  val labels = cb.column(labelIndex)
                  val capacity = 2 * cb.numRows()
                  val seen = new OpenHashSet[Long](capacity)
                  val keys = new OpenHashSet[Int](capacity)
                  (0 until cb.numRows()).forall { row =>
                    !ids.isNullAt(row) && {
                      val idVal = ids.getLong(row)
                      idVal.isValidInt && keys.addWithoutResize(idVal.toInt) < 0
                    } && (labels.isNullAt(row) || {
                      val label = broadcastString(labels, row)
                      seen.addWithoutResize(XXH64.hashUTF8String(label, 0L)) < 0
                    })
                  } && seen.size > 128
                }
                broadcastUniquePairCache.synchronized {
                  val prev = Option(broadcastUniquePairCache.get(batch)).getOrElse(Map.empty)
                  broadcastUniquePairCache.put(batch, prev.updated((idIndex, labelIndex), ok))
                }
                ok
              }
            }
          } yield {
            val key = AttributeReference("_lookup_" + out.name, IntegerType, nullable = true)()
            val value = If(IsNotNull(source), Cast(id, IntegerType),
              Literal.create(null, IntegerType))
            val code = Encoding(key, Alias(value, key.name)(), source.withNullability(true))
            val input = if (p.outputSet.contains(id)) p else {
              p.copy(projectList = p.projectList :+ id)
            }
            Lookup(j, input, out, code)
          }
        case _ => None
      }
    }

    def compact(fin: HashAggregateExec, s: ShuffleExchangeExec, hp: HashPartitioning,
        partial: HashAggregateExec, expand: ExpandExec,
        limit: WindowGroupLimitExec): SparkPlan = {
      val keys = partial.groupingExpressions
      val sort = limit.child match {
        case s: SortExec => Some(s)
        case _ => None
      }
      val needed = sort.map(o => limit.references ++ o.references).getOrElse(limit.references)
      val candidates = expand.output.zipWithIndex.flatMap { case (out, i) =>
        val values = expand.projections.map(_(i)).filterNot {
          case Literal(null, dt) if dt == out.dataType => true
          case _ => false
        }
        values.headOption.collect {
          case a: Attribute if a.dataType == out.dataType &&
              (a.dataType == LongType || a.dataType == StringType) &&
              values.forall {
                case v: Attribute => v.semanticEquals(a)
                case _ => false
              } && keys.exists(_.semanticEquals(out)) => a
        }.map(a => (a, out, values.size > 1))
      }
      val direct = candidates.flatMap { case (a, out, repeated) =>
        encoding(expand.child, a, out, repeated).map(out.exprId -> _)
      }.toMap
      val late = candidates.iterator.collect {
        case (a, out, true) if out.dataType == StringType && out.nullable &&
            !direct.contains(out.exprId) && !needed.contains(out) && fin.outputSet.contains(out) =>
          lookup(expand.child, a, out)
      }.flatten.find(l => l.join.right.outputSet.intersect(fin.outputSet).isEmpty)
      val replacements = direct ++ late.map(l => l.output.exprId -> l.code)
      def replace(a: NamedExpression): NamedExpression =
        replacements.get(a.exprId).map(_.key).getOrElse(a)
      if (replacements.isEmpty) {
        limit
      } else {
        // Encode each verified key once. Keeping the detail keys in projection order
        // lets the GPU reduce successively shorter prefixes before expanding the rows.
        val projections = expand.projections.map(_.zip(expand.output).map { case (e, attr) =>
          replacements.get(attr.exprId).map { code =>
            if (e.isInstanceOf[Literal]) Literal.create(null, code.key.dataType)
            else code.encoded.toAttribute
          }.getOrElse(e)
        })
        val aliases = replacements.values.map(_.encoded).map(a => a.exprId -> a).toMap
        val required = projections.flatten.flatMap(_.references).distinctBy(_.exprId)
        val child = late.map(_.input).getOrElse(expand.child)
        val project = ProjectExec(required.map(a => aliases.getOrElse(a.exprId, a)), child)
        val input = expand.copy(projections = projections, output = expand.output.map(a =>
          replacements.get(a.exprId).map(_.key).getOrElse(a)), child = project)
        val grouped = keys.map(replace)
        val next = partial.copy(groupingExpressions = grouped,
          resultExpressions = partial.resultExpressions.map(replace), child = input)
        val shuffle = s.copy(outputPartitioning = hp.copy(expressions = grouped), child = next)
        shuffle.copyTagsFrom(s)
        shuffle.copyPipelinedTransportStateFrom(s)
        // Decode only the inputs to the ranking operation before the limit.
        // Project the remaining labels on the smaller set of surviving rows.
        def restore(e: NamedExpression): NamedExpression = {
          replacements.get(e.exprId).map { code =>
            Alias(code.decode, e.name)(e.exprId, e.qualifier, Some(e.metadata))
          }.getOrElse(e)
        }
        val output = fin.resultExpressions.map { e =>
          if (needed.contains(e.toAttribute)) restore(e) else replace(e)
        }
        val aggregate = fin.copy(groupingExpressions = grouped,
          requiredChildDistributionExpressions = Some(grouped),
          resultExpressions = output, child = shuffle)
        val ranked = limit.copy(child = sort.map(_.copy(child = aggregate)).getOrElse(aggregate))
        val restored = late.map { l =>
          // Reuse the completed build. The outer join retains both NULL labels
          // and subtotal rows where Expand replaced the key with NULL.
          l.join.copy(leftKeys = Seq(Cast(l.code.key, LongType)),
            joinType = org.apache.spark.sql.catalyst.plans.LeftOuter, condition = None,
            left = ranked)
        }.getOrElse(ranked)
        val projected = fin.output.map { a =>
          if (needed.contains(a)) a else restore(a)
        }
        if (projected.forall(_.isInstanceOf[Attribute])) ranked
        else ProjectExec(projected, restored)
      }
    }

    def rewrite(node: SparkPlan, limit: WindowGroupLimitExec): SparkPlan = node match {
      case f: HashAggregateExec if !f.isStreaming &&
          f.aggregateExpressions.map(_.mode) == Seq(Final) && f.resultExpressions.forall {
            case _: Attribute => true
            case Alias(a: Attribute, _) => f.aggregateAttributes.exists(_.semanticEquals(a))
            case _ => false
          } =>
        f.child match {
          case s @ ShuffleExchangeExec(hp: HashPartitioning, p: HashAggregateExec, _, _, true)
              if !p.isStreaming && p.aggregateExpressions.map(_.mode) == Seq(Partial) &&
                p.groupingExpressions == f.groupingExpressions &&
                hp.expressions == p.groupingExpressions &&
                p.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
                p.groupingExpressions.lastOption.exists(_.name == "_set_ordinal") &&
                p.resultExpressions.forall(_.isInstanceOf[Attribute]) &&
                !shared.contains(s.pipelinedReuseKey) =>
            p.child match {
              case e: ExpandExec if e.outputSet.size == e.output.size &&
                  p.aggregateExpressions.head.references.intersect(
                    AttributeSet(p.groupingExpressions)).isEmpty =>
                compact(f, s, hp, p, e, limit)
              case _ => limit
            }
          case _ => limit
        }
      case _ => limit
    }

    try {
      plan.transformUp {
        case filter @ FilterExec(GreaterThan(tested: Attribute, Literal(_: Long, LongType)),
            f: HashAggregateExec) =>
          filter.withNewChildren(Seq(frequencyCount(f, tested)))
        case s: ShuffleExchangeExec if s.child.isInstanceOf[WindowGroupLimitExec] &&
            s.child.asInstanceOf[WindowGroupLimitExec].mode == PartialRank =>
          val limit = s.child.asInstanceOf[WindowGroupLimitExec]
          val child = limit.child match {
            case sort: SortExec => sort.child
            case other => other
          }
          s.withNewChildren(Seq(rewrite(child, limit)))
      }
    } finally {
      import com.nvidia.spark.rapids.RapidsPluginImplicits._
      val it = openedHostBatches.values().iterator()
      val buf = mutable.ArrayBuffer.empty[org.apache.spark.sql.vectorized.ColumnarBatch]
      while (it.hasNext) {
        buf += it.next()
      }
      openedHostBatches.clear()
      buf.safeClose()
    }
  }

  // Pipelined reductions have no map statistics for AQE to coalesce. For a
  // terminal top-k, a tiny broadcast supplying the entire grouping tuple
  // bounds the number of distinct groups independently of the probe size.
  private def coalesceLookupGroups(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial}
    import org.apache.spark.sql.catalyst.optimizer.BuildLeft
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
    import org.apache.spark.sql.execution.window.WindowExec

    val stageGroups = StreamingStageGroup.enabled(plan.conf)
    // Allow a wider lookup only for bounded groups; retain the 4 MiB limit
    // on the separate single-reader path.
    val lookupLimit: BigInt = if (stageGroups) 16L * 1024 * 1024 else TINY_BCAST_JOIN_SORT_MAX_BYTES

    // The product of build-side tuple counts bounds the number of final groups,
    // even when a lookup contains duplicate keys. Stop at any probe-sourced key.
    def lookupBound(node: SparkPlan, keys: AttributeSet): Option[BigInt] = node match {
      case ProjectExec(cols, child) if keys.subsetOf(AttributeSet(cols.collect {
          case a: Attribute => a
        })) => lookupBound(child, keys)
      case j: BroadcastHashJoinExec if j.joinType == Inner && !j.isSkewJoin &&
          j.left.outputSet.intersect(j.right.outputSet).isEmpty =>
        val (build, probe) = if (j.buildSide == BuildLeft) (j.left, j.right) else (j.right, j.left)
        val fromBuild = keys.intersect(build.outputSet)
        val remaining = keys -- fromBuild
        if (fromBuild.isEmpty) {
          lookupBound(probe, keys)
        } else {
          for {
            stage <- unwrapMaterializedBroadcastStage(build)
            stats = stage.getRuntimeStatistics
            if stats.sizeInBytes > 0 && stats.sizeInBytes <= lookupLimit
            rows <- stats.rowCount if rows > 0
            rest <- if (remaining.isEmpty) Some(BigInt(1)) else lookupBound(probe, remaining)
          } yield {
            // A repeated ordinal (month, quarter, etc.) can have far fewer
            // distinct values than its lookup has rows. Include a possible NULL.
            val distinct = fromBuild.toSeq match {
              case Seq(a) if isIntegralOrDateType(a.dataType) =>
                val index = build.output.indexWhere(_.semanticEquals(a))
                extractBroadcastKeyDomain(stage, index, a.dataType).flatMap { case (_, domain) =>
                  domain.exactSmallValues.map(v => rows.min(BigInt(v.size + 1))).orElse {
                    // Count the inclusive range plus NULL without overflowing Long.
                    Option.when(stageGroups && domain.nonNullCount > 0) {
                      rows.min(BigInt(domain.maxLong) - domain.minLong + 2)
                    }
                  }
                }
              case _ => None
            }
            distinct.getOrElse(rows) * rest
          }
        }
      case _ => None
    }

    def boundedGroupCardinality(p: HashAggregateExec): Option[BigInt] = {
      import java.time.LocalDate
      import org.apache.spark.sql.catalyst.expressions.{DayOfWeek, Hour, In, InSet,
        KnownFloatingPointNormalized, Minute, Month, Or, Quarter, UnaryExpression, Year}
      import org.apache.spark.sql.catalyst.plans.{Inner, LeftAnti, LeftOuter, LeftSemi, RightOuter}
      import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}
      import org.apache.spark.sql.types.BooleanType

      def splitConj(e: Expression): Seq[Expression] = e match {
        case And(l, r) => splitConj(l) ++ splitConj(r)
        case other => Seq(other)
      }

      def disjunctEqCount(e: Expression, target: Expression): Option[Int] = e match {
        case EqualTo(l, _: Literal) if l.semanticEquals(target) => Some(1)
        case EqualTo(_: Literal, r) if r.semanticEquals(target) => Some(1)
        case And(l, r) =>
          disjunctEqCount(l, target).orElse(disjunctEqCount(r, target))
        case Or(l, r) =>
          for {
            lc <- disjunctEqCount(l, target)
            rc <- disjunctEqCount(r, target)
          } yield lc + rc
        case _ => None
      }

      def unwrapNorm(e: Expression): Expression = e match {
        case Alias(ch, _) => unwrapNorm(ch)
        case KnownFloatingPointNormalized(ch) => unwrapNorm(ch)
        case u: UnaryExpression if u.prettyName == "normalizenanandzero" => unwrapNorm(u.child)
        case other => other
      }

      def exprCard(expr: Expression, node: SparkPlan, depth: Int): Option[BigInt] = {
        if (depth > 16) {
          None
        } else {
          val e = unwrapNorm(expr)
          if (e.dataType == BooleanType) {
            Some(BigInt(3))
          } else {
            e match {
              case Month(_) => Some(BigInt(13))
              case Quarter(_) => Some(BigInt(5))
              case DayOfWeek(_) => Some(BigInt(8))
              case Hour(_, _) => Some(BigInt(25))
              case Minute(_, _) => Some(BigInt(61))
              case Year(dtExpr) =>
                dtExpr match {
                  case a: Attribute =>
                    dateYearSpan(a, node, depth + 1).orElse(Some(BigInt(128)))
                  case _ => Some(BigInt(128))
                }
              case a: Attribute =>
                attrCard(a, node, depth + 1)
              case _ =>
                None
            }
          }
        }
      }

      def dateYearSpan(a: Attribute, node: SparkPlan, depth: Int): Option[BigInt] = {
        if (depth > 16) None
        else node match {
          case scan: FileSourceScanExec if scan.outputSet.contains(a) =>
            scan.relation match {
              case fs: HadoopFsRelation =>
                com.nvidia.spark.rapids.ParquetFooterStatsRule.lookupLongBounds(fs, a.name).map {
                  case (lo, hi) if hi >= lo =>
                    val yLo = LocalDate.ofEpochDay(lo).getYear
                    val yHi = LocalDate.ofEpochDay(hi).getYear
                    BigInt(math.max(1, yHi - yLo + 2))
                  case _ => BigInt(128)
                }
              case _ => None
            }
          case gScan: org.apache.spark.sql.rapids.GpuFileSourceScanExec
              if gScan.outputSet.contains(a) =>
            gScan.relation match {
              case fs: HadoopFsRelation =>
                com.nvidia.spark.rapids.ParquetFooterStatsRule.lookupLongBounds(fs, a.name).map {
                  case (lo, hi) if hi >= lo =>
                    val yLo = LocalDate.ofEpochDay(lo).getYear
                    val yHi = LocalDate.ofEpochDay(hi).getYear
                    BigInt(math.max(1, yHi - yLo + 2))
                  case _ => BigInt(128)
                }
              case _ => None
            }
          case p: com.nvidia.spark.rapids.GpuProjectExec =>
            p.projectList.collectFirst {
              case ne if ne.exprId == a.exprId => ne
            }.flatMap {
              case com.nvidia.spark.rapids.GpuAlias(inner: Attribute, _) =>
                dateYearSpan(inner, p.child, depth + 1)
              case inner: Attribute => dateYearSpan(inner, p.child, depth + 1)
              case _ => None
            }
          case ProjectExec(cols, ch) =>
            cols.collectFirst {
              case ne if ne.exprId == a.exprId => ne
            }.flatMap {
              case Alias(inner: Attribute, _) => dateYearSpan(inner, ch, depth + 1)
              case inner: Attribute => dateYearSpan(inner, ch, depth + 1)
              case _ => None
            }
          case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
            dateYearSpan(a, sqs.plan, depth + 1)
          case ReusedExchangeExec(out, ch) =>
            val idx = out.indexWhere(_.exprId == a.exprId)
            if (idx >= 0 && idx < ch.output.size) dateYearSpan(ch.output(idx), ch, depth + 1)
            else None
          case other =>
            other.children.find(_.outputSet.contains(a)).flatMap(dateYearSpan(a, _, depth + 1))
        }
      }

      def predBoundOn(preds: Seq[Expression], target: Expression): Option[BigInt] = {
        val exactBounds = preds.flatMap {
          case EqualTo(x, _: Literal) if x.semanticEquals(target) => Some(BigInt(2))
          case EqualTo(_: Literal, x) if x.semanticEquals(target) => Some(BigInt(2))
          case In(x, vals) if x.semanticEquals(target) && vals.forall(_.isInstanceOf[Literal]) =>
            Some(BigInt(vals.size + 1))
          case InSet(x, hset) if x.semanticEquals(target) =>
            Some(BigInt(hset.size + 1))
          case or: Or =>
            disjunctEqCount(or, target).map(c => BigInt(c + 1))
          case _ => None
        }
        exactBounds.minOption
      }

      def attrCard(a: Attribute, node: SparkPlan, depth: Int): Option[BigInt] = {
        if (depth > 16 || !node.outputSet.contains(a)) {
          None
        } else {
          node match {
            case FilterExec(cond, ch) =>
              val pBound = predBoundOn(splitConj(cond), a)
              val cBound = attrCard(a, ch, depth + 1)
              (pBound, cBound) match {
                case (Some(x), Some(y)) => Some(x.min(y))
                case (Some(x), None) => Some(x)
                case (None, Some(y)) => Some(y)
                case _ => None
              }
            case gp: com.nvidia.spark.rapids.GpuProjectExec =>
              gp.projectList.collectFirst {
                case ne if ne.exprId == a.exprId => ne
              }.flatMap {
                case com.nvidia.spark.rapids.GpuAlias(inner: Attribute, _) =>
                  attrCard(inner, gp.child, depth + 1)
                case inner: Attribute => attrCard(inner, gp.child, depth + 1)
                case _ => None
              }
            case gf: com.nvidia.spark.rapids.GpuFilterExecBase =>
              attrCard(a, gf.child, depth + 1)
            case gagg: com.nvidia.spark.rapids.GpuHashAggregateExec =>
              val idx = gagg.output.indexWhere(_.exprId == a.exprId)
              if (idx >= 0 && idx < gagg.groupingExpressions.size) {
                gagg.groupingExpressions(idx) match {
                  case inner: Attribute => attrCard(inner, gagg.child, depth + 1)
                  case com.nvidia.spark.rapids.GpuAlias(inner: Attribute, _) =>
                    attrCard(inner, gagg.child, depth + 1)
                  case _ => None
                }
              } else None
            case gbhj: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase
                if (gbhj.joinType == Inner || gbhj.joinType == LeftOuter ||
                    gbhj.joinType == RightOuter || gbhj.joinType == LeftSemi ||
                    gbhj.joinType == LeftAnti) =>
              val (build, probe) =
                if (gbhj.buildSide == com.nvidia.spark.rapids.GpuBuildLeft) {
                  (gbhj.left, gbhj.right)
                } else {
                  (gbhj.right, gbhj.left)
                }
              if (build.outputSet.contains(a)) attrCard(a, build, depth + 1)
              else attrCard(a, probe, depth + 1)
            case gj @ (_: com.nvidia.spark.rapids.GpuShuffledHashJoinExec |
                       _: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_]) =>
              gj.children.find(_.outputSet.contains(a)).flatMap(attrCard(a, _, depth + 1))
            case ProjectExec(cols, ch) =>
              cols.collectFirst {
                case ne if ne.exprId == a.exprId => ne
              }.flatMap {
                case Alias(inner, _) => exprCard(inner, ch, depth + 1)
                case inner: Attribute => attrCard(inner, ch, depth + 1)
                case other => exprCard(other, ch, depth + 1)
              }
            case j: BroadcastHashJoinExec
                if (j.joinType == Inner || j.joinType == LeftOuter ||
                    j.joinType == RightOuter || j.joinType == LeftSemi ||
                    j.joinType == LeftAnti) =>
              val pBound = j.condition.toSeq.flatMap(splitConj) match {
                case ps if ps.nonEmpty => predBoundOn(ps, a)
                case _ => None
              }
              val (build, probe) =
                if (j.buildSide == BuildLeft) (j.left, j.right) else (j.right, j.left)
              val subBound = if (build.outputSet.contains(a)) {
                unwrapMaterializedBroadcastStage(build).flatMap { stg =>
                  val st = stg.getRuntimeStatistics
                  st.rowCount.filter(r => r > 0 && st.sizeInBytes <= lookupLimit).map(_ + 1)
                }.orElse(attrCard(a, build, depth + 1))
              } else {
                attrCard(a, probe, depth + 1)
              }
              (pBound, subBound) match {
                case (Some(x), Some(y)) => Some(x.min(y))
                case (Some(x), None) => Some(x)
                case (None, Some(y)) => Some(y)
                case _ => None
              }
            case j @ (_: ShuffledHashJoinExec | _: SortMergeJoinExec) =>
              val condOpt = j match {
                case shj: ShuffledHashJoinExec => shj.condition
                case smj: SortMergeJoinExec => smj.condition
              }
              val pBound = condOpt.toSeq.flatMap(splitConj) match {
                case ps if ps.nonEmpty => predBoundOn(ps, a)
                case _ => None
              }
              val cBound = j.children.find(_.outputSet.contains(a))
                .flatMap(attrCard(a, _, depth + 1))
              (pBound, cBound) match {
                case (Some(x), Some(y)) => Some(x.min(y))
                case (Some(x), None) => Some(x)
                case (None, Some(y)) => Some(y)
                case _ => None
              }
            case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
              val rtRows = sqs.getRuntimeStatistics.rowCount.filter(_ >= 0)
              val cBound = attrCard(a, sqs.plan, depth + 1)
              (rtRows, cBound) match {
                case (Some(r), Some(c)) => Some((r + 1).min(c))
                case (Some(r), None) if r <= 1024 => Some(r + 1)
                case (_, other) => other
              }
            case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
              val rtRows = bqs.getRuntimeStatistics.rowCount.filter(_ >= 0)
              val cBound = attrCard(a, bqs.plan, depth + 1)
              (rtRows, cBound) match {
                case (Some(r), Some(c)) => Some((r + 1).min(c))
                case (Some(r), None) if r <= 1024 => Some(r + 1)
                case (_, other) => other
              }
            case ReusedExchangeExec(out, ch) =>
              val idx = out.indexWhere(_.exprId == a.exprId)
              if (idx >= 0 && idx < ch.output.size) attrCard(ch.output(idx), ch, depth + 1)
              else None
            case s: ShuffleExchangeExec =>
              attrCard(a, s.child, depth + 1)
            case b: BroadcastExchangeExec =>
              attrCard(a, b.child, depth + 1)
            case agg: HashAggregateExec =>
              val idx = agg.output.indexWhere(_.exprId == a.exprId)
              if (idx >= 0 && idx < agg.groupingExpressions.size) {
                exprCard(agg.groupingExpressions(idx), agg.child, depth + 1)
              } else None
            case scan: FileSourceScanExec =>
              val pBound = predBoundOn(scan.dataFilters, a)
              val statBound = scan.relation match {
                case fs: HadoopFsRelation
                    if fs.fileFormat.isInstanceOf[ParquetFileFormat] =>
                  com.nvidia.spark.rapids.ParquetFooterStatsRule
                    .lookupColumnDistinctCount(fs, a.name)
                    .filter(ndv => ndv >= 0 && ndv <= 64)
                    .map(_ + 1)
                case _ => None
              }
              (pBound, statBound) match {
                case (Some(x), Some(y)) => Some(x.min(y))
                case (Some(x), None) => Some(x)
                case (None, Some(y)) => Some(y)
                case _ => None
              }
            case c: CoalesceExec =>
              attrCard(a, c.child, depth + 1)
            case s: SortExec if !s.global =>
              attrCard(a, s.child, depth + 1)
            case gScan: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
              val pBound = predBoundOn(gScan.dataFilters, a)
              val statBound = gScan.relation match {
                case fs: HadoopFsRelation
                    if fs.fileFormat.isInstanceOf[ParquetFileFormat] =>
                  com.nvidia.spark.rapids.ParquetFooterStatsRule
                    .lookupColumnDistinctCount(fs, a.name)
                    .filter(ndv => ndv >= 0 && ndv <= 64)
                    .map(_ + 1)
                case _ => None
              }
              (pBound, statBound) match {
                case (Some(x), Some(y)) => Some(x.min(y))
                case (Some(x), None) => Some(x)
                case (None, Some(y)) => Some(y)
                case _ => None
              }
            case u: SparkPlan if u.children.size == 1 && u.children.head.outputSet.contains(a) =>
              attrCard(a, u.children.head, depth + 1)
            case _ =>
              None
          }
        }
      }

      if (p.groupingExpressions.isEmpty) {
        Some(BigInt(1))
      } else {
        val bounds = p.groupingExpressions.map(exprCard(_, p.child, 0))
        if (bounds.forall(_.isDefined)) {
          Some(bounds.flatten.foldLeft(BigInt(1))(_ * _))
        } else {
          None
        }
      }
    }

    def lookupWidth(p: HashAggregateExec): Option[Int] = {
      // Keep four reducers for partial batches: the final group count does not
      // bound how often a group occurs across distinct mapper outputs.
      val maxGroupsPerReducer = 65536
      val keys = p.groupingExpressions
      val fromLookup = if (keys.nonEmpty && keys.forall(_.isInstanceOf[Attribute])) {
        lookupBound(p.child, AttributeSet(keys)).collect {
          case groups if groups <= 4 * maxGroupsPerReducer => 4
          case groups if stageGroups && groups <= 8 * maxGroupsPerReducer => 8
        }
      } else {
        None
      }
      fromLookup.orElse {
        if (stageGroups) {
          boundedGroupCardinality(p).collect {
            case groups if groups <= 4096 => 4
          }
        } else None
      }
    }

    // Partition partial groups by a subset of their keys when this also satisfies
    // the final aggregate. Keep the window's local sort and its exact distribution.
    def alignGroups(sort: SortExec, window: WindowExec): SparkPlan = sort.child match {
      case outer @ ShuffleExchangeExec(h: HashPartitioning, f: HashAggregateExec,
          ENSURE_REQUIREMENTS, None, true)
          if !f.isStreaming && f.aggregateExpressions.forall(_.mode == Final) &&
            !reused(outer) &&
            h.expressions == window.partitionSpec &&
            h.expressions.nonEmpty &&
            h.expressions.size < f.groupingExpressions.size =>
        f.child match {
          case lower @ ShuffleExchangeExec(g: HashPartitioning, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, None, true)
              if g.numPartitions == h.numPartitions && g.expressions == f.groupingExpressions &&
                g.expressions == p.groupingExpressions && !p.isStreaming &&
                !reused(lower) &&
                p.aggregateExpressions.forall(_.mode == Partial) =>
            val groupById = f.groupingExpressions.collect {
              case a: Attribute => a.exprId -> a
            }.toMap
            val outToGroup = f.resultExpressions.flatMap {
              case a: Attribute if groupById.contains(a.exprId) =>
                Some(a.exprId -> groupById(a.exprId))
              case al @ Alias(inner: Attribute, _) if groupById.contains(inner.exprId) =>
                Some(al.exprId -> groupById(inner.exprId))
              case _ => None
            }.toMap
            val mappedInnerKeys = h.expressions.flatMap {
              case key: Attribute => outToGroup.get(key.exprId)
              case _ => None
            }.distinct
            val maxSingleKeyBytes = BigInt(8L * 1024L * 1024L * 1024L)
            val skewSafe = mappedInnerKeys.size >= 2 ||
              estimatedPlanBytes(p.child) <= maxSingleKeyBytes
            if (mappedInnerKeys.size == h.expressions.size && skewSafe) {
              val targetParts = if (h.numPartitions > 4) {
                lookupWidth(p).filter(_ < h.numPartitions).getOrElse(h.numPartitions)
              } else {
                h.numPartitions
              }
              val target = HashPartitioning(mappedInnerKeys, targetParts)
              val aligned = lower.copy(outputPartitioning = target)
              aligned.copyTagsFrom(lower)
              aligned.copyPipelinedTransportStateFrom(lower)
              val candidate = sort.withNewChildren(Seq(f.withNewChildren(Seq(aligned))))
              if (ValidateRequirements.validate(window.withNewChildren(Seq(candidate)))) {
                candidate
              } else {
                sort
              }
            } else {
              sort
            }
          case _ => sort
        }
      case _ => sort
    }

    def alignAllWindows(root: SparkPlan): SparkPlan = {
      if (root.isInstanceOf[Exchange] || root.exists(_.isInstanceOf[ReusedExchangeExec])) {
        root
      } else {
        var changed = false
        val cand = root.transformUp {
          case w: WindowExec if w.partitionSpec.nonEmpty =>
            w.child match {
              case s: SortExec if !s.global =>
                val ns = alignGroups(s, w)
                if (ns ne s) {
                  changed = true
                  w.withNewChildren(Seq(ns))
                } else {
                  w
                }
              case _ => w
            }
        }
        if (changed && ValidateRequirements.validate(cand)) cand else root
      }
    }

    def alignWindow(top: TakeOrderedAndProjectExec): SparkPlan = {
      alignAllWindows(top)
    }

    def smallLookup(child: SparkPlan, keys: Seq[Expression],
        limit: BigInt = TINY_BCAST_JOIN_SORT_MAX_BYTES): Boolean = child match {
      case ProjectExec(cols, join: BroadcastHashJoinExec)
          if join.joinType == Inner && !join.isSkewJoin &&
            join.left.outputSet.intersect(join.right.outputSet).isEmpty =>
        val build = if (join.buildSide == BuildLeft) join.left else join.right
        keys.nonEmpty && keys.forall {
          case a: Attribute => build.outputSet.contains(a) &&
            cols.exists {
              case v: Attribute => v.semanticEquals(a)
              case _ => false
            }
          case _ => false
        } && unwrapMaterializedBroadcastStage(build).exists { stage =>
          val bytes = stage.getRuntimeStatistics.sizeInBytes
          bytes > 0 && bytes <= limit
        }
      case _ => false
    }

    def partialProbe(join: BroadcastHashJoinExec): Boolean = {
      val probe = if (join.buildSide == BuildLeft) join.right else join.left
      probe match {
        case a: HashAggregateExec => !a.isStreaming && a.aggregateExpressions.nonEmpty &&
          a.aggregateExpressions.forall(_.mode == Partial)
        case _ => false
      }
    }

    def reused(s: ShuffleExchangeExec): Boolean = plan.exists {
      case ReusedExchangeExec(_, r: ShuffleExchangeExec) =>
        r.pipelinedReuseKey == s.pipelinedReuseKey
      case _ => false
    }

    def singleReducer(s: ShuffleExchangeExec): SparkPlan = {
      val single = s.copy(outputPartitioning = SinglePartition)
      single.copyTagsFrom(s)
      single.copyPipelinedTransportStateFrom(s)
      single
    }

    // Pushing a partial aggregate through a broadcast leaves the projection
    // immediately below the shuffle. The build tuple still bounds the number
    // of final groups when the projection preserves those keys.
    def finishLookup(f: HashAggregateExec): Option[SparkPlan] = f.child match {
      case s @ ShuffleExchangeExec(h: HashPartitioning,
          p @ ProjectExec(_, j: BroadcastHashJoinExec), ENSURE_REQUIREMENTS, _, true)
          if h.numPartitions > 1 && !f.isStreaming && h.expressions == f.groupingExpressions &&
            f.aggregateExpressions.forall(_.mode == Final) &&
            f.expressions.forall(_.deterministic) && partialProbe(j) &&
            smallLookup(p, h.expressions, SMALL_BCAST_AGG_SCAN_MAX_BYTES) &&
            !reused(s) =>
        Some(f.withNewChildren(Seq(singleReducer(s))))
      case _ => None
    }

    plan match {
      // A single reducer already contains every window partition. Keep the
      // local sort but remove the second, now redundant, distribution step.
      case top @ TakeOrderedAndProjectExec(_, _, _, p @ ProjectExec(_, w: WindowExec), _)
          if top.subqueriesAll.isEmpty && p.expressions.forall(_.deterministic) &&
            w.expressions.forall(_.deterministic) =>
        w.child match {
          case sort @ SortExec(_, false, outer @ ShuffleExchangeExec(
              _: HashPartitioning, f: HashAggregateExec, ENSURE_REQUIREMENTS, _, true), _)
              if !reused(outer) =>
            finishLookup(f).map { grouped =>
              val window = w.withNewChildren(Seq(sort.copy(child = grouped)))
              top.withNewChildren(Seq(p.copy(child = window)))
            }.getOrElse(alignWindow(top))
          case _ => alignWindow(top)
        }
      // AQE may already be materializing the outer exchange. Its distribution
      // is visible to other stages and must stay unchanged.
      case outer @ ShuffleExchangeExec(_: HashPartitioning, f: HashAggregateExec,
          ENSURE_REQUIREMENTS, _, false) =>
        finishLookup(f).map(g => outer.withNewChildren(Seq(g))).getOrElse(outer)

      case top @ TakeOrderedAndProjectExec(_, _, _, f: HashAggregateExec, _)
          if !f.isStreaming && top.subqueriesAll.isEmpty =>
        f.child match {
          case s @ ShuffleExchangeExec(h: HashPartitioning, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, _, true)
              if h.numPartitions > 1 && h.expressions == f.groupingExpressions &&
                f.groupingExpressions == p.groupingExpressions &&
                f.aggregateExpressions.forall(_.mode == Final) &&
                p.aggregateExpressions.forall(_.mode == Partial) &&
                !reused(s) =>
            // A tiny build supplying the complete tuple bounds distinct groups
            // independently of probe size. Otherwise retain parallelism even for
            // small estimates: a selective filter need not reduce every partition.
            val width = if (smallLookup(p.child, h.expressions)) {
              1
            } else if (h.numPartitions > 4) {
              lookupWidth(p).filter(_ < h.numPartitions).getOrElse {
                val ready = p.exists {
                  case q: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
                    q.isMaterialized
                  case _ => false
                }
                val bytes = if (ready) estimatedPlanBytes(p) else BigInt(0)
                if (bytes > 0 && bytes < 32L * 1024 * 1024) 4
                else if (bytes > 0 && bytes < 64L * 1024 * 1024) math.min(8, h.numPartitions)
                else h.numPartitions
              }
            } else {
              h.numPartitions
            }
            // Partition on the common group key, not the branch discriminator.
            // Both final aggregates then see all contributions on the same reader.
            val shared = p.child match {
              case inner: HashAggregateExec if !inner.isStreaming &&
                  inner.aggregateExpressions.forall(_.mode == Final) &&
                  h.expressions.nonEmpty &&
                  inner.groupingExpressions.size == h.expressions.size + 1 &&
                  inner.resultExpressions.size >= h.expressions.size &&
                  h.expressions.zipWithIndex.forall { case (key, i) =>
                    key.isInstanceOf[Attribute] &&
                      inner.groupingExpressions(i).semanticEquals(key) &&
                      inner.resultExpressions(i).semanticEquals(key)
                  } =>
                inner.child match {
                  case lower @ ShuffleExchangeExec(g: HashPartitioning, pre: HashAggregateExec,
                      ENSURE_REQUIREMENTS, None, true)
                      if !pre.isStreaming && pre.aggregateExpressions.forall(_.mode == Partial) &&
                        pre.child.isInstanceOf[UnionExec] &&
                        g.expressions == inner.groupingExpressions &&
                        g.expressions == pre.groupingExpressions &&
                        !reused(lower) &&
                        h.satisfies(inner.requiredChildDistribution.head) =>
                    // The union can change qualifiers on the same key. Bind
                    // the partition expression against the lower input.
                    val target = HashPartitioning(g.expressions.take(h.expressions.size), width)
                    val aligned = lower.copy(outputPartitioning = target)
                    aligned.copyTagsFrom(lower)
                    aligned.copyPipelinedTransportStateFrom(lower)
                    Some(p.copy(child = inner.copy(child = aligned)))
                  case _ => None
                }
              case _ => None
            }
            shared match {
              case Some(aligned) => top.withNewChildren(Seq(f.copy(child = aligned)))
              case None if width < h.numPartitions =>
                val resized = s.copy(outputPartitioning =
                  if (width == 1) SinglePartition else h.copy(numPartitions = width))
                resized.copyTagsFrom(s)
                resized.copyPipelinedTransportStateFrom(s)
                top.withNewChildren(Seq(f.withNewChildren(Seq(resized))))
              case None => top
            }
          case _ => finishLookup(f).map(g => top.withNewChildren(Seq(g))).getOrElse(top)
        }
      case top: TakeOrderedAndProjectExec if top.subqueriesAll.isEmpty =>
        alignWindow(top)
      case sort @ SortExec(_, true,
          outer @ ShuffleExchangeExec(outPart, f: HashAggregateExec,
            ENSURE_REQUIREMENTS, _, _), _)
          if stageGroups &&
             (outPart == SinglePartition ||
               outPart.isInstanceOf[
                 org.apache.spark.sql.catalyst.plans.physical.RangePartitioning]) &&
             !f.isStreaming && f.groupingExpressions.nonEmpty &&
             f.aggregateExpressions.forall(_.mode == Final) && !reused(outer) =>
        f.child match {
          case s @ ShuffleExchangeExec(h: HashPartitioning, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, None, _)
              if (h.numPartitions > 4 || outPart != SinglePartition) && !p.isStreaming &&
                 f.groupingExpressions == p.groupingExpressions &&
                 p.aggregateExpressions.forall(_.mode == Partial) && !reused(s) &&
                 (smallLookup(p.child, h.expressions) ||
                   boundedGroupCardinality(p).exists(_ <= 4096)) =>
            val narrowed = if (h.numPartitions > 4) {
              val n = s.copy(outputPartitioning = h.copy(numPartitions = 4))
              n.copyTagsFrom(s)
              n.copyPipelinedTransportStateFrom(s)
              n
            } else {
              s
            }
            val newOuter = if (outPart == SinglePartition) {
              outer.withNewChildren(Seq(f.withNewChildren(Seq(narrowed))))
            } else {
              val collapsed = outer.copy(
                outputPartitioning = SinglePartition,
                child = f.withNewChildren(Seq(narrowed)))
              collapsed.copyTagsFrom(outer)
              collapsed.copyPipelinedTransportStateFrom(outer)
              collapsed
            }
            val candidate = sort.copy(child = newOuter)
            if (ValidateRequirements.validate(candidate)) candidate else sort
          case _ if outPart != SinglePartition &&
              (smallLookup(f.child, f.groupingExpressions) ||
                boundedGroupCardinality(f).exists(_ <= 4096)) =>
            val collapsed = outer.copy(outputPartitioning = SinglePartition)
            collapsed.copyTagsFrom(outer)
            collapsed.copyPipelinedTransportStateFrom(outer)
            val candidate = sort.copy(child = collapsed)
            if (ValidateRequirements.validate(candidate)) candidate else sort
          case _ => sort
        }
      case _ => alignAllWindows(plan)
    }
  }

  private def elideSinglePartitionExchange(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
    import org.apache.spark.sql.catalyst.plans.{Inner, LeftAnti, LeftOuter, LeftSemi}
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.{CoalesceExec, ExpandExec, FilterExec, ProjectExec, SortExec}
    import org.apache.spark.sql.execution.adaptive.{AQEShuffleReadExec, ShuffleQueryStageExec}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
    import org.apache.spark.sql.execution.window.WindowExec

    if (plan.isInstanceOf[Exchange]) {
      return plan
    }
    def singlePart(n: SparkPlan): Boolean = n match {
      case r: AQEShuffleReadExec => r.partitionSpecs.length == 1
      case c: CoalesceExec => c.numPartitions == 1
      case sqs: ShuffleQueryStageExec => sqs.plan.outputPartitioning == SinglePartition
      case p: ProjectExec => singlePart(p.child)
      case f: FilterExec => singlePart(f.child)
      case a: HashAggregateExec if !a.isStreaming => singlePart(a.child)
      case s: SortExec if !s.global => singlePart(s.child)
      case e: ExpandExec => singlePart(e.child)
      case w: WindowExec => singlePart(w.child)
      case bhj: BroadcastHashJoinExec =>
        val jt = bhj.joinType
        if (bhj.buildSide == BuildRight &&
            (jt == Inner || jt == LeftOuter || jt == LeftSemi || jt == LeftAnti)) {
          singlePart(bhj.left)
        } else if (bhj.buildSide == BuildLeft && jt == Inner) {
          singlePart(bhj.right)
        } else {
          false
        }
      case _ => false
    }
    val hasCandidate = plan.exists {
      case ShuffleExchangeExec(SinglePartition, ch, ENSURE_REQUIREMENTS, None, _) => singlePart(ch)
      case _ => false
    }
    if (!hasCandidate) {
      return plan
    }
    val counts = scala.collection.mutable.HashMap.empty[SparkPlan, Int]
    plan.foreach {
      case s: ShuffleExchangeExec =>
        val key = s.canonicalized
        counts.update(key, counts.getOrElse(key, 0) + 1)
      case _ =>
    }
    var changed = false
    val cand = plan.transformUp {
      case ex @ ShuffleExchangeExec(SinglePartition, ch, ENSURE_REQUIREMENTS, None, _)
          if counts.getOrElse(ex.canonicalized, 0) <= 1 && singlePart(ch) =>
        changed = true
        CoalesceExec(1, ch)
    }
    if (changed && ValidateRequirements.validate(cand)) cand else plan
  }

  def applyPreOverridePlanRules(input: SparkPlan): SparkPlan = {
    if (com.nvidia.spark.rapids.GpuOverrides.isInAqeQueryStagePrep) {
      input
    } else {
      // Moving partial buffers only requires the physical join keys. Apply before
      // shuffle reuse and pipelining so both planning paths see the same probe.
      val plan = PreJoinPartialAggregate(FuseScalarAggregates.simplifyScan(input))
      val conf = plan.conf
      if (conf.adaptiveExecutionEnabled) {
        val withCollapsedSort = collapseSmallGlobalSortExchange(plan)
        val withPushedBounds = compactMembershipProbes(
          pushBroadcastKeyBoundsToScans(withCollapsedSort))
        // When AQE materializes a ShuffleQueryStageExec (e.g. CTE stageCache reuse or < 128 MiB
        // dimension stage) and runs `reOptimize`, newly planned ShuffleExchangeExec nodes in the
        // final ResultQueryStage start with `pipelined = false`. Re-run `AQEEnablePipelinedShuffle`
        // on that post-reOptimize CPU plan before `GpuOverrides` converts exchanges to GPU.
        val reenabled = if (conf.pipelinedShuffleFullPlanAQEEnabled &&
            isUcxPipelinedEligible(withPushedBounds, conf)) {
          withPushedBounds match {
            case rootEx: ShuffleExchangeExec
                if !rootEx.pipelined &&
                   rootEx.child.exists(
                     _.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec]) &&
                   rootEx.child.exists {
                     case s: ShuffleExchangeExec => !s.pipelined
                     case _ => false
                   } =>
              val strippedChild = stripTransientSortMergeJoinSortsForPipelining(rootEx.child)
              val pipedChild =
                org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle
                  .apply(strippedChild)
              val upd = rootEx.withNewChildren(Seq(pipedChild))
              upd.copyTagsFrom(rootEx)
              upd
            case _ if !withPushedBounds.isInstanceOf[Exchange] &&
                withPushedBounds.exists(
                  _.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec]) &&
                withPushedBounds.exists {
                  case s: ShuffleExchangeExec => !s.pipelined
                  case _ => false
                } =>
              val stripped = stripTransientSortMergeJoinSortsForPipelining(withPushedBounds)
              val preNarrowed = if (conf.coalesceShufflePartitionsEnabled) {
                coalesceLookupGroups(stripped)
              } else {
                stripped
              }
              org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle.apply(preNarrowed)
            case _ =>
              withPushedBounds
          }
        } else {
          withPushedBounds
        }
        val reduced = elideSinglePartitionExchange(
          if (conf.coalesceShufflePartitionsEnabled &&
              conf.pipelinedShuffleFullPlanAQEEnabled && isUcxPipelinedEligible(reenabled, conf)) {
            coalesceLookupGroups(reenabled)
          } else {
            reenabled
          })
        // Size intermediate aggregates using the predicate that will run. Applying
        // selectivity separately to stacked bounds can compound the discounts
        // below the estimator's floor and collapse a large shuffle to a few tasks.
        val sanitized = sanitizeAqePreOverridePlan(compactAggregateShuffles(reduced), conf)
        coalesceSmallAggregateStages(fuseDomainFilters(sanitized))
      } else if (PipelinedShuffleEligibility.enabled(plan, conf) ||
          isUcxPipelinedEligible(plan, conf)) {
        val withReuse = if (conf.exchangeReuseEnabled) {
          ReuseExchangeAndSubquery.reuseShufflesAndSubqueries(plan)
        } else {
          plan
        }
        val rewritten = coalesceSmallAggregateStages(EnablePipelinedShuffle.apply(withReuse))
        if (conf.exchangeReuseEnabled) {
          unwrapRegularReusedExchanges(rewritten, conf)
        } else {
          rewritten
        }
      } else if (conf.getConf(SQLConf.DISTRIBUTED_PIPELINED_SHUFFLE_ENABLED)) {
        DistributedPipelinedShuffle.apply(plan) match {
          case PipelinedShuffleResultExec(inner, ids) =>
            inner.setTagValue(gpuResultIdsTag, ids)
            inner
          case other =>
            other
        }
      } else {
        plan
      }
    }
  }

  // A global aggregate consumes its single partition to completion. A private
  // partial over scan branches needs just one reader, with no cross-job replay.
  private def privateScalarExchange(plan: SparkPlan): Option[Int] = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial}
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    def scan(p: SparkPlan): Boolean = p match {
      case _: FileSourceScanExec => true
      case p: ProjectExec => p.projectList.forall(_.deterministic) && scan(p.child)
      case f: FilterExec => f.condition.deterministic && scan(f.child)
      case _ => false
    }
    def materializedGroupedInput(p: SparkPlan): Boolean = p match {
      case r: org.apache.spark.sql.execution.adaptive.AQEShuffleReadExec =>
        r.child match {
          case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
            sqs.isMaterialized
          case _ => false
        }
      case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
        sqs.isMaterialized
      case g: HashAggregateExec =>
        !g.isStreaming && g.aggregateExpressions.forall(_.mode == Final) &&
          materializedGroupedInput(g.child)
      case p: ProjectExec =>
        p.projectList.forall(_.deterministic) && materializedGroupedInput(p.child)
      case f: FilterExec => f.condition.deterministic && materializedGroupedInput(f.child)
      case _ => false
    }
    plan match {
      case f: HashAggregateExec if !f.isStreaming && f.groupingExpressions.isEmpty &&
          f.aggregateExpressions.nonEmpty && f.aggregateExpressions.forall(_.mode == Final) &&
          f.subqueriesAll.isEmpty =>
        f.child match {
          case s @ ShuffleExchangeExec(SinglePartition, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, None, true)
              if !p.isStreaming && p.groupingExpressions.isEmpty &&
                p.aggregateExpressions.forall(_.mode == Partial) &&
                ((p.child.isInstanceOf[UnionExec] && p.child.children.forall(scan)) ||
                  materializedGroupedInput(p.child)) =>
            Some(s.pipelinedReuseKey)
          case _ => None
        }
      case _ => None
    }
  }

  /**
   * Sanitize AQE stage plans before `GpuOverrides` runs:
   * 1) Unwrap premature `ReusedSubqueryExec(SubqueryExec(AdaptiveSparkPlanExec))` created before
   *    stage materialization so concurrent stage threads do not race mutating `TreeNodeTag`s inside
   *    `GpuOverrides.probablyGpuPlan` (AQE's thread-safe `ReuseAdaptiveSubquery` still shares the
   *    materialized subquery result).
   * 2) Unwrap cross-stage or multi-consumer (`>= 2` reuse sites) `ReusedExchangeExec` nodes back to
   *    `ORIGINAL_EXCHANGE` (`pipelined = false`) so AQE materializes and shares them once via
   *    `context.stageCache` instead of spanning transient pipelined shuffles across separate jobs.
   */
  private def sanitizeAqePreOverridePlan(plan: SparkPlan, conf: SQLConf): SparkPlan = {
    val isSubStage = plan.isInstanceOf[Exchange]
    val isBroadcastStage = plan.isInstanceOf[BroadcastExchangeExec]
    val inSubqueryThread = Thread.currentThread().getName.startsWith("subquery")
    val isRapidsUcx = isUcxPipelinedEligible(plan, conf)
    val privateScalar = if (inSubqueryThread && isRapidsUcx &&
        conf.pipelinedShuffleFullPlanAQEEnabled) {
      privateScalarExchange(plan)
    } else {
      None
    }
    val localPipeKeys = mutable.HashSet.empty[Int]
    val reuseCountByKey = mutable.HashMap.empty[Int, Int]
    plan.foreach {
      case s: ShuffleExchangeExec if s.pipelined =>
        localPipeKeys += s.pipelinedReuseKey
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) if s.pipelined =>
        val k = s.pipelinedReuseKey
        reuseCountByKey.update(k, reuseCountByKey.getOrElse(k, 0) + 1)
      case _ =>
    }
    val demoteKeys = mutable.HashSet.empty[Int]
    reuseCountByKey.foreach { case (k, cnt) =>
      if (isRapidsUcx || isSubStage || !localPipeKeys.contains(k) || cnt >= 2) {
        demoteKeys += k
      }
    }

    val subqueryMemo = new java.util.IdentityHashMap[BaseSubqueryExec, BaseSubqueryExec]()
    def sanitizeSubquery(sub: BaseSubqueryExec): BaseSubqueryExec = {
      val cached = subqueryMemo.get(sub)
      if (cached != null) {
        cached
      } else {
        val res = sub match {
          case rs @ ReusedSubqueryExec(inner) =>
            val target = sanitizeSubquery(inner)
            if (target eq inner) rs else ReusedSubqueryExec(target)
          case se: SubqueryExec
              if se.child.isInstanceOf[
                org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec] =>
            se
          case other =>
            sanitizeTree(other).asInstanceOf[BaseSubqueryExec]
        }
        subqueryMemo.put(sub, res)
        res
      }
    }

    def sanitizeTree(p: SparkPlan): SparkPlan = p.transformUp {
      case s: ShuffleExchangeExec
          if s.pipelined && (isBroadcastStage ||
            (inSubqueryThread && !privateScalar.contains(s.pipelinedReuseKey)) ||
            (isSubStage && reuseCountByKey.contains(s.pipelinedReuseKey)) ||
            demoteKeys.contains(s.pipelinedReuseKey)) =>
        val regular = s.copy(pipelined = false)
        regular.copyTagsFrom(s)
        regular
      case r @ ReusedExchangeExec(_, s: ShuffleExchangeExec)
          if !s.pipelined || isSubStage || !localPipeKeys.contains(s.pipelinedReuseKey) ||
            demoteKeys.contains(s.pipelinedReuseKey) =>
        r.getTagValue(ReuseExchangeAndSubquery.ORIGINAL_EXCHANGE)
          .map { orig =>
            sanitizeTree(orig) match {
              case origS: ShuffleExchangeExec =>
                val resized = (origS.outputPartitioning, s.outputPartitioning) match {
                  case (hp: HashPartitioning, wantHp: HashPartitioning)
                      if hp.numPartitions != wantHp.numPartitions =>
                    val u = origS.copy(
                      outputPartitioning = hp.copy(numPartitions = wantHp.numPartitions))
                    u.copyTagsFrom(origS)
                    u
                  case _ => origS
                }
                if (resized.pipelined) {
                  val u = resized.copy(pipelined = false)
                  u.copyTagsFrom(resized)
                  u
                } else {
                  resized
                }
              case otherOrig => otherOrig
            }
          }
          .getOrElse(r)
      case r @ ReusedExchangeExec(_, b: BroadcastExchangeExec) =>
        r.getTagValue(ReuseExchangeAndSubquery.ORIGINAL_EXCHANGE)
          .map(sanitizeTree)
          .getOrElse(b.clone())
      case other =>
        other.transformExpressionsUp {
          case subExpr: ExecSubqueryExpression =>
            subExpr.withNewPlan(sanitizeSubquery(subExpr.plan))
        }
    }

    sanitizeTree(plan)
  }

  private def unwrapRegularReusedExchanges(plan: SparkPlan, conf: SQLConf): SparkPlan = {
    val defaultParts = conf.numShufflePartitions
    val decisionByCanonical = mutable.HashMap.empty[SparkPlan, (Boolean, Int)]
    plan.foreachWithSubqueries {
      case s: ShuffleExchangeExec =>
        val entry = (s.pipelined, s.outputPartitioning.numPartitions)
        decisionByCanonical.put(s.canonicalized, entry)
        s.outputPartitioning match {
          case hp: HashPartitioning if hp.numPartitions != defaultParts =>
            val preResize = s.copy(outputPartitioning = hp.copy(numPartitions = defaultParts))
            decisionByCanonical.put(preResize.canonicalized, entry)
          case _ =>
        }
      case _ =>
    }
    val subqueryMemo = new java.util.IdentityHashMap[BaseSubqueryExec, BaseSubqueryExec]()
    def applyDecision(s: ShuffleExchangeExec, wantPipe: Boolean, wantParts: Int): SparkPlan = {
      val resized = s.outputPartitioning match {
        case hp: HashPartitioning if hp.numPartitions != wantParts =>
          val upd = s.copy(outputPartitioning = hp.copy(numPartitions = wantParts))
          upd.copyTagsFrom(s)
          upd
        case _ => s
      }
      if (resized.pipelined == wantPipe) {
        resized
      } else if (wantPipe) {
        resized.withPipelinedShuffle
      } else {
        val upd = resized.copy(pipelined = false)
        upd.copyTagsFrom(resized)
        upd
      }
    }
    def syncUnwrapped(p: SparkPlan): SparkPlan = p.transformUp {
      case s: ShuffleExchangeExec =>
        decisionByCanonical.get(s.canonicalized) match {
          case Some((wantPipe, wantParts)) => applyDecision(s, wantPipe, wantParts)
          case None => s
        }
    }
    def unwrapSubquery(sub: BaseSubqueryExec): BaseSubqueryExec = {
      val cached = subqueryMemo.get(sub)
      if (cached != null) {
        cached
      } else {
        val res = sub match {
          case rs: ReusedSubqueryExec =>
            val target = unwrapSubquery(rs.child)
            if (target eq rs.child) rs else ReusedSubqueryExec(target)
          case other =>
            unwrapRegular(other).asInstanceOf[BaseSubqueryExec]
        }
        subqueryMemo.put(sub, res)
        res
      }
    }
    def unwrapRegular(p: SparkPlan): SparkPlan = p.transformUp {
      case r @ ReusedExchangeExec(_, e: ShuffleExchangeExec) if !e.pipelined =>
        r.getTagValue(ReuseExchangeAndSubquery.ORIGINAL_EXCHANGE)
          .map { orig =>
            syncUnwrapped(unwrapRegular(orig)) match {
              case s: ShuffleExchangeExec =>
                applyDecision(s, e.pipelined, e.outputPartitioning.numPartitions)
              case other => other
            }
          }
          .getOrElse(r)
      case other =>
        other.transformExpressionsUp {
          case sub: ExecSubqueryExpression =>
            sub.withNewPlan(unwrapSubquery(sub.plan))
        }
    }
    unwrapRegular(plan)
  }

  private def alignOutputTypes(
      reusedOutput: Seq[Attribute],
      targetOutput: Seq[Attribute]): Seq[Attribute] = {
    if (reusedOutput.length == targetOutput.length &&
        !reusedOutput.corresponds(targetOutput)((a, b) => a.dataType == b.dataType)) {
      reusedOutput.zip(targetOutput).map {
        case (c: AttributeReference, g: AttributeReference) =>
          AttributeReference(c.name, g.dataType, c.nullable, c.metadata)(c.exprId, c.qualifier)
        case (c, _) => c
      }
    } else {
      reusedOutput
    }
  }

  /**
   * Rewire `ReusedExchangeExec` leaves wrapping a pipelined CPU `ShuffleExchangeExec` to the
   * converted `GpuShuffleExchangeExec` right after `GpuOverrides` (before Spark's
   * `InsertTransitions` inspects `ReusedExchangeExec.supportsColumnar`).
   */
  private def promoteRootTopNSingleExchange(plan: SparkPlan): SparkPlan = {
    val conf = plan.conf
    if (!conf.adaptiveExecutionEnabled ||
        !conf.pipelinedShuffleFullPlanAQEEnabled ||
        !isUcxPipelinedEligible(plan, conf) ||
        !org.apache.spark.SparkContext.getActive.exists(!_.isLocal) ||
        plan.isInstanceOf[Exchange] ||
        Thread.currentThread().getName.startsWith("subquery")) {
      plan
    } else {
      def isCompletedSubquery(b: SparkPlan): Boolean = b match {
        case ReusedSubqueryExec(inner) => isCompletedSubquery(inner)
        case SubqueryExec(
            _, aqe: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec, _) =>
          aqe.isFinalPlan
        case _ => false
      }
      def canPipeTopNChild(top: com.nvidia.spark.rapids.GpuTopN,
          innerTop: com.nvidia.spark.rapids.GpuTopN): Boolean = {
        top.subqueriesAll.forall(isCompletedSubquery) &&
          (top.subqueriesAll.isEmpty ||
            !innerTop.exists(_.isInstanceOf[GpuShuffleExchangeExec]))
      }
      plan match {
        case top @ com.nvidia.spark.rapids.GpuTopN(limit, _, _, topChild, _)
            if limit > 0 =>
          topChild match {
            case ex @ GpuShuffleExchangeExec(
                com.nvidia.spark.rapids.GpuSinglePartitioning,
                innerTop: com.nvidia.spark.rapids.GpuTopN,
                ENSURE_REQUIREMENTS, _, false)
                if canPipeTopNChild(top, innerTop) =>
              top.withNewChildren(Seq(ex.withPipelinedShuffle))
            case cb @ com.nvidia.spark.rapids.GpuCoalesceBatches(
                ex @ GpuShuffleExchangeExec(
                  com.nvidia.spark.rapids.GpuSinglePartitioning,
                  innerTop: com.nvidia.spark.rapids.GpuTopN,
                  ENSURE_REQUIREMENTS, _, false), _)
                if canPipeTopNChild(top, innerTop) =>
              val newCb = cb.withNewChildren(Seq(ex.withPipelinedShuffle))
              newCb.copyTagsFrom(cb)
              top.withNewChildren(Seq(newCb))
            case _ =>
              plan
          }
        case sort @ com.nvidia.spark.rapids.GpuSortExec(_, true, sortChild, _)
            if sort.subqueriesAll.isEmpty =>
          def canPipeSortChild(innerChild: SparkPlan): Boolean = {
            !innerChild.exists(_.isInstanceOf[GpuShuffleExchangeExec]) && (
              estimatedPlanBytes(innerChild) <= BigInt(256L * 1024L * 1024L) ||
                innerChild.exists {
                  case j: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase =>
                    j.joinType == org.apache.spark.sql.catalyst.plans.Inner ||
                      j.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi
                  case _ => false
                } ||
                innerChild.collectLeaves().forall(l =>
                  l.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec] ||
                    l.isInstanceOf[ReusedExchangeExec] ||
                    estimatedPlanBytes(l) <= BigInt(256L * 1024L * 1024L)))
          }
          sortChild match {
            case ex @ GpuShuffleExchangeExec(
                com.nvidia.spark.rapids.GpuSinglePartitioning,
                innerChild,
                ENSURE_REQUIREMENTS, _, false)
                if canPipeSortChild(innerChild) =>
              sort.withNewChildren(Seq(ex.withPipelinedShuffle))
            case cb @ com.nvidia.spark.rapids.GpuCoalesceBatches(
                ex @ GpuShuffleExchangeExec(
                  com.nvidia.spark.rapids.GpuSinglePartitioning,
                  innerChild,
                  ENSURE_REQUIREMENTS, _, false), _)
                if canPipeSortChild(innerChild) =>
              val newCb = cb.withNewChildren(Seq(ex.withPipelinedShuffle))
              newCb.copyTagsFrom(cb)
              sort.withNewChildren(Seq(newCb))
            case _ =>
              plan
          }
        case _ =>
          plan
      }
    }
  }

  def rewirePipelinedReusedExchanges(
      originalPlan: SparkPlan,
      convertedPlan: SparkPlan): SparkPlan = {
    if (com.nvidia.spark.rapids.GpuOverrides.isInAqeQueryStagePrep) {
      convertedPlan
    } else {
      val candidatePlan = promoteRootTopNSingleExchange(convertedPlan)
      originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
        candidatePlan.setTagValue(gpuResultIdsTag, ids)
      }
      val gpuByReuseKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
      (candidatePlan +: candidatePlan.subqueriesAll).foreach { scope =>
        scope.foreach {
          case g: GpuShuffleExchangeExec if g.pipelined =>
            gpuByReuseKey.put(g.pipelinedReuseKey, g)
          case _ =>
        }
      }
      if (gpuByReuseKey.isEmpty) {
        candidatePlan
      } else {
        val rewired = candidatePlan.transformUpWithSubqueries {
          case r @ ReusedExchangeExec(output, s: ShuffleExchangeExec)
              if s.pipelined && gpuByReuseKey.contains(s.pipelinedReuseKey) =>
            val target = gpuByReuseKey(s.pipelinedReuseKey)
            val updated = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
            updated.copyTagsFrom(r)
            updated
        }
        val capped = capConnectedPipelinedGroups(rewired, gpuByReuseKey.keySet.toSet)
        originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
          capped.setTagValue(gpuResultIdsTag, ids)
        }
        capped
      }
    }
  }

  /**
   * Bound each connected GPU pipelined stage group's concurrent consumer task demand in cluster
   * mode when `RapidsPipelinedShuffleManager` is active (where `requiresWholeGroupSlotAdmission`
   * is false, so Spark's `EnablePipelinedShuffle.capacityLimited` skips slot budgeting).
   *
   * Because `StreamingShuffleSchedulingPolicy.prepareOffers` launches pipelined consumer tasks
   * ahead of pure producer tasks, an unbounded chain of 4+ consumer stages would occupy nearly
   * all executor task slots and starve leaf Parquet scans (or deadlock when consumer tasks exceed
   * total cluster slots). Keeping deepest exchanges pipelined first while cutting upper edges into
   * GPU-VRAM UCX segments preserves zero D2H/H2D and leaves ample slots for producer scans.
   */
  private val subStageAdmissionMemo =
    new java.util.LinkedHashMap[(Option[String], SparkPlan, Seq[SparkPlan]), Set[SparkPlan]](
      32, 0.75f, true) {
      override def removeEldestEntry(
          eldest: java.util.Map.Entry[(Option[String], SparkPlan, Seq[SparkPlan]), Set[SparkPlan]])
          : Boolean = size() > 32
    }

  private def capConnectedPipelinedGroups(plan: SparkPlan, keys: Set[Int],
      memoryOnly: Boolean = false): SparkPlan = {
    val scOpt = org.apache.spark.SparkContext.getActive
    val isRapidsPipelined = scOpt.isDefined &&
      Option(SparkEnv.get).exists { env =>
        env.pipelinedShuffleManager != null &&
          env.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]
      }
    if (!isRapidsPipelined) {
      plan
    } else {
      val sc = scOpt.get
      val clusterSlots =
        sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      // Local execution skips cluster scheduling heuristics, not memory admission.
      val checkSlots = !memoryOnly && clusterSlots > 0 && !sc.isLocal
      clusterSlotAdmissionLock.synchronized {
        val isSubStage = plan.isInstanceOf[Exchange]
        val isPostStageCreation = isSubStage ||
          plan.exists(_.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec])
        val execution = Option(sc.getLocalProperty(SQLExecution.EXECUTION_ID_KEY))
        val subMemoKeyOpt = if (checkSlots && isSubStage && execution.isDefined) {
          val pipeCanons = plan.collect {
            case g: GpuShuffleExchangeExec if g.pipelined => g.canonicalized
          }
          Some((execution, plan.canonicalized, pipeCanons))
        } else {
          None
        }
        val memoDemotedOpt = subMemoKeyOpt.flatMap(mk => Option(subStageAdmissionMemo.get(mk)))
        val demotedKeys = memoDemotedOpt match {
          case Some(demotedCanons) =>
            val ids = mutable.HashSet.empty[Int]
            (plan +: plan.subqueriesAll).foreach { scope =>
              scope.foreach {
                case g: GpuShuffleExchangeExec
                    if g.pipelined && demotedCanons.contains(g.canonicalized) =>
                  ids += g.pipelinedReuseKey
                case _ =>
              }
            }
            ids.toSet
          case None =>
            val inFlight = if (checkSlots && isPostStageCreation) {
              currentClusterInFlightConsumerTasks(keys, execution)
            } else 0
            val halfSlots = math.max(32, clusterSlots / 2)
            val (singleStageCap, chainedGroupCap) = if (isSubStage || inFlight >= halfSlots) {
              val subWaveCap = math.min(56, math.max(1, (clusterSlots * 2) / 3))
              val rem = math.max(0, subWaveCap - inFlight)
              (math.min(64, rem), math.min(64, rem))
            } else {
              val resultCap =
                math.max(1, math.min(clusterSlots - 1, math.floor(clusterSlots * 0.75).toInt))
              (resultCap, resultCap)
            }
            val reusedKeys = mutable.HashSet.empty[Int]
            (plan +: plan.subqueriesAll).foreach { scope =>
              scope.foreach {
                case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
                  reusedKeys += g.pipelinedReuseKey
                case _ =>
              }
            }
            val computed = collectDemotedKeysInTree(
              plan, singleStageCap, chainedGroupCap, reusedKeys.toSet, execution, checkSlots,
              clusterSlots)
            subMemoKeyOpt.foreach { mk =>
              val demCanons = mutable.HashSet.empty[SparkPlan]
              (plan +: plan.subqueriesAll).foreach { scope =>
                scope.foreach {
                  case g: GpuShuffleExchangeExec
                      if g.pipelined && computed.contains(g.pipelinedReuseKey) =>
                    demCanons += g.canonicalized
                  case _ =>
                }
              }
              subStageAdmissionMemo.put(mk, demCanons.toSet)
            }
            computed
        }
        if (demotedKeys.isEmpty) {
          plan
        } else {
          val regularByKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
          val rewrittenDirect = plan.transformUpWithSubqueries {
            case g: GpuShuffleExchangeExec
                if g.pipelined && demotedKeys.contains(g.pipelinedReuseKey) =>
              val regular = g.copy(pipelined = false)(g.outputPartitioning)
              regular.copyTagsFrom(g)
              regular.copyPipelinedStateFrom(g)
              regularByKey.put(g.pipelinedReuseKey, regular)
              regular
          }
          if (regularByKey.isEmpty) {
            rewrittenDirect
          } else {
            rewrittenDirect.transformUpWithSubqueries {
              case r @ ReusedExchangeExec(output, g: GpuShuffleExchangeExec)
                  if regularByKey.contains(g.pipelinedReuseKey) =>
                val target = regularByKey(g.pipelinedReuseKey)
                val updated = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
                updated.copyTagsFrom(r)
                updated
            }
          }
        }
      }
    }
  }

  private def gpuPipelinedFrontier(node: SparkPlan): Seq[Int] = node match {
    case _: org.apache.spark.sql.execution.adaptive.QueryStageExec => Nil
    case _: BroadcastExchangeLike => Nil
    case g: GpuShuffleExchangeExec =>
      if (g.pipelined) Seq(g.pipelinedReuseKey) else Nil
    case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
      if (g.pipelined) Seq(g.pipelinedReuseKey) else Nil
    case other =>
      other.children.flatMap(gpuPipelinedFrontier)
  }

  private val MAX_REASONABLE_SCAN_BYTES: BigInt = BigInt(1L << 50)
  private val DEFAULT_LEAF_SCAN_BYTES: BigInt = BigInt(64L * 1024L * 1024L)
  private val MAX_JOIN_CONSUMER_STAGES_PER_GROUP: Int = 2
  private val MAX_PIPELINED_EXCHANGES_PER_SCOPE: Int = 4

  private def countSelectiveConjuncts(
      expr: org.apache.spark.sql.catalyst.expressions.Expression): Int = {
    expr match {
      case org.apache.spark.sql.catalyst.expressions.And(l, r) =>
        countSelectiveConjuncts(l) + countSelectiveConjuncts(r)
      case org.apache.spark.sql.rapids.GpuAnd(l, r) =>
        countSelectiveConjuncts(l) + countSelectiveConjuncts(r)
      case _: com.nvidia.spark.rapids.GpuIsNotNull => 0
      case _: org.apache.spark.sql.catalyst.expressions.IsNotNull => 0
      case _: com.nvidia.spark.rapids.GpuBloomFilterMightContain |
           _: org.apache.spark.sql.catalyst.expressions.BloomFilterMightContain |
           _: org.apache.spark.sql.catalyst.expressions.DynamicPruning => 2
      case _ => 1
    }
  }

  private def scaleBySelectivity(base: BigInt, selectiveCount: Int): BigInt = {
    if (selectiveCount <= 0) {
      base
    } else if (selectiveCount == 1) {
      (base * 40) / 100
    } else if (selectiveCount == 2) {
      (base * 20) / 100
    } else if (selectiveCount == 3) {
      (base * 10) / 100
    } else {
      (base * 5) / 100
    }
  }

  /**
   * Estimate physical subtree output volume from leaf file/stage sizes rather than Catalyst's
   * unanalyzed `Join.stats.sizeInBytes` (which multiplies `left * right` into ~10^19 bytes and
   * would misclassify small joined dimensions as larger than 200+ GB fact scans).
   */
  private def estimatedPlanBytes(node: SparkPlan): BigInt = node match {
    case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
      val rt = sqs.getRuntimeStatistics.sizeInBytes
      if (rt >= 0 && rt < MAX_REASONABLE_SCAN_BYTES) rt else estimatedPlanBytes(sqs.plan)
    case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
      val rt = bqs.getRuntimeStatistics.sizeInBytes
      if (rt >= 0 && rt < MAX_REASONABLE_SCAN_BYTES) rt else estimatedPlanBytes(bqs.plan)
    case ReusedExchangeExec(_, child) =>
      estimatedPlanBytes(child)
    case g: GpuShuffleExchangeExec =>
      estimatedPlanBytes(g.child)
    case s: ShuffleExchangeExec =>
      estimatedPlanBytes(s.child)
    case b: BroadcastExchangeLike =>
      estimatedPlanBytes(b.child)
    case f: com.nvidia.spark.rapids.GpuFilterExec =>
      scaleBySelectivity(estimatedPlanBytes(f.child), countSelectiveConjuncts(f.condition))
    case f: FilterExec =>
      scaleBySelectivity(estimatedPlanBytes(f.child), countSelectiveConjuncts(f.condition))
    case p: com.nvidia.spark.rapids.GpuProjectExec =>
      val base = estimatedPlanBytes(p.child)
      val inCols = math.max(1, p.child.output.length)
      val outCols = math.max(1, p.output.length)
      if (outCols < inCols) (base * math.max(1, outCols)) / inCols else base
    case p: ProjectExec =>
      val base = estimatedPlanBytes(p.child)
      val inCols = math.max(1, p.child.output.length)
      val outCols = math.max(1, p.output.length)
      if (outCols < inCols) (base * math.max(1, outCols)) / inCols else base
    case agg: com.nvidia.spark.rapids.GpuHashAggregateExec =>
      if (agg.groupingExpressions.isEmpty) {
        BigInt(4096)
      } else if (agg.groupingExpressions.length >= 3) {
        (estimatedPlanBytes(agg.child) * 60) / 100
      } else {
        (estimatedPlanBytes(agg.child) * 35) / 100
      }
    case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
      if (agg.groupingExpressions.isEmpty) {
        BigInt(4096)
      } else if (agg.groupingExpressions.length >= 3) {
        (estimatedPlanBytes(agg.child) * 60) / 100
      } else {
        (estimatedPlanBytes(agg.child) * 35) / 100
      }
    case bhj: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase =>
      val (probePlan, buildPlan) = if (bhj.buildSide == com.nvidia.spark.rapids.GpuBuildRight) {
        (bhj.left, bhj.right)
      } else {
        (bhj.right, bhj.left)
      }
      val probe = estimatedPlanBytes(probePlan)
      def buildSelConjuncts(p: SparkPlan): Int = p match {
        case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
          buildSelConjuncts(bqs.plan)
        case ReusedExchangeExec(_, ch) =>
          buildSelConjuncts(ch)
        case f: com.nvidia.spark.rapids.GpuFilterExecBase =>
          countSelectiveConjuncts(f.condition) + f.children.map(buildSelConjuncts).sum
        case FilterExec(cond, ch) =>
          countSelectiveConjuncts(cond) + buildSelConjuncts(ch)
        case other =>
          other.children.map(buildSelConjuncts).sum
      }
      bhj.joinType match {
        case org.apache.spark.sql.catalyst.plans.LeftSemi =>
          val sel = buildSelConjuncts(buildPlan)
          if (sel > 0) scaleBySelectivity(probe, sel) else (probe * 75) / 100
        case _ =>
          (probe * 75) / 100
      }
    case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec =>
      val probe = if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildRight) {
        estimatedPlanBytes(bhj.left)
      } else {
        estimatedPlanBytes(bhj.right)
      }
      (probe * 75) / 100
    case shj: com.nvidia.spark.rapids.GpuShuffledHashJoinExec =>
      val l = estimatedPlanBytes(shj.left)
      val r = estimatedPlanBytes(shj.right)
      combineShuffledJoinBytes(shj.joinType, l, r)
    case sym: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_] =>
      val l = estimatedPlanBytes(sym.left)
      val r = estimatedPlanBytes(sym.right)
      combineShuffledJoinBytes(sym.joinType, l, r)
    case sj: org.apache.spark.sql.execution.joins.ShuffledJoin =>
      val l = estimatedPlanBytes(sj.left)
      val r = estimatedPlanBytes(sj.right)
      combineShuffledJoinBytes(sj.joinType, l, r)
    case leaf if leaf.children.isEmpty =>
      val base = leaf.logicalLink
        .map(_.stats.sizeInBytes)
        .filter(b => b > 0 && b < MAX_REASONABLE_SCAN_BYTES)
        .getOrElse(DEFAULT_LEAF_SCAN_BYTES)
      leaf match {
        case fss: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
          val dataCols = math.max(1, fss.relation.dataSchema.length)
          val reqCols = math.max(1, fss.requiredSchema.length)
          if (reqCols < dataCols) (base * reqCols) / dataCols else base
        case fss: FileSourceScanExec =>
          val dataCols = math.max(1, fss.relation.dataSchema.length)
          val reqCols = math.max(1, fss.requiredSchema.length)
          if (reqCols < dataCols) (base * reqCols) / dataCols else base
        case _ =>
          base
      }
    case other =>
      other.children.map(estimatedPlanBytes).sum
  }

  private def combineShuffledJoinBytes(
      joinType: org.apache.spark.sql.catalyst.plans.JoinType,
      leftBytes: BigInt,
      rightBytes: BigInt): BigInt = {
    joinType match {
      case org.apache.spark.sql.catalyst.plans.FullOuter =>
        leftBytes + rightBytes
      case org.apache.spark.sql.catalyst.plans.LeftOuter |
           org.apache.spark.sql.catalyst.plans.LeftExistence(_) =>
        leftBytes
      case org.apache.spark.sql.catalyst.plans.RightOuter =>
        rightBytes
      case _ =>
        val big = leftBytes.max(rightBytes)
        val small = leftBytes.min(rightBytes)
        if (small * 4 < big) (big * 65) / 100 else big
    }
  }

  private def isMaterializedQueryStage(node: SparkPlan): Boolean = node match {
    case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec => sqs.isMaterialized
    case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec => bqs.isMaterialized
    case p: org.apache.spark.sql.execution.UnaryExecNode => isMaterializedQueryStage(p.child)
    case _ => false
  }

  private def joinedStages(node: SparkPlan): Boolean = node match {
    case j @ (_: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_] |
              _: com.nvidia.spark.rapids.GpuShuffledHashJoinExec) =>
      j.children.forall(c => isMaterializedQueryStage(c) || joinedStages(c))
    case _: Exchange => false
    case p: UnaryExecNode => joinedStages(p.child)
    case _ => false
  }

  private def directJoinExchangeKeys(node: SparkPlan): Seq[Int] = node match {
    case g: GpuShuffleExchangeExec =>
      if (g.pipelined) Seq(g.pipelinedReuseKey) else Nil
    case c: com.nvidia.spark.rapids.GpuCoalesceBatches =>
      directJoinExchangeKeys(c.child)
    case c: com.nvidia.spark.rapids.GpuShuffleCoalesceExec =>
      directJoinExchangeKeys(c.child)
    case _ =>
      Nil
  }

  private[sql] def hasIndeterminateAncestor(node: SparkPlan): Boolean = node match {
    // Standard broadcasts ship a materialized host value rather than an RDD dependency,
    // whereas an admitted driverless build exposes its underlying shuffle RDD directly.
    case b: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
        if b.isMaterialized =>
      b.plan match {
        case gbe: org.apache.spark.sql.rapids.execution.GpuBroadcastExchangeExec =>
          gbe.admittedDriverlessShuffle.exists(hasIndeterminateAncestor)
        case ReusedExchangeExec(_,
            gbe: org.apache.spark.sql.rapids.execution.GpuBroadcastExchangeExec) =>
          gbe.admittedDriverlessShuffle.exists(hasIndeterminateAncestor)
        case _ => false
      }
    case g: GpuShuffleExchangeExec =>
      g.gpuOutputPartitioning.isInstanceOf[com.nvidia.spark.rapids.GpuRoundRobinPartitioning] ||
        hasIndeterminateAncestor(g.child)
    case s: ShuffleExchangeExec =>
      s.outputPartitioning
        .isInstanceOf[org.apache.spark.sql.catalyst.plans.physical.RoundRobinPartitioning] ||
        hasIndeterminateAncestor(s.child)
    case q: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
      hasIndeterminateAncestor(q.plan)
    case ReusedExchangeExec(_, child) =>
      hasIndeterminateAncestor(child)
    case other =>
      other.children.exists(hasIndeterminateAncestor)
  }

  private def collectDemotedKeysInTree(
      plan: SparkPlan,
      singleStageCap: Int,
      chainedGroupCap: Int,
      protectedReuseKeys: Set[Int],
      execution: Option[String],
      checkSlots: Boolean,
      clusterSlots: Int): Set[Int] = {
    val demoted = mutable.HashSet.empty[Int]
    val memory = Option.when(StreamingStageGroup.enabled(plan.conf)) {
      StreamingStageGroupPlanning.budget(plan)
    }
    val bcastThreshold = SQLConf.get
      .getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
      .getOrElse(SQLConf.get.autoBroadcastJoinThreshold)
    val aqeBcastCandidateCap: BigInt =
      if (bcastThreshold > 0) BigInt(bcastThreshold) * 3 else BigInt(0)

    def capScope(scopeRoot: SparkPlan): Unit = {
      def demoteJoinBuildFrontiers(node: SparkPlan): Unit = {
        node.subqueries.foreach(capScope)
        node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          case b: BroadcastExchangeLike =>
            if (hasIndeterminateAncestor(b.child)) {
              gpuPipelinedFrontier(b.child)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
            }
            demoteJoinBuildFrontiers(b.child)
          case g: GpuShuffleExchangeExec =>
            if (g.pipelined &&
                (g.gpuOutputPartitioning
                  .isInstanceOf[com.nvidia.spark.rapids.GpuRoundRobinPartitioning] ||
                  hasIndeterminateAncestor(g.child))) {
              demoted += g.pipelinedReuseKey
            } else if (g.pipelined &&
                g.outputPartitioning.numPartitions >= 16 &&
                !protectedReuseKeys.contains(g.pipelinedReuseKey) &&
                g.gpuOutputPartitioning
                  .isInstanceOf[com.nvidia.spark.rapids.shims.GpuRangePartitioning]) {
              demoted += g.pipelinedReuseKey
            }
            demoteJoinBuildFrontiers(g.child)
          case shj: com.nvidia.spark.rapids.GpuShuffledHashJoinExec =>
            val bPlan =
              if (shj.buildSide == com.nvidia.spark.rapids.GpuBuildRight) shj.right else shj.left
            gpuPipelinedFrontier(bPlan)
              .filterNot(protectedReuseKeys.contains)
              .foreach(demoted += _)
            demoteJoinBuildFrontiers(shj.left)
            demoteJoinBuildFrontiers(shj.right)
          case sym: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_] =>
            val leftKeys = gpuPipelinedFrontier(sym.left).filterNot(protectedReuseKeys.contains)
            val rightKeys = gpuPipelinedFrontier(sym.right).filterNot(protectedReuseKeys.contains)
            val leftBytes = estimatedPlanBytes(sym.left)
            val rightBytes = estimatedPlanBytes(sym.right)
            val canBcLeft = sym.joinType match {
              case org.apache.spark.sql.catalyst.plans.Inner |
                   org.apache.spark.sql.catalyst.plans.RightOuter => true
              case _ => false
            }
            val canBcRight = sym.joinType match {
              case org.apache.spark.sql.catalyst.plans.Inner |
                   org.apache.spark.sql.catalyst.plans.LeftOuter |
                   org.apache.spark.sql.catalyst.plans.LeftExistence(_) => true
              case _ => false
            }
            val preferRight = sym.joinType match {
              case org.apache.spark.sql.catalyst.plans.LeftOuter |
                   org.apache.spark.sql.catalyst.plans.LeftExistence(_) => true
              case org.apache.spark.sql.catalyst.plans.RightOuter => false
              case _ => rightBytes <= leftBytes
            }
            val (smallPlan, smallBytes, smallKeys, largePlan, largeBytes, smallCanBc) =
              if (preferRight) {
                (sym.right, rightBytes, rightKeys, sym.left, leftBytes, canBcRight)
              } else {
                (sym.left, leftBytes, leftKeys, sym.right, rightBytes, canBcLeft)
              }
            if (leftKeys.nonEmpty && rightKeys.nonEmpty) {
              smallKeys.foreach(demoted += _)
            }
            if (smallCanBc &&
                (!plan.conf.adaptiveExecutionEnabled || plan.isInstanceOf[Exchange]) &&
                aqeBcastCandidateCap > 0 &&
                !isMaterializedQueryStage(smallPlan) &&
                !joinedStages(smallPlan) && !joinedStages(largePlan) &&
                smallBytes <= aqeBcastCandidateCap) {
              directJoinExchangeKeys(smallPlan)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
              if (bcastThreshold > 0 &&
                  smallBytes <= BigInt(bcastThreshold) &&
                  largeBytes <= BigInt(4L * 1024L * 1024L * 1024L)) {
                directJoinExchangeKeys(largePlan)
                  .filterNot(protectedReuseKeys.contains)
                  .foreach(demoted += _)
              }
            }
            demoteJoinBuildFrontiers(sym.left)
            demoteJoinBuildFrontiers(sym.right)
          case s: com.nvidia.spark.rapids.GpuSortExec if !s.global =>
            if (estimatedPlanBytes(s.child) >= HEAVY_LOCAL_SORT_MIN_BYTES) {
              gpuPipelinedFrontier(s.child)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
            }
            demoteJoinBuildFrontiers(s.child)
          case other =>
            other.children.foreach(demoteJoinBuildFrontiers)
        }
      }

      if (checkSlots) {
        demoteJoinBuildFrontiers(scopeRoot)
      } else {
        scopeRoot.foreach(_.subqueries.foreach(capScope))
      }

      // 2. Bound each remaining connected pipelined component's concurrent consumer task demand
      // and cap concurrent shuffled-hash-join consumer stages per group (`<= 2`), prioritizing
      // the highest-volume fact streams (`-estimatedBytes`) so multi-hundred-GB fact spines
      // stream GPU-to-GPU while tiny post-aggregation stages cut cleanly when slots are full.
      case class PipeEdge(
          key: Int,
          producerStage: Int,
          consumerStage: Int,
          depth: Int,
          estBytes: BigInt)
      var nextStageId = 0
      val stageWidth = mutable.HashMap.empty[Int, Int]
      val stageHasShuffledJoin = mutable.HashSet.empty[Int]
      val edges = mutable.ArrayBuffer.empty[PipeEdge]

      val frozenStageKeys = mutable.HashSet.empty[Int]
      // Stage tree edges `(parentStage -> (exchangeKeyOrNeg1, childStage))` so we can compute
      // exact series-parallel DAGScheduler demand (`max(postBarrierGroup, sum(parallelSiblings))`).
      val stageChildExchanges = mutable.HashMap.empty[Int, mutable.ArrayBuffer[(Int, Int)]]

      def addStageChild(parentSt: Int, keyOrNeg1: Int, childSt: Int): Unit = {
        val buf = stageChildExchanges.getOrElseUpdate(
          parentSt, mutable.ArrayBuffer.empty[(Int, Int)])
        buf += ((keyOrNeg1, childSt))
      }

      def walk(node: SparkPlan, currentStage: Int, depth: Int, insideFrozen: Boolean): Unit = {
        node match {
          case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec
              if !sqs.isMaterialized =>
            walk(sqs.plan, currentStage, depth, insideFrozen = true)
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          case b: BroadcastExchangeLike =>
            nextStageId += 1
            val bStage = nextStageId
            walk(b.child, bStage, depth + 1, insideFrozen)
          case g: GpuShuffleExchangeExec =>
            val parts = math.max(1, g.outputPartitioning.numPartitions)
            stageWidth.update(
              currentStage, math.max(stageWidth.getOrElse(currentStage, 1), parts))
            nextStageId += 1
            val prodStage = nextStageId
            val canPipe = g.pipelined && (insideFrozen || !demoted.contains(g.pipelinedReuseKey))
            addStageChild(currentStage, if (canPipe) g.pipelinedReuseKey else -1, prodStage)
            if (canPipe) {
              if (insideFrozen) {
                frozenStageKeys += g.pipelinedReuseKey
              }
              edges += PipeEdge(
                g.pipelinedReuseKey,
                prodStage,
                currentStage,
                depth,
                estimatedPlanBytes(g.child))
            }
            walk(g.child, prodStage, depth + 1, insideFrozen)
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
            val parts = math.max(1, g.outputPartitioning.numPartitions)
            stageWidth.update(
              currentStage, math.max(stageWidth.getOrElse(currentStage, 1), parts))
          case j @ (_: com.nvidia.spark.rapids.GpuShuffledHashJoinExec |
                    _: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_]) =>
            val jParts = math.max(1, j.outputPartitioning.numPartitions)
            stageWidth.update(
              currentStage, math.max(stageWidth.getOrElse(currentStage, 1), jParts))
            stageHasShuffledJoin += currentStage
            j.children.foreach(walk(_, currentStage, depth + 1, insideFrozen))
          case u @ (_: UnionExec | _: com.nvidia.spark.rapids.GpuUnionExec) =>
            u.children.foreach(walk(_, currentStage, depth, insideFrozen))
            val sumBranchParts = u.children.map { c =>
              val cp = c.outputPartitioning.numPartitions
              if (cp > 0) cp else 64
            }.sum
            stageWidth.update(
              currentStage, math.max(stageWidth.getOrElse(currentStage, 1), sumBranchParts))
          case other =>
            val oParts = math.max(1, other.outputPartitioning.numPartitions)
            stageWidth.update(
              currentStage, math.max(stageWidth.getOrElse(currentStage, 1), oParts))
            other.children.foreach(walk(_, currentStage, depth, insideFrozen))
        }
      }

      val isFinalMaterializedBuildSpine =
        !plan.isInstanceOf[Exchange] &&
          plan.exists(_.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec]) && {
            var seenShuffledJoin = false
            var allHaveMatSide = true
            var matShuffleBytes = BigInt(0)
            def checkJoins(n: SparkPlan): Unit = n match {
              case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
                matShuffleBytes += estimatedPlanBytes(sqs)
              case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
              case j @ (_: com.nvidia.spark.rapids.GpuShuffledHashJoinExec |
                        _: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_]) =>
                seenShuffledJoin = true
                if (!j.children.exists(isMaterializedQueryStage)) {
                  allHaveMatSide = false
                }
                j.children.foreach(checkJoins)
              case other =>
                other.children.foreach(checkJoins)
            }
            checkJoins(scopeRoot)
            seenShuffledJoin && allHaveMatSide &&
              matShuffleBytes <= BigInt(10L * 1024L * 1024L * 1024L)
          }

      walk(scopeRoot, 0, 0, insideFrozen = false)
      if (edges.nonEmpty) {
        val parent = Array.tabulate(nextStageId + 1)(identity)
        val compConsumers = Array.fill(nextStageId + 1)(mutable.HashSet.empty[Int])
        val compExchangeCount = new Array[Int](nextStageId + 1)

        def find(x: Int): Int = {
          var r = x
          while (parent(r) != r) {
            parent(r) = parent(parent(r))
            r = parent(r)
          }
          r
        }

        def acceptEdge(e: PipeEdge): Unit = {
          val ru = find(e.producerStage)
          val rv = find(e.consumerStage)
          if (ru != rv) {
            parent(ru) = rv
            compConsumers(rv) ++= compConsumers(ru)
            compConsumers(ru).clear()
            compExchangeCount(rv) += compExchangeCount(ru)
            compExchangeCount(ru) = 0
          }
          compConsumers(rv) += e.consumerStage
        }

        val acceptedKeys = mutable.HashSet.empty[Int]
        val byKey = edges.groupBy(_.key)
        // Always accept already-frozen AQE keys first; reused keys still check slot capacity!
        byKey.keysIterator.filter(frozenStageKeys.contains).foreach { k =>
          acceptedKeys += k
          byKey(k).foreach(acceptEdge)
          val r = find(byKey(k).head.consumerStage)
          compExchangeCount(r) += 1
        }

        // Compute whether accepting `candidateKey` keeps every parallel sibling wave in the
        // DAGScheduler stage tree within slot capacity (`pigeonholeCap = 2/3 * chainedGroupCap`
        // = 128 on 256 cores whenever >= 3 sibling regular-shuffle branches launch concurrently,
        // e.g. TPC-DS Q11/Q4/Q23/Q75, while allowing `chainedGroupCap = 192` on <= 2 branches like
        // TPC-H Q5/Q8/Q9).
        val multiSiblingCap = math.max(64, (chainedGroupCap * 2) / 3)
        def fitsSeriesParallelSchedule(candidateKey: Int): Boolean = {
          def isPipeKey(k: Int): Boolean = k >= 0 && (k == candidateKey || acceptedKeys.contains(k))
          def activeWaveTasks(u: Int): Int = {
            val kids = stageChildExchanges.getOrElse(u, mutable.ArrayBuffer.empty)
            val pipeChildren = kids.filter { case (k, _) => isPipeKey(k) }.map(_._2)
            val selfTasks = if (pipeChildren.nonEmpty) stageWidth.getOrElse(u, 1) else 0
            selfTasks + pipeChildren.map(activeWaveTasks).sum
          }
          def collectBarrierFrontiers(u: Int, out: mutable.ArrayBuffer[Int]): Unit = {
            val kids = stageChildExchanges.getOrElse(u, mutable.ArrayBuffer.empty)
            kids.foreach { case (k, v) =>
              if (isPipeKey(k)) {
                collectBarrierFrontiers(v, out)
              } else {
                out += v
              }
            }
          }
          def checkSubtree(u: Int): (Int, Boolean) = {
            val ownWave = activeWaveTasks(u)
            if (ownWave > chainedGroupCap) {
              (ownWave, false)
            } else {
              val frontiers = mutable.ArrayBuffer.empty[Int]
              collectBarrierFrontiers(u, frontiers)
              if (frontiers.isEmpty) {
                (ownWave, true)
              } else {
                var sumSiblings = 0
                var nonZeroSiblings = 0
                var allOk = true
                var idx = 0
                while (idx < frontiers.length && allOk) {
                  val (d, ok) = checkSubtree(frontiers(idx))
                  if (!ok) {
                    allOk = false
                  } else {
                    sumSiblings += d
                    if (d > 0) nonZeroSiblings += 1
                  }
                  idx += 1
                }
                val sibCap = if (nonZeroSiblings >= 3) {
                  math.min(chainedGroupCap, multiSiblingCap)
                } else {
                  chainedGroupCap
                }
                if (!allOk || sumSiblings > sibCap) {
                  (math.max(ownWave, sumSiblings), false)
                } else {
                  (math.max(ownWave, sumSiblings), true)
                }
              }
            }
          }
          checkSubtree(0)._2
        }

        // With only one wide consumer per wave, admitting the middle of a three-hop
        // probe spine first blocks both neighbours. Prefer the disjoint outer hops
        // and keep a durable shuffle between them. Preserve fan-out and frozen edges.
        val incoming = edges.groupBy(_.consumerStage)
        val outgoing = edges.groupBy(_.producerStage)
        val cuts = edges.iterator.filter { e =>
          val width = stageWidth.getOrElse(e.consumerStage, 1)
          width > chainedGroupCap / 2 && width <= singleStageCap &&
            !protectedReuseKeys.contains(e.key) &&
            !frozenStageKeys.contains(e.key) &&
            stageHasShuffledJoin.contains(e.consumerStage) &&
            incoming.get(e.producerStage).exists { lower =>
              lower.size == 1 && stageWidth.getOrElse(lower.head.consumerStage, 1) == width
            } && outgoing.get(e.consumerStage).exists { upper =>
              upper.size == 1 && stageWidth.getOrElse(upper.head.consumerStage, 1) == width
            }
        }.map(_.key).toSet
        val candidates = byKey.keysIterator
          .filterNot(frozenStageKeys.contains)
          .toSeq
          .sortBy { k =>
            val g = byKey(k)
            val reusePri = if (protectedReuseKeys.contains(k)) 0 else if (cuts.contains(k)) 2 else 1
            (reusePri, -g.map(_.estBytes).max, -g.map(_.depth).max, k)
          }

        val maxComponentStages = mutable.HashSet.empty[Int]
        candidates.foreach { k =>
          val groupEdges = byKey(k)
          val mergedRoots = mutable.HashSet.empty[Int]
          val prospectiveConsumers = mutable.HashSet.empty[Int]
          groupEdges.foreach { e =>
            mergedRoots += find(e.producerStage)
            mergedRoots += find(e.consumerStage)
            prospectiveConsumers += e.consumerStage
          }
          var mergedExchanges = 1
          mergedRoots.foreach { r =>
            prospectiveConsumers ++= compConsumers(r)
            mergedExchanges += compExchangeCount(r)
          }
          val maxSingleStageWidth = prospectiveConsumers.iterator
            .map(s => stageWidth.getOrElse(s, 1))
            .foldLeft(1)(math.max)
          val totalConsumerTasks = prospectiveConsumers.iterator
            .map(s => stageWidth.getOrElse(s, 1))
            .sum
          val joinConsumerStages = prospectiveConsumers.count(stageHasShuffledJoin.contains)
          val maxJoinConsumers =
            if (prospectiveConsumers.exists(st =>
                stageHasShuffledJoin.contains(st) && stageWidth.getOrElse(st, 1) >= 24)) {
              if (isFinalMaterializedBuildSpine &&
                  clusterSlots - totalConsumerTasks >= 20) {
                MAX_JOIN_CONSUMER_STAGES_PER_GROUP
              } else {
                1
              }
            } else {
              MAX_JOIN_CONSUMER_STAGES_PER_GROUP
            }
          val limit =
            if (prospectiveConsumers.size <= 1) singleStageCap else chainedGroupCap
          val predictedBytes = edges.iterator.filter { e =>
            e.key == k ||
              (acceptedKeys.contains(e.key) && mergedRoots.contains(find(e.producerStage)))
          }.map(_.estBytes).sum
          // Never allow a multi-branch Union stage (`> 64` tasks, which can pack 64 tasks onto a
          // single 64-core executor and starve local producer tasks, e.g. TPC-DS Q75) to act as a
          // wide pipelined consumer stage, cap concurrent pipelined exchanges per connected
          // job subgroup to `<= MAX_PIPELINED_EXCHANGES_PER_SCOPE`, and enforce series-parallel
          // sibling wave bounds across regular shuffle boundaries.
          val schedulable = !checkSlots || (mergedExchanges <= MAX_PIPELINED_EXCHANGES_PER_SCOPE &&
            maxSingleStageWidth <= 64 &&
            totalConsumerTasks <= limit &&
            joinConsumerStages <= maxJoinConsumers &&
            fitsSeriesParallelSchedule(k))
          if (schedulable && memory.forall(_.fits(mergedExchanges, totalConsumerTasks,
              joinConsumerStages, predictedBytes))) {
            acceptedKeys += k
            groupEdges.foreach(acceptEdge)
            val newRoot = find(groupEdges.head.consumerStage)
            compExchangeCount(newRoot) = mergedExchanges
            maxComponentStages ++= prospectiveConsumers
          } else {
            demoted += k
          }
        }
        // Converted AQE exchanges need not have a logical link. Sibling stages are
        // planned before their shuffles register, so reserve their consumer slots now.
        if (checkSlots && (plan.isInstanceOf[Exchange] ||
            Thread.currentThread().getName.startsWith("subquery"))) {
          acceptedKeys.iterator.filterNot(frozenStageKeys.contains).foreach { k =>
            val tasks = stageWidth.getOrElse(byKey(k).head.consumerStage, 1)
            if (tasks >= 16) {
              pending.reserve(k, tasks, execution, System.currentTimeMillis())
            }
          }
        }
      }
    }

    capScope(plan)
    demoted.toSet
  }

  private val PIPELINED_STREAMING_COALESCE_BYTES: Long = 384L * 1024L * 1024L

  /**
   * Reconnect any `ReusedExchangeExec` whose target `GpuShuffleExchangeExec` was rebuilt during
   * transition insertion, compute exact same-scope route multiplicity and cross-scope replay
   * counts, cap post-shuffle `GpuCoalesceBatches` targets to bound reducer memory, and
   * attach `GpuPipelinedShuffleResultExec` if tagged by `DistributedPipelinedShuffle`.
   */
  def finalizePipelinedPlan(plan: SparkPlan): SparkPlan = {
    val resultIdsOpt = plan.getTagValue(gpuResultIdsTag).orElse {
      plan.children.headOption.flatMap(_.getTagValue(gpuResultIdsTag))
    }
    val synced = StreamingStageGroupPlanning.annotate(
      tuneStreamingCoalesceTargets(syncMultiplicityAndReplay(plan)))
    resultIdsOpt match {
      case Some(ids) if !synced.supportsColumnar &&
          !synced.isInstanceOf[GpuPipelinedShuffleResultExec] =>
        GpuPipelinedShuffleResultExec(synced, ids)
      case None if !synced.supportsColumnar && !synced.isInstanceOf[Exchange] &&
          !synced.isInstanceOf[GpuPipelinedShuffleResultExec] &&
          StreamingStageGroupRecovery.containsGroup(synced) =>
        GpuPipelinedShuffleResultExec(synced, Set.empty)
      case _ =>
        synced
    }
  }

  private def isDirectPipelinedGpuExchange(node: SparkPlan): Boolean = node match {
    case g: GpuShuffleExchangeExec => g.pipelined && g.usesPipelinedGPUShuffle
    case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
      g.pipelined && g.usesPipelinedGPUShuffle
    case _ => false
  }

  private def tuneStreamingCoalesceTargets(plan: SparkPlan): SparkPlan = {
    plan.transformUpWithSubqueries {
      case c @ com.nvidia.spark.rapids.GpuCoalesceBatches(
          child, com.nvidia.spark.rapids.TargetSize(sz))
          if sz > PIPELINED_STREAMING_COALESCE_BYTES && isDirectPipelinedGpuExchange(child) =>
        val updated = com.nvidia.spark.rapids.GpuCoalesceBatches(
          child, com.nvidia.spark.rapids.TargetSize(PIPELINED_STREAMING_COALESCE_BYTES))
        updated.copyTagsFrom(c)
        updated
    }
  }

  private def syncMultiplicityAndReplay(plan: SparkPlan): SparkPlan = {
    val scopes = plan +: plan.subqueriesAll
    val directExchanges = scopes.flatMap(_.collect {
      case g: GpuShuffleExchangeExec if g.pipelined => g
    })
    if (directExchanges.isEmpty) {
      plan
    } else {
      val canonicalDirectByKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
      directExchanges.foreach { g =>
        canonicalDirectByKey.getOrElseUpdate(g.pipelinedReuseKey, g)
      }
      val sameScopeReuseCount = mutable.HashMap.empty[Int, Int]
      val crossScopeReplayCount = mutable.HashMap.empty[Int, Int]
      val targetByReuseKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]

      scopes.foreach { scope =>
        val scopeDirect = scope.collect {
          case g: GpuShuffleExchangeExec if g.pipelined => g
        }
        val reused = scope.collect {
          case r @ ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined => r
        }
        reused.foreach { r =>
          val reusedChild = r.child.asInstanceOf[GpuShuffleExchangeExec]
          val target = scopeDirect.find(_.pipelinedReuseKey == reusedChild.pipelinedReuseKey)
            .orElse(scopeDirect.find(_.canonicalized == reusedChild.canonicalized))
            .orElse(canonicalDirectByKey.get(reusedChild.pipelinedReuseKey))
            .orElse(directExchanges.find(_.canonicalized == reusedChild.canonicalized))
            .getOrElse(reusedChild)
          targetByReuseKey.put(reusedChild.pipelinedReuseKey, target)
          if (scopeDirect.exists(_.pipelinedReuseKey == target.pipelinedReuseKey)) {
            sameScopeReuseCount.update(
              target.pipelinedReuseKey,
              sameScopeReuseCount.getOrElse(target.pipelinedReuseKey, 0) + 1)
          } else {
            crossScopeReplayCount.update(
              target.pipelinedReuseKey,
              crossScopeReplayCount.getOrElse(target.pipelinedReuseKey, 0) + 1)
          }
        }
      }

      directExchanges.foreach { g =>
        val key = g.pipelinedReuseKey
        g.setPipelinedReaderRouteMultiplicity(1 + sameScopeReuseCount.getOrElse(key, 0))
        g.setPipelinedSequentialReplays(crossScopeReplayCount.getOrElse(key, 0))
      }

      if (targetByReuseKey.isEmpty) {
        plan
      } else {
        plan.transformUpWithSubqueries {
          case r @ ReusedExchangeExec(output, g: GpuShuffleExchangeExec) if g.pipelined =>
            val target = targetByReuseKey.getOrElse(g.pipelinedReuseKey, g)
            if (target eq g) {
              r
            } else {
              val copied = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
              copied.copyTagsFrom(r)
              copied
            }
          case g: GpuShuffleExchangeExec if g.pipelined =>
            canonicalDirectByKey.getOrElse(g.pipelinedReuseKey, g)
        }
      }
    }
  }

  def warmupDriverOverrides(): Unit = {
    import org.apache.spark.sql.catalyst.expressions.{Alias, Ascending,
      LessThanOrEqual, Literal, SortOrder}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Partial, Sum}
    import org.apache.spark.sql.catalyst.optimizer.BuildRight
    import org.apache.spark.sql.catalyst.plans.Inner
    import org.apache.spark.sql.execution.{ExpandExec, OneRowRelationExec,
      SortExec, TakeOrderedAndProjectExec}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec,
      HashedRelationBroadcastMode}
    import org.apache.spark.sql.types.DateType
    val kAl = Alias(Literal("A"), "k")()
    val vAl = Alias(Literal(1.0), "v")()
    val dAl = Alias(Literal(1, DateType), "d")()
    val scan = ProjectExec(Seq(kAl, vAl, dAl), OneRowRelationExec())
    val kAttr = kAl.toAttribute
    val vAttr = vAl.toAttribute
    val dAttr = dAl.toAttribute
    val filt = FilterExec(LessThanOrEqual(dAttr, Literal(10, DateType)), scan)
    val proj = ProjectExec(Seq(kAttr, vAttr), filt)
    val exch = ShuffleExchangeExec(HashPartitioning(Seq(kAttr), 4), proj)
    val bcast = BroadcastExchangeExec(HashedRelationBroadcastMode(Seq(kAttr)), proj)
    val bhj = BroadcastHashJoinExec(
      Seq(kAttr), Seq(kAttr), Inner, BuildRight, None, exch, bcast)
    val sumFn = Sum(vAttr)
    val aggExp = AggregateExpression(sumFn, Partial, isDistinct = false)
    val aggAl = Alias(aggExp, "sv")()
    val hAgg = HashAggregateExec(
      None, isStreaming = false, None, Seq(kAttr), Seq(aggExp),
      sumFn.aggBufferAttributes, 0, Seq(kAttr, aggAl), bhj)
    val sort = SortExec(Seq(SortOrder(kAttr, Ascending)), global = false, child = hAgg)
    val aggAttr = aggAl.toAttribute
    val expNode = ExpandExec(Seq(Seq(kAttr, aggAttr)), Seq(kAttr, aggAttr), sort)
    val topN = TakeOrderedAndProjectExec(
      10, Seq(SortOrder(kAttr, Ascending)), Seq(kAttr, aggAttr), expNode)
    val wConf = new RapidsConf(new SQLConf())
    val transOverrides = new com.nvidia.spark.rapids.GpuTransitionOverrides()
    var wIter = 0
    var lastGpuPlan: SparkPlan = topN
    while (wIter < 24) {
      val meta = com.nvidia.spark.rapids.GpuOverrides.wrapPlan(topN, wConf, None)
      meta.tagForGpu()
      lastGpuPlan = transOverrides.optimizeCoalesce(meta.convertIfNeeded())
      wIter += 1
    }
    val _ = applyPreOverridePlanRules(prepareAqeQueryStagePrep(topN))
    val _ = StreamingStageGroupPlanning.annotate(lastGpuPlan)
    val ser = new org.apache.spark.serializer.JavaSerializer(
      new org.apache.spark.SparkConf(false)).newInstance()
    val _ = ser.serialize(lastGpuPlan)
    val lRel = org.apache.spark.sql.catalyst.plans.logical.LocalRelation(kAttr, vAttr, dAttr)
    val lFilt = org.apache.spark.sql.catalyst.plans.logical.Filter(
      org.apache.spark.sql.catalyst.expressions.LessThanOrEqual(
        dAttr, org.apache.spark.sql.catalyst.expressions.Literal(10,
          org.apache.spark.sql.types.DateType)),
      lRel)
    val lSum = org.apache.spark.sql.catalyst.expressions.Alias(
      org.apache.spark.sql.catalyst.expressions.aggregate.Sum(vAttr).toAggregateExpression(),
      "s")()
    val lAgg = org.apache.spark.sql.catalyst.plans.logical.Aggregate(
      Seq(kAttr), Seq(kAttr, lSum), lFilt)
    var cIter = 0
    while (cIter < 12) {
      val ia = IntegralAccumulation(lAgg)
      val cf = org.apache.spark.sql.catalyst.optimizer.ConstantFolding(
        org.apache.spark.sql.catalyst.optimizer.BooleanSimplification(ia))
      val _ = org.apache.spark.sql.catalyst.optimizer.ColumnPruning(
        com.nvidia.spark.rapids.PushSelectiveDimJoinBelowFactJoinRule(
          applySafeSubplanMerging(cf)))
      cIter += 1
    }
    val hsSchema = org.apache.spark.sql.types.StructType(Seq(
      org.apache.spark.sql.types.StructField("d", org.apache.spark.sql.types.DateType, true)))
    val hsFilters = new com.nvidia.spark.rapids.parquet.HybridScanFilters(
      hsSchema,
      isCaseSensitive = false,
      Array(org.apache.spark.sql.sources.LessThanOrEqual("d", 10)))
    val _ = hsFilters.pushed
    val _ = hsFilters.ast
  }

  private[sql] def preAggregateLeftOuterJoinCounts(
      plan: LogicalPlan,
      minPreAggRightBytes: Long = 64L * 1024L * 1024L): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Coalesce, NamedExpression}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count}
    import org.apache.spark.sql.catalyst.plans.LeftOuter
    import org.apache.spark.sql.catalyst.plans.logical.SubqueryAlias
    import org.apache.spark.sql.catalyst.trees.TreePattern.{AGGREGATE, JOIN}

    if (!plan.containsPattern(AGGREGATE) || !plan.containsPattern(JOIN)) {
      plan
    } else {
      def splitConj(e: Expression): Seq[Expression] = e match {
        case And(l, r) => splitConj(l) ++ splitConj(r)
        case other => Seq(other)
      }

      def unwrapSubqueryAlias(lp: LogicalPlan): LogicalPlan = lp match {
        case SubqueryAlias(_, ch) => unwrapSubqueryAlias(ch)
        case Project(ps, ch) if ps.forall(_.isInstanceOf[Attribute]) => unwrapSubqueryAlias(ch)
        case other => other
      }

      def rightParquetBytes(lp: LogicalPlan): Long = {
        var total = 0L
        lp.foreach {
          case lr: LogicalRelation =>
            lr.relation match {
              case fs: HadoopFsRelation if fs.fileFormat.isInstanceOf[ParquetFileFormat] =>
                total += math.max(0L, fs.location.sizeInBytes)
              case _ =>
            }
          case _ =>
        }
        total
      }

      def extractLeftOuterJoin(
          lp: LogicalPlan): Option[(LogicalPlan, LogicalPlan, Expression)] = lp match {
        case Join(l, r, LeftOuter, Some(cond), JoinHint.NONE) =>
          Some((l, r, cond))
        case Project(projList, Join(l, r, LeftOuter, Some(cond), JoinHint.NONE))
            if projList.forall(_.isInstanceOf[Attribute]) =>
          Some((l, r, cond))
        case _ =>
          None
      }

      plan.transformUp {
        case agg @ Aggregate(groupExprs, aggExprs, child, None)
            if groupExprs.nonEmpty && aggExprs.nonEmpty =>
          extractLeftOuterJoin(child).flatMap { case (left, right, cond) =>
            val lSet = left.outputSet
            val rSet = right.outputSet
            val rightCore = unwrapSubqueryAlias(right)
            if (lSet.intersect(rSet).nonEmpty ||
                rightCore.isInstanceOf[Aggregate] ||
                !groupExprs.forall(g => g.deterministic && g.references.subsetOf(lSet)) ||
                rightParquetBytes(right) < minPreAggRightBytes) {
              None
            } else {
              val conjs = splitConj(cond)
              val equiPairs = mutable.ArrayBuffer.empty[(Attribute, Attribute)]
              val rPreds = mutable.ArrayBuffer.empty[Expression]
              var condValid = conjs.nonEmpty
              val cIt = conjs.iterator
              while (condValid && cIt.hasNext) {
                cIt.next() match {
                  case EqualTo(x: Attribute, y: Attribute) if x.dataType == y.dataType =>
                    if (lSet.contains(x) && rSet.contains(y)) {
                      equiPairs += ((x, y))
                    } else if (lSet.contains(y) && rSet.contains(x)) {
                      equiPairs += ((y, x))
                    } else {
                      condValid = false
                    }
                  case rOnly
                      if rOnly.deterministic &&
                         rOnly.references.nonEmpty &&
                         rOnly.references.subsetOf(rSet) =>
                    rPreds += rOnly
                  case _ =>
                    condValid = false
                }
              }
              if (!condValid || equiPairs.isEmpty) {
                None
              } else {
                val allAggExprs = aggExprs.flatMap(_.collect {
                  case ae: AggregateExpression => ae
                })
                val validCounts = allAggExprs.nonEmpty && allAggExprs.forall {
                  case AggregateExpression(Count(children), Complete, false, None, _) =>
                    children.nonEmpty &&
                      children.forall(ch => ch.deterministic && ch.references.subsetOf(rSet))
                  case _ =>
                    false
                }
                def nonAggRefsOnlyLeft(e: Expression): Boolean = e match {
                  case _: AggregateExpression => true
                  case a: Attribute => lSet.contains(a)
                  case other => other.children.forall(nonAggRefsOnlyLeft)
                }
                if (!validCounts || !aggExprs.forall(nonAggRefsOnlyLeft)) {
                  None
                } else {
                  def isRightProvenNonNull(attr: Attribute, node: LogicalPlan): Boolean =
                    node match {
                      case SubqueryAlias(_, ch) => isRightProvenNonNull(attr, ch)
                      case Filter(_, ch) => isRightProvenNonNull(attr, ch)
                      case Project(ps, ch) =>
                        ps.collectFirst {
                          case a: Attribute if a.exprId == attr.exprId => a
                          case al @ Alias(inner: Attribute, _) if al.exprId == attr.exprId =>
                            inner
                        }.exists(isRightProvenNonNull(_, ch))
                      case lr: LogicalRelation =>
                        lr.output.exists(_.exprId == attr.exprId) && (lr.relation match {
                          case fs: HadoopFsRelation =>
                            com.nvidia.spark.rapids.ParquetFooterStatsRule
                              .hasVerifiedZeroNulls(fs, attr.name)
                          case _ => false
                        })
                      case _ => false
                    }

                  def hasProfitableMultiplicity(
                      keys: Seq[Attribute],
                      node: LogicalPlan): Boolean = {
                    if (minPreAggRightBytes <= 0L) {
                      true
                    } else {
                      var relOpt: Option[LogicalRelation] = None
                      node.foreach {
                        case lr: LogicalRelation if relOpt.isEmpty => relOpt = Some(lr)
                        case _ =>
                      }
                      relOpt.flatMap(_.stats.rowCount).exists { rows =>
                        val rel = relOpt.get
                        val ndvProd = keys.foldLeft(Option(BigInt(1))) { (accOpt, k) =>
                          for {
                            acc <- accOpt
                            cs <- rel.stats.attributeStats.get(k)
                            dc <- cs.distinctCount
                            if dc > 0
                          } yield acc * dc
                        }
                        rows >= 100000 && ndvProd.exists(ndv =>
                          ndv <= 4000000 && rows >= ndv * 16)
                      }
                    }
                  }

                  val rKeys = equiPairs.map(_._2).distinct.toSeq
                  if (!hasProfitableMultiplicity(rKeys, right)) {
                    val primaryRk = rKeys.head
                    var replacedToJoinKey = false
                    val keySubstAggExprs = aggExprs.map { ne =>
                      ne.transformDown {
                        case ae @ AggregateExpression(
                              Count(Seq(a: Attribute)), Complete, false, None, _)
                            if a.exprId != primaryRk.exprId &&
                               rSet.contains(a) &&
                               isRightProvenNonNull(a, right) =>
                          replacedToJoinKey = true
                          ae.copy(aggregateFunction = Count(Seq(primaryRk)))
                      }.asInstanceOf[NamedExpression]
                    }
                    if (!replacedToJoinKey) {
                      None
                    } else {
                      val neededFromChild =
                        (groupExprs.flatMap(_.references) ++
                          keySubstAggExprs.flatMap(_.references)).distinct
                      val baseJoin = Join(left, right, LeftOuter, Some(cond), JoinHint.NONE)
                      Some(agg.copy(
                        aggregateExpressions = keySubstAggExprs,
                        child = Project(neededFromChild, baseJoin)))
                    }
                  } else {

                    val rightFilters = rKeys.map(IsNotNull) ++ rPreds
                    val filteredRight = Filter(rightFilters.reduceLeft(And), right)
                    val preCntByCanon = mutable.LinkedHashMap.empty[Expression, Alias]
                    allAggExprs.foreach { ae =>
                      val cnt = ae.aggregateFunction.asInstanceOf[Count]
                      val canon = cnt.canonicalized
                      if (!preCntByCanon.contains(canon)) {
                        val effChildren = cnt.children match {
                          case Seq(a: Attribute) if isRightProvenNonNull(a, right) =>
                            Seq(Literal(1))
                          case otherChildren =>
                            otherChildren
                        }
                        preCntByCanon.put(
                          canon,
                          Alias(
                            Count(effChildren).toAggregateExpression(),
                            s"_pre_lo_cnt_${preCntByCanon.size}")())
                      }
                    }
                    val preCntAliases = preCntByCanon.values.toSeq
                    val rightAgg = Aggregate(rKeys, rKeys ++ preCntAliases, filteredRight)
                    val equiCond = equiPairs
                      .map { case (lk, rk) => EqualTo(lk, rk): Expression }
                      .reduceLeft(And)
                    val newJoin = Join(left, rightAgg, LeftOuter, Some(equiCond), JoinHint.NONE)
                    val rewrittenAggExprs = aggExprs.map { ne =>
                      ne.transformDown {
                        case ae @ AggregateExpression(cnt: Count, Complete, false, None, _) =>
                          val preAttr = preCntByCanon(cnt.canonicalized).toAttribute
                          val sumExpr = Sum(
                            Coalesce(Seq(preAttr, Literal(0L)))).toAggregateExpression()
                          val _ = ae
                          Coalesce(Seq(sumExpr, Literal(0L)))
                      }.asInstanceOf[NamedExpression]
                    }
                    Some(Aggregate(groupExprs, rewrittenAggExprs, newJoin))
                  }
                }
              }
            }
          }.getOrElse(agg)
      }
    }
  }

  def warmupSessionPlan(session: org.apache.spark.sql.SparkSession): Unit = {
    val sql =
      """WITH t AS (
        |  SELECT CAST(id AS BIGINT) AS k,
        |         CAST(CASE WHEN id % 2 = 0 THEN 'A' ELSE 'B' END AS STRING) AS g,
        |         CAST(id * 1.25 AS DOUBLE) AS v,
        |         CAST(id * 1.50 AS DECIMAL(7,2)) AS m,
        |         DATE '1998-01-01' AS d
        |  FROM RANGE(0, 16)
        |)
        |SELECT a.g,
        |       SUM(a.v),
        |       AVG(a.v),
        |       SUM(a.v * (1.0 - a.v)),
        |       SUM(a.m),
        |       COUNT(a.k),
        |       COUNT(1)
        |FROM t a JOIN t b ON a.k = b.k
        |WHERE a.d <= DATE '1998-09-02'
        |  AND a.g IN ('A', 'B')
        |  AND a.v >= (SELECT AVG(x.v) FROM t x WHERE x.g = a.g)
        |GROUP BY a.g
        |ORDER BY a.g DESC
        |LIMIT 10""".stripMargin

    session.withActive {
      val parsed = session.sessionState.sqlParser.parsePlan(sql)
      val qe = session.sessionState.executePlan(parsed)
      val _ = qe.executedPlan
    }
  }
}
