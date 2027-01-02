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
import org.apache.spark.internal.config
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, AttributeReference, AttributeSet, BitwiseOr, Cast, Coalesce, DateDiff, EqualTo, Expression, GreaterThan, GreaterThanOrEqual, In, InSubquery, IsNotNull, LessThan, LessThanOrEqual, Literal, ShiftLeft, ShiftRight, SortOrder, SubqueryExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, BitOrAgg, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, HintInfo, Intersect, Join, JoinHint, LogicalPlan, Project, SHUFFLE_HASH, Union}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, Partitioning}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution._
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.reuse.ReuseExchangeAndSubquery
import org.apache.spark.sql.execution.window.WindowExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec, SerializeConcatHostBuffersDeserializeBatch}
import org.apache.spark.sql.rapids.shims.{PipelinedShuffleShims, StreamingStageGroup}
import org.apache.spark.sql.types.{ByteType, DateType, IntegerType, LongType, ShortType, StringType}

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

  // An RDD can outlive the SQL action that built it. Never hand out an unleased stream.
  override protected def doExecute(): RDD[InternalRow] =
    StreamingStageGroupPlanning.blocking(child).execute()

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

    def clear(execId: Long): Unit = synchronized {
      charges.removeIf(_.execution.contains(execId.toString))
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

  def clearPendingReservations(execId: Long): Unit = pending.clear(execId)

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
    gpu.replayOwner = StreamingExchangeReuse.replayOwner(cpu)
    cpu.getTagValue(DistributedPipelinedShuffle.candidate).foreach { candId =>
      gpu.setTagValue(gpuCandidateIdTag, candId)
    }
  }

  private def unwrapWriteSinkChild(node: SparkPlan): Option[SparkPlan] = node match {
    case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec => Some(w.child)
    case w: org.apache.spark.sql.execution.datasources.WriteFilesExecBase => Some(w.child)
    case d: com.nvidia.spark.rapids.GpuDataWritingCommandExec => Some(d.child)
    case d: org.apache.spark.sql.execution.command.DataWritingCommandExec => Some(d.child)
    case v2: org.apache.spark.sql.execution.datasources.v2.V2TableWriteExec =>
      v2.children.headOption
    case gv2: org.apache.spark.sql.execution.datasources.v2.GpuV2TableWriteExec =>
      Some(gv2.child)
    case c2r @ (_: ColumnarToRowExec | _: com.nvidia.spark.rapids.GpuColumnarToRowExec |
                _: com.nvidia.spark.rapids.GpuBringBackToHost | _: RowToColumnarExec |
                _: com.nvidia.spark.rapids.GpuRowToColumnarExec |
                _: com.nvidia.spark.rapids.HostColumnarToGpu) =>
      c2r.children.headOption.flatMap(unwrapWriteSinkChild)
    case _ => None
  }

  private def passthroughShuffleFrontier(
      node: SparkPlan,
      allowSort: Boolean): Seq[ShuffleExchangeLike] = node match {
    case ex: ShuffleExchangeLike => Seq(ex)
    case ReusedExchangeExec(_, ex: ShuffleExchangeLike) => Seq(ex)
    case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec =>
      passthroughShuffleFrontier(w.child, allowSort)
    case w: org.apache.spark.sql.execution.datasources.WriteFilesExecBase =>
      passthroughShuffleFrontier(w.child, allowSort)
    case d: com.nvidia.spark.rapids.GpuDataWritingCommandExec =>
      passthroughShuffleFrontier(d.child, allowSort)
    case d: org.apache.spark.sql.execution.command.DataWritingCommandExec =>
      passthroughShuffleFrontier(d.child, allowSort)
    case c: com.nvidia.spark.rapids.GpuCoalesceBatches =>
      passthroughShuffleFrontier(c.child, allowSort)
    case c: com.nvidia.spark.rapids.GpuShuffleCoalesceExec =>
      passthroughShuffleFrontier(c.child, allowSort)
    case p: com.nvidia.spark.rapids.GpuProjectExec =>
      passthroughShuffleFrontier(p.child, allowSort)
    case p: ProjectExec =>
      passthroughShuffleFrontier(p.child, allowSort)
    case f: com.nvidia.spark.rapids.GpuFilterExec if countSelectiveConjuncts(f.condition) == 0 =>
      passthroughShuffleFrontier(f.child, allowSort)
    case f: FilterExec if countSelectiveConjuncts(f.condition) == 0 =>
      passthroughShuffleFrontier(f.child, allowSort)
    case s: com.nvidia.spark.rapids.GpuSortExec if allowSort =>
      passthroughShuffleFrontier(s.child, allowSort)
    case s: SortExec if allowSort =>
      passthroughShuffleFrontier(s.child, allowSort)
    case w @ (_: InputAdapter | _: WholeStageCodegenExec | _: ColumnarToRowExec |
              _: com.nvidia.spark.rapids.GpuColumnarToRowExec |
              _: com.nvidia.spark.rapids.GpuBringBackToHost | _: RowToColumnarExec |
              _: com.nvidia.spark.rapids.GpuRowToColumnarExec |
              _: com.nvidia.spark.rapids.HostColumnarToGpu) =>
      w.children.flatMap(passthroughShuffleFrontier(_, allowSort))
    case _ => Nil
  }

  private[sql] def pureSinkOrImmediateSortExchanges(root: SparkPlan): Seq[ShuffleExchangeLike] = {
    val out = mutable.ArrayBuffer.empty[ShuffleExchangeLike]
    var hasWriteSink = false
    unwrapWriteSinkChild(root).foreach { sinkChild =>
      hasWriteSink = true
      out ++= passthroughShuffleFrontier(sinkChild, allowSort = true)
    }
    (root +: root.subqueriesAll).foreach { scope =>
      scope.foreach {
        case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec =>
          hasWriteSink = true
          out ++= passthroughShuffleFrontier(w.child, allowSort = true)
        case w: org.apache.spark.sql.execution.datasources.WriteFilesExecBase =>
          hasWriteSink = true
          out ++= passthroughShuffleFrontier(w.child, allowSort = true)
        case d: com.nvidia.spark.rapids.GpuDataWritingCommandExec =>
          hasWriteSink = true
          out ++= passthroughShuffleFrontier(d.child, allowSort = true)
        case d: org.apache.spark.sql.execution.command.DataWritingCommandExec =>
          hasWriteSink = true
          out ++= passthroughShuffleFrontier(d.child, allowSort = true)
        case v2: org.apache.spark.sql.execution.datasources.v2.V2TableWriteExec =>
          hasWriteSink = true
          v2.children.foreach(c => out ++= passthroughShuffleFrontier(c, allowSort = true))
        case gv2: org.apache.spark.sql.execution.datasources.v2.GpuV2TableWriteExec =>
          hasWriteSink = true
          out ++= passthroughShuffleFrontier(gv2.child, allowSort = true)
        case _ =>
      }
    }
    val supportsMixedBoundary = Option(SparkEnv.get)
      .flatMap(e => Option(e.pipelinedShuffleManager))
      .forall(_.supportsUnmaterializedRegularBoundary)
    val replaceSmj = RapidsConf.ENABLE_REPLACE_SORTMERGEJOIN.get(root.conf)
    val internalOperatorSorts = new java.util.IdentityHashMap[SparkPlan, java.lang.Boolean]()
    def markInternalSort(node: SparkPlan, unconditional: Boolean): Unit = node match {
      case s: SortExec =>
        if (unconditional || s.global || estimatedPlanBytes(s.child) < HEAVY_LOCAL_SORT_MIN_BYTES) {
          internalOperatorSorts.put(s, java.lang.Boolean.TRUE)
        }
      case gs: com.nvidia.spark.rapids.GpuSortExec =>
        if (unconditional || gs.global ||
            estimatedPlanBytes(gs.child) < HEAVY_LOCAL_SORT_MIN_BYTES) {
          internalOperatorSorts.put(gs, java.lang.Boolean.TRUE)
        }
      case cb: com.nvidia.spark.rapids.GpuCoalesceBatches =>
        markInternalSort(cb.child, unconditional)
      case w @ (_: InputAdapter | _: WholeStageCodegenExec) =>
        w.children.foreach(markInternalSort(_, unconditional))
      case _ =>
    }
    def isPostReducedSortChild(node: SparkPlan): Boolean = node match {
      case _: org.apache.spark.sql.execution.aggregate.BaseAggregateExec |
           _: com.nvidia.spark.rapids.GpuHashAggregateExec |
           _: org.apache.spark.sql.execution.BaseLimitExec |
           _: com.nvidia.spark.rapids.GpuBaseLimitExec |
           _: org.apache.spark.sql.execution.window.WindowGroupLimitExec |
           _: com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec =>
        true
      case u @ (_: ProjectExec | _: com.nvidia.spark.rapids.GpuProjectExec |
                _: FilterExec | _: com.nvidia.spark.rapids.GpuFilterExecBase |
                _: com.nvidia.spark.rapids.GpuCoalesceBatches |
                _: com.nvidia.spark.rapids.GpuShuffleCoalesceExec |
                _: InputAdapter | _: WholeStageCodegenExec |
                _: ColumnarToRowExec | _: com.nvidia.spark.rapids.GpuColumnarToRowExec |
                _: RowToColumnarExec | _: com.nvidia.spark.rapids.GpuRowToColumnarExec) =>
        u.children.size == 1 && isPostReducedSortChild(u.children.head)
      case _ => false
    }
    def unreducedSortFrontier(sortChild: SparkPlan): Seq[ShuffleExchangeLike] = {
      val front = passthroughShuffleFrontier(sortChild, allowSort = false)
      if (hasWriteSink) {
        front
      } else {
        front.filterNot(ex => ex.children.headOption.exists(isPostReducedSortChild))
      }
    }
    (root +: root.subqueriesAll).foreach { scope =>
      scope.foreach {
        case smj: org.apache.spark.sql.execution.joins.SortMergeJoinExec =>
          markInternalSort(smj.left, unconditional = replaceSmj)
          markInternalSort(smj.right, unconditional = replaceSmj)
        case sa: org.apache.spark.sql.execution.aggregate.SortAggregateExec =>
          markInternalSort(sa.child, unconditional = false)
        case w: WindowExec =>
          markInternalSort(w.child, unconditional = false)
        case gw: com.nvidia.spark.rapids.window.GpuWindowExec =>
          markInternalSort(gw.child, unconditional = false)
        case _ =>
      }
      scope.foreach {
        case gs: com.nvidia.spark.rapids.GpuSortExec
            if !internalOperatorSorts.containsKey(gs) &&
              (gs.sortType == com.nvidia.spark.rapids.FullSortSingleBatch ||
                gs.sortType == com.nvidia.spark.rapids.OutOfCoreSort) &&
              (supportsMixedBoundary || hasWriteSink ||
                gpuPipelinedFrontier(gs.child).forall { _ =>
                  !gs.child.exists {
                    case inner: ShuffleExchangeLike =>
                      inner.children.exists(_.exists(_.isInstanceOf[ShuffleExchangeLike]))
                    case _ => false
                  }
                }) =>
          out ++= unreducedSortFrontier(gs.child)
        case cs: SortExec
            if !internalOperatorSorts.containsKey(cs) &&
              (supportsMixedBoundary || hasWriteSink ||
                !cs.child.exists {
                  case outer: ShuffleExchangeLike =>
                    outer.children.exists(_.exists(_.isInstanceOf[ShuffleExchangeLike]))
                  case _ => false
                }) =>
          out ++= unreducedSortFrontier(cs.child)
        case _ =>
      }
    }
    out.toSeq
  }

  private[sql] def isBlockedByPureSinkOrImmediateSort(
      exchange: ShuffleExchangeLike,
      plan: SparkPlan,
      conf: SQLConf): Boolean = {
    if (!RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)) {
      false
    } else {
      val targetKey = exchange match {
        case g: GpuShuffleExchangeExec => Some(g.pipelinedReuseKey)
        case s: ShuffleExchangeExec => Some(s.pipelinedReuseKey)
        case _ => None
      }
      pureSinkOrImmediateSortExchanges(plan).exists { cand =>
        (cand eq exchange) || cand.id == exchange.id || {
          val candKey = cand match {
            case g: GpuShuffleExchangeExec => Some(g.pipelinedReuseKey)
            case s: ShuffleExchangeExec => Some(s.pipelinedReuseKey)
            case _ => None
          }
          targetKey.isDefined && targetKey == candKey
        }
      }
    }
  }

  private def regularCanonicalForm(ex: ShuffleExchangeLike): SparkPlan = ex match {
    case s: ShuffleExchangeExec if s.pipelined =>
      s.copy(pipelined = false).canonicalized
    case g: GpuShuffleExchangeExec if g.pipelined =>
      g.copy(pipelined = false)(g.outputPartitioning).canonicalized
    case other =>
      other.canonicalized
  }

  private[sql] def collectSharedShuffleState(
      plan: SparkPlan): (Set[Int], Set[Int], Set[SparkPlan]) = {
    val byCanon = mutable.HashMap.empty[SparkPlan, mutable.ArrayBuffer[ShuffleExchangeLike]]
    val byReuseKey = mutable.HashMap.empty[Int, mutable.ArrayBuffer[ShuffleExchangeLike]]
    val explicitSharedKeys = mutable.HashSet.empty[Int]
    val explicitSharedIds = mutable.HashSet.empty[Int]
    val explicitSharedCanons = mutable.HashSet.empty[SparkPlan]
    val stageCanonCounts = mutable.HashMap.empty[SparkPlan, Int]
    val visitedPlans = new java.util.IdentityHashMap[SparkPlan, java.lang.Boolean]()

    def recordExchange(ex: ShuffleExchangeLike): Unit = {
      val canon = regularCanonicalForm(ex)
      byCanon.getOrElseUpdate(canon, mutable.ArrayBuffer.empty) += ex
      ex match {
        case g: GpuShuffleExchangeExec =>
          byReuseKey.getOrElseUpdate(g.pipelinedReuseKey, mutable.ArrayBuffer.empty) += g
        case s: ShuffleExchangeExec =>
          byReuseKey.getOrElseUpdate(s.pipelinedReuseKey, mutable.ArrayBuffer.empty) += s
        case _ =>
      }
    }

    def visit(node: SparkPlan): Unit = {
      if (visitedPlans.put(node, java.lang.Boolean.TRUE) == null) {
        node match {
          case ReusedExchangeExec(_, ex: ShuffleExchangeLike) =>
            val canon = regularCanonicalForm(ex)
            explicitSharedCanons += canon
            explicitSharedIds += ex.id
            ex match {
              case g: GpuShuffleExchangeExec => explicitSharedKeys += g.pipelinedReuseKey
              case s: ShuffleExchangeExec => explicitSharedKeys += s.pipelinedReuseKey
              case _ =>
            }
          case ReusedExchangeExec(
              _, sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec) =>
            explicitSharedCanons += sqs.canonicalized
          case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
            stageCanonCounts.update(
              sqs.canonicalized, stageCanonCounts.getOrElse(sqs.canonicalized, 0) + 1)
            visit(sqs.plan)
          case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
            visit(bqs.plan)
          case aqe: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec =>
            visit(if (aqe.isFinalPlan) aqe.executedPlan else aqe.initialPlan)
          case ex: ShuffleExchangeLike =>
            recordExchange(ex)
            ex.children.foreach(visit)
          case other =>
            other.children.foreach(visit)
        }
        node.subqueries.foreach(visit)
      }
    }

    visit(plan)

    val sharedCanons = mutable.HashSet.empty[SparkPlan] ++= explicitSharedCanons
    byCanon.foreach { case (canon, exs) =>
      val stageCnt = stageCanonCounts.getOrElse(canon, 0)
      if (exs.map(_.id).distinct.size + stageCnt >= 2) {
        sharedCanons += canon
      }
    }
    stageCanonCounts.foreach { case (canon, cnt) =>
      if (cnt >= 2) sharedCanons += canon
    }

    val sharedIds = mutable.HashSet.empty[Int] ++= explicitSharedIds
    val sharedKeys = mutable.HashSet.empty[Int] ++= explicitSharedKeys
    byReuseKey.foreach { case (k, exs) =>
      if (exs.size >= 2) {
        sharedKeys += k
        exs.foreach(sharedIds += _.id)
      }
    }
    sharedCanons.foreach { canon =>
      byCanon.get(canon).foreach { exs =>
        exs.foreach { ex =>
          sharedIds += ex.id
          ex match {
            case g: GpuShuffleExchangeExec => sharedKeys += g.pipelinedReuseKey
            case s: ShuffleExchangeExec => sharedKeys += s.pipelinedReuseKey
            case _ =>
          }
        }
      }
    }
    (sharedIds.toSet, sharedKeys.toSet, sharedCanons.toSet)
  }

  private[sql] def sharedExchangePlanIds(plan: SparkPlan): Set[Int] =
    collectSharedShuffleState(plan)._1

  def markGpuCandidatesPipelined(plan: SparkPlan, ids: Set[Int]): SparkPlan = {
    val conf = plan.conf
    val multicastReuseEnabled = RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)
    val (_, sharedKeys, _) = collectSharedShuffleState(plan)
    val blockedSinkSortKeys =
      if (RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)) {
        pureSinkOrImmediateSortExchanges(plan).collect {
          case g: GpuShuffleExchangeExec => g.pipelinedReuseKey
        }.toSet
      } else {
        Set.empty[Int]
      }
    val splitSharedKeys = mutable.HashSet.empty[Int]
    (plan +: plan.subqueriesAll).foreach { scope =>
      scope.foreach {
        case g: GpuShuffleExchangeExec
            if sharedKeys.contains(g.pipelinedReuseKey) &&
              !g.getTagValue(gpuCandidateIdTag).exists(ids.contains) =>
          splitSharedKeys += g.pipelinedReuseKey
        case ReusedExchangeExec(_, g: GpuShuffleExchangeExec)
            if !g.getTagValue(gpuCandidateIdTag).exists(ids.contains) =>
          splitSharedKeys += g.pipelinedReuseKey
        case _ =>
      }
    }
    val disallowedKeys = blockedSinkSortKeys ++ splitSharedKeys ++
      (if (!multicastReuseEnabled) sharedKeys else Set.empty[Int])
    val marked = plan.transformDown {
      case g: GpuShuffleExchangeExec
          if !g.pipelined && !disallowedKeys.contains(g.pipelinedReuseKey) &&
            g.getTagValue(gpuCandidateIdTag).exists(ids.contains) =>
        g.withPipelinedShuffle
    }
    // Non-AQE candidates only become pipelined here, after the initial admission pass.
    val admitted = capConnectedPipelinedGroups(marked, ids, memoryOnly = true)
    val withStreamCoalesce = admitted.transformUpWithSubqueries {
      case sc @ com.nvidia.spark.rapids.GpuShuffleCoalesceExec(
          g: GpuShuffleExchangeExec, sz) if g.usesPipelinedGPUShuffle =>
        val cb = com.nvidia.spark.rapids.GpuCoalesceBatches(
          g, com.nvidia.spark.rapids.TargetSize(sz))
        cb.copyTagsFrom(sc)
        cb
      case sc @ com.nvidia.spark.rapids.GpuShuffleCoalesceExec(
          r @ ReusedExchangeExec(_, g: GpuShuffleExchangeExec), sz)
          if g.usesPipelinedGPUShuffle =>
        val cb = com.nvidia.spark.rapids.GpuCoalesceBatches(
          r, com.nvidia.spark.rapids.TargetSize(sz))
        cb.copyTagsFrom(sc)
        cb
    }
    StreamingStageGroupPlanning.annotate(
      tuneStreamingCoalesceTargets(
        syncMultiplicityAndReplay(cutCpuIslands(withStreamCoalesce))))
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
  private val LARGE_RAW_FACT_SCAN_MIN_BYTES: Long = 256L * 1024L * 1024L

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
  private val SMALL_BCAST_AGG_SCAN_MAX_BYTES: Long = 16L * 1024L * 1024L
  private val HUGE_FACT_BCAST_FLIP_MIN_BYTES: Long = 8L * 1024L * 1024L * 1024L
  private val HIGH_ARITY_AGG_ELIDE_SCAN_MIN_BYTES: Long = 256L * 1024L * 1024L

  private def smallPureScanSubtreeBytes(node: SparkPlan, maxBytes: Long): Option[Long] = {
    var hasJoinOrExch = false
    var totalScanBytes = 0L
    var scanCount = 0
    def visit(p: SparkPlan): Unit = p match {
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

  private def collapseSmallDistinctAggToCoalesce1(
      node: SparkPlan,
      maxBytes: Long): SparkPlan = node match {
    case aggFinal: org.apache.spark.sql.execution.aggregate.BaseAggregateExec
        if aggFinal.aggregateExpressions.isEmpty =>
      aggFinal.child match {
        case ex: ShuffleExchangeExec
            if ex.shuffleOrigin == ENSURE_REQUIREMENTS =>
          ex.child match {
            case aggPart: org.apache.spark.sql.execution.aggregate.BaseAggregateExec
                if aggPart.aggregateExpressions.isEmpty &&
                   smallPureScanSubtreeBytes(aggPart.child, maxBytes).isDefined =>
              val coal = CoalesceExec(1, aggPart.child)
              val newPart = aggPart.withNewChildren(Seq(coal))
              newPart.copyTagsFrom(aggPart)
              val newFinal = aggFinal.withNewChildren(Seq(newPart))
              newFinal.copyTagsFrom(aggFinal)
              newFinal
            case _ =>
              node
          }
        case _ =>
          node
      }
    case _ =>
      node
  }

  private def v2ScanSizeInBytes(
      v2: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanExecBase): Long = {
    v2.scan match {
      case s: org.apache.spark.sql.connector.read.SupportsReportStatistics =>
        val sz = s.estimateStatistics().sizeInBytes()
        if (sz.isPresent && sz.getAsLong > 0L && BigInt(sz.getAsLong) < MAX_REASONABLE_SCAN_BYTES) {
          sz.getAsLong
        } else {
          0L
        }
      case _ => 0L
    }
  }

  private def maxRawFactScanBytes(node: SparkPlan): Long = node match {
    case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
         _: BroadcastExchangeLike => 0L
    case fs: FileSourceScanExec => fs.relation.location.sizeInBytes
    case v2: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanExecBase =>
      v2ScanSizeInBytes(v2)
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

  private def isSaturatedBloomSubquery(subExec: BaseSubqueryExec): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.Literal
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

    def checkSaturated(p: SparkPlan): Boolean = p match {
      case agg: BaseAggregateExec
          if agg.groupingExpressions.isEmpty && agg.aggregateExpressions.length == 1 =>
        agg.aggregateExpressions.head.aggregateFunction match {
          case bf: BloomFilterAggregate =>
            val hasSelectiveFilter = agg.child.exists {
              case FilterExec(cond, _) => countSelectiveConjuncts(cond) > 0
              case _ => false
            }
            !hasSelectiveFilter && ((bf.estimatedNumItemsExpression, bf.numBitsExpression) match {
              case (Literal(items: Number, _), Literal(bits: Number, _)) =>
                bits.longValue() > 0L && items.longValue() > bits.longValue() / 3L
              case _ => false
            })
          case _ => checkSaturated(agg.child)
        }
      case ShuffleExchangeExec(_, child, _, _, _) => checkSaturated(child)
      case ProjectExec(_, child) => checkSaturated(child)
      case WholeStageCodegenExec(child) => checkSaturated(child)
      case InputAdapter(child) => checkSaturated(child)
      case _ => false
    }

    unwrapSubPlan(subExec).exists(checkSaturated)
  }

  private def underlyingTinyFileScanBytes(node: SparkPlan): Option[Long] = node match {
    case scan: FileSourceScanExec =>
      val sz = scan.relation.location.sizeInBytes
      if (sz > 0L && sz <= TINY_PROBE_BLOOM_ELIDE_MAX_BYTES) Some(sz) else None
    case FilterExec(_, child) => underlyingTinyFileScanBytes(child)
    case ProjectExec(_, child) => underlyingTinyFileScanBytes(child)
    case _ => None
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
          val tinyScan = enforcedKeys.nonEmpty && underlyingTinyFileScanBytes(nc).isDefined
          if (cond.exists(_.isInstanceOf[BloomFilterMightContain])) {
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
                     extractProbeAttr(valExpr).isDefined &&
                     ((tinyScan &&
                       extractProbeAttr(valExpr).exists(a => enforcedKeys.contains(a.exprId))) ||
                      isSaturatedBloomSubquery(subPlan)) =>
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
        case scan: FileSourceScanExec
            if scan.dataFilters.exists(_.exists(_.isInstanceOf[BloomFilterMightContain])) =>
          var strippedScan = false
          val newFilters = scan.dataFilters.map { df =>
            df.transformUp {
              case BloomFilterMightContain(
                  org.apache.spark.sql.execution.ScalarSubquery(subPlan, _),
                  valExpr)
                  if isSaturatedBloomSubquery(subPlan) && extractProbeAttr(valExpr).isDefined =>
                strippedScan = true
                IsNotNull(extractProbeAttr(valExpr).get)
            }
          }
          if (!strippedScan) scan else {
            val u = scan.copy(dataFilters = newFilters)
            u.copyTagsFrom(scan)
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
          val collapsedChild = collapseSmallDistinctAggToCoalesce1(
            walkedChild, SMALL_BCAST_AGG_SCAN_MAX_BYTES)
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
          val union = Union(branches.zipWithIndex.map { case (b, n) =>
            Project(b.output :+ Alias(Literal(1 << n), "_input_bit")(), b)
          })
          val mask = Alias(BitOrAgg(union.output.last).toAggregateExpression(), "_inputs")()
          val grouped = Aggregate(keys, keys :+ mask, union)
          val complete = EqualTo(mask.toAttribute, Literal(((1L << branches.size) - 1).toInt))
          Project(keys, Filter(complete, grouped))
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
        val dec = plan match {
          case w @ WithCTE(inner, cteDefs) =>
            val newInner = decorrelateSharedCteScalarSubqueries(inner, mainRefCounts, subRefCounts)
            if (newInner eq inner) w else w.copy(plan = newInner, cteDefs = cteDefs)
          case other => other
        }
        if (dec ne plan) {
          mainRefCounts.clear()
          subRefCounts.clear()
          defsById.clear()
          collectCTEInfo(dec, inSubquery = false)
        }
        dec
      } else {
        plan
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
              case v2s: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanRelation =>
                if (v2s.stats.sizeInBytes >= BigInt(MIN_CTE_FACT_BYTES) &&
                    v2s.stats.sizeInBytes < MAX_REASONABLE_SCAN_BYTES) {
                  found = true
                }
              case v2r: org.apache.spark.sql.execution.datasources.v2.DataSourceV2Relation =>
                if (v2r.stats.sizeInBytes >= BigInt(MIN_CTE_FACT_BYTES) &&
                    v2r.stats.sizeInBytes < MAX_REASONABLE_SCAN_BYTES) {
                  found = true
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

  // GROUP BY k after filtering on k IN (SELECT k ... GROUP BY k HAVING p)
  // can evaluate p directly if both aggregates compute exactly the same groups and values.
  private[sql] def foldSelfMembership(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.plans.logical.RepartitionByExpression

    // sameResult alone does not rule out order-sensitive aggregates (first, last, etc.).
    def simpleSumExpr(e: Expression): Boolean = e match {
      case Cast(child, _, _, _) => simpleSumExpr(child)
      case org.apache.spark.sql.catalyst.expressions.MakeDecimal(child, _, _, _) =>
        simpleSumExpr(child)
      case a: AggregateExpression =>
        a.aggregateFunction.isInstanceOf[Sum] && !a.isDistinct && a.filter.isEmpty &&
          a.aggregateFunction.children.forall {
            case _: Attribute |
                 org.apache.spark.sql.catalyst.expressions.UnscaledValue(_: Attribute) =>
              true
            case _ => false
          }
      case _ => false
    }
    def simpleSum(agg: Aggregate): Boolean = agg.aggregateExpressions match {
      case Seq(_: Attribute, Alias(expr, _)) => simpleSumExpr(expr)
      case _ => false
    }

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
                  // Measure the surviving groups once. Hashing on the whole
                  // tuple keeps column pruning from splitting this shared AQE
                  // stage into separate key-only and key-plus-sum exchanges.
                  val conf = SQLConf.get
                  val shared = if (conf.adaptiveExecutionEnabled && conf.exchangeReuseEnabled &&
                      conf.pipelinedShuffleFullPlanAQEEnabled &&
                      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))) {
                    val r = RepartitionByExpression(
                      inner.output, matching, Some(conf.numShufflePartitions))
                    r.setTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE, true)
                    r
                  } else {
                    matching
                  }
                  qualified.put(query.plan, Project(Seq(innerKey), shared))
                  Project(output, shared)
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

  private[sql] def filterProbeBeforeOuterJoin(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.IsNull
    import org.apache.spark.sql.catalyst.plans.{LeftOuter, LeftSemi}
    import org.apache.spark.sql.catalyst.plans.logical.{Join, JoinHint}

    def equiKeys(e: Expression, join: Join): Boolean = e match {
      case And(a, b) => equiKeys(a, join) && equiKeys(b, join)
      case EqualTo(a: Attribute, b: Attribute) =>
        (join.left.outputSet.contains(a) && join.right.outputSet.contains(b)) ||
          (join.left.outputSet.contains(b) && join.right.outputSet.contains(a))
      case _ => false
    }

    plan.transformUpWithSubqueries {
      case semi @ Join(p @ Project(cols, f @ Filter(IsNull(k: Attribute),
          j @ Join(left, right, LeftOuter, Some(cond), JoinHint.NONE))),
          dim, LeftSemi, Some(eq @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)
          if right.outputSet.contains(k) && cond.references.contains(k) && equiKeys(cond, j) &&
            cols.forall(_.isInstanceOf[Attribute]) && p.references.subsetOf(left.outputSet) &&
            equiKeys(eq, semi) && left.outputSet.intersect(dim.outputSet).isEmpty &&
            dim.stats.sizeInBytes <= SQLConf.get.autoBroadcastJoinThreshold &&
            semi.deterministic =>
        // Membership depends only on the preserved side. Apply it before the
        // shuffle, retaining the outer join and its unmatched-row predicate.
        p.copy(child = f.copy(child = j.copy(left = semi.copy(left = left))))
    }
  }

  // Apply a filtered key lookup before a chain of inner equijoins rather than
  // shuffling unmatched probe rows at every hop. Keep the join (not a semi
  // join): duplicate lookup keys must still multiply the matching rows.
  private def filterBeforeJoinChain(plan: LogicalPlan): LogicalPlan = {
    lazy val conf = new RapidsConf(SQLConf.get)
    def selective(e: Expression): Boolean = e match {
      case EqualTo(_: Attribute, _: Literal) => true
      case In(_: Attribute, values) => values.nonEmpty && values.forall(_.isInstanceOf[Literal])
      case _ => false
    }
    def simple(e: Expression): Boolean = e match {
      case And(l, r) => simple(l) && simple(r)
      case IsNotNull(_: Attribute) | GreaterThanOrEqual(_: Attribute, _: Literal) |
           LessThanOrEqual(_: Attribute, _: Literal) => true
      case _ => selective(e)
    }
    def equi(e: Expression): Boolean = e match {
      case And(l, r) => equi(l) && equi(r)
      case EqualTo(_: Attribute, _: Attribute) => true
      case _ => false
    }
    def parquet(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => parquet(child)
      case Filter(cond, child) if simple(cond) => parquet(child)
      case r: LogicalRelation => r.relation match {
        case fs: HadoopFsRelation => fs.fileFormat.isInstanceOf[ParquetFileFormat]
        case _ => false
      }
      case _ => false
    }

    plan.transformUp {
      case lookup @ Join(left, dim @ Project(Seq(key: Attribute), Filter(cond, _)), Inner,
          Some(eq @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)
          if eq.references.contains(key) && eq.references.size == 2 &&
            cond.exists(selective) && parquet(dim) &&
            SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
            dim.stats.sizeInBytes <= SQLConf.get.autoBroadcastJoinThreshold &&
            PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf) =>
        // A single composite join also justifies filtering first. Follow the
        // probe attribute down either side, never through a residual or a hint.
        def push(p: LogicalPlan, hops: Int, composite: Boolean): Option[LogicalPlan] = p match {
          case _ if p.outputSet.contains(key) => None
          case proj @ Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
            push(child, hops, composite).map(c => proj.copy(projectList = cols :+ key, child = c))
          case j @ Join(l, r, Inner, Some(on), JoinHint.NONE) if equi(on) && j.deterministic =>
            val wide = composite || on.isInstanceOf[And]
            if (eq.references.exists(r.outputSet.contains)) {
              if (wide) push(r, hops + 1, wide).map(c => j.copy(right = c)) else None
            } else if (wide || parquet(r)) {
              push(l, hops + 1, wide).map(c => j.copy(left = c))
            } else {
              None
            }
          case scan if (composite || hops >= 2) && parquet(scan) &&
              eq.references.subsetOf(scan.outputSet + key) =>
            Some(lookup.copy(left = scan))
          case _ => None
        }
        push(left, 0, composite = false).map(p => Project(lookup.output, p)).getOrElse(lookup)
    }
  }

  /**
   * Two facts joined on a coarse key can generate many pairs only to discard
   * them in later lookups (e.g. both dates must map to the same week). Attach
   * each lookup to its fact and include the shared key in the fact join.
   */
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

    def merge(l: Branch, r: Branch, pred: Expression): LogicalPlan = {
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
      Project(sums.output.dropRight(1), Filter(pred, Filter(keep, sums)))
    }

    def paired(a: Aggregate, b: Aggregate, pred: Expression,
        matching: (Attribute, Attribute) => Boolean): Option[LogicalPlan] = {
      if (pred.deterministic && !SubqueryExpression.hasSubquery(pred)) {
        for {
          l <- branch(a)
          r <- branch(b)
          if matching(l.key.toAttribute, r.key.toAttribute)
          if l.fact.sameResult(r.fact) && l.fact.output.size == r.fact.output.size
          if l.fact.outputSet.size == l.fact.output.size &&
            r.fact.outputSet.size == r.fact.output.size
          mapping = r.fact.output.zip(l.fact.output).map { case (x, y) => x.exprId -> y }.toMap
          if mapping.get(r.group.exprId).exists(_.semanticEquals(l.group)) &&
            mapping.get(r.probe.exprId).exists(_.semanticEquals(l.probe))
          if r.sum.transformUp { case x: Attribute => mapping(x.exprId) }.semanticEquals(l.sum)
          size = l.keys.stats.sizeInBytes + r.keys.stats.sizeInBytes
          if size <= a.conf.autoBroadcastJoinThreshold
        } yield merge(l, r, pred)
      } else {
        None
      }
    }

    // The bijective-key rewrite hints both sides of every join. The surviving
    // anchor join can retain that strategy only when both requests agree.
    val shuffle = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
    val symmetricShuffle = JoinHint(shuffle, shuffle)

    // Both grouped branches can also join the same anchor rather than each
    // other. Preserve the outer residual (e.g. a ratio comparing both sums).
    def anchored(j: Join, left: LogicalPlan, b: Aggregate, cond: Expression,
        rightFilter: Option[Expression] = None): LogicalPlan = {
      def conjuncts(e: Expression): Seq[Expression] = e match {
        case And(x, y) => conjuncts(x) ++ conjuncts(y)
        case _ => Seq(e)
      }
      def compares(e: Expression, anchor: Attribute, key: Attribute): Boolean = e match {
        case EqualTo(x: Attribute, y: Attribute) =>
          (x.semanticEquals(anchor) && y.semanticEquals(key)) ||
            (y.semanticEquals(anchor) && x.semanticEquals(key))
        case _ => false
      }
      left match {
        case inner @ Join(base, Filter(pred, a: Aggregate), Inner,
            Some(first @ EqualTo(x: Attribute, y: Attribute)), hint)
            if j.hint == hint && (hint == JoinHint.NONE || hint == symmetricShuffle) &&
              base.outputSet.intersect(a.outputSet ++ b.outputSet).isEmpty &&
              a.outputSet.intersect(b.outputSet).isEmpty && cond.deterministic &&
              !SubqueryExpression.hasSubquery(cond) =>
          val anchor = if (base.outputSet.contains(x)) x else y
          // A null-intolerant residual can push a non-null check onto the second sum.
          val keep = rightFilter.map(And(pred, _)).getOrElse(pred)
          val terms = conjuncts(cond)
          paired(a, b, keep, (l, r) => base.outputSet.contains(anchor) &&
            compares(first, anchor, l) && terms.exists(compares(_, anchor, r))).map { grouped =>
            // Both aliases now come from the same non-null group. Keeping both
            // equalisations would repartition each input on (anchor, anchor).
            val residual = terms.filterNot(compares(_, anchor, b.output.head))
            val on = residual.foldLeft[Expression](first)(And(_, _))
            Project(j.output, inner.copy(right = grouped, condition = Some(on)))
          }.getOrElse(j)
        case _ => j
      }
    }

    def anchorInput(left: LogicalPlan): LogicalPlan = left match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => child
      case _ => left
    }

    plan.transformUp {
      case j @ Join(left, Filter(check @ IsNotNull(_: Attribute), b: Aggregate), Inner,
          Some(cond), _) if enabled && !j.isStreaming =>
        anchored(j, anchorInput(left), b, cond, Some(check))
      case j @ Join(left, b: Aggregate, Inner, Some(cond), _) if enabled && !j.isStreaming =>
        (left, cond) match {
          case (Filter(pred, a: Aggregate), eq @ EqualTo(_: Attribute, _: Attribute)) =>
            paired(a, b, pred, (l, r) => eq.references == AttributeSet(Seq(l, r))).getOrElse(j)
          case _ => anchored(j, anchorInput(left), b, cond)
        }
    }
  }

  // Share the fact scan and lookup join across three grouped sums restricted by
  // different broadcast key sets. The lookup can have duplicate keys.
  private def mergeLookupSums(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{BitwiseAnd, EvalMode, If}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Complete
    import org.apache.spark.sql.catalyst.plans.logical.BROADCAST
    import org.apache.spark.sql.types.DecimalType

    def scan(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scan(child)
      case Filter(cond, r: LogicalRelation) if !cond.throwable => r.relation match {
        case fs: HadoopFsRelation => fs.fileFormat.isInstanceOf[ParquetFileFormat]
        case _ => false
      }
      case _ => false
    }

    case class Branch(group: Attribute, total: Alias, sum: Sum, value: Attribute,
        lookup: Join, semi: Join, probe: Attribute) {
      // Compare the actual roles of the columns, not just the two scan paths.
      lazy val common = Project(Seq(probe, value, group), lookup.copy(left = semi.left))
    }
    def branch(a: Aggregate): Option[Branch] = a match {
      case Aggregate(Seq(k: Attribute), Seq(out: Attribute, name @ Alias(AggregateExpression(
          s @ Sum(v: Attribute, _), Complete, false, None, _), _)),
          Project(cols, j @ Join(Project(attrs, semi @ Join(fact, keys, LeftSemi,
            Some(EqualTo(probe: Attribute, build: Attribute)), JoinHint(None, Some(hint)))),
            dim, Inner, Some(EqualTo(fk: Attribute, pk: Attribute)), JoinHint.NONE)), None)
          if s.evalContext.evalMode == EvalMode.LEGACY && v.dataType.isInstanceOf[DecimalType] &&
            k.semanticEquals(out) && k.dataType == StringType && dim.outputSet.contains(k) &&
            dim.outputSet.contains(pk) && fact.outputSet.contains(fk) &&
            fact.outputSet.contains(probe) && fact.outputSet.contains(v) &&
            fact.outputSet.intersect(dim.outputSet).isEmpty &&
            hint.strategy.contains(BROADCAST) && keys.output.size == 1 &&
            keys.output.head.semanticEquals(build) && probe.dataType == LongType &&
            (attrs ++ cols).forall(_.isInstanceOf[Attribute]) && a.deterministic &&
            a.subqueriesAll.isEmpty && Seq(fact, dim, keys).forall(scan) =>
        Some(Branch(k, name, s, v, j, semi, probe))
      case _ => None
    }

    def merge(parts: Seq[Branch]): LogicalPlan = {
      val first = parts.head
      // One mask per key preserves semi-join multiplicity even for overlapping sets.
      val tagged = Union(parts.zipWithIndex.map { case (b, i) =>
        Project(b.semi.right.output :+ Alias(Literal(1 << i), "_set_bit")(), b.semi.right)
      })
      val key = tagged.output.head
      val bits = Alias(BitOrAgg(tagged.output.last).toAggregateExpression(), "_set_mask")()
      val build = Aggregate(Seq(key), Seq(key, bits), tagged)
      val filtered = first.semi.copy(joinType = Inner, right = build)
      val input = first.lookup.copy(left = Project(first.lookup.left.output :+
        bits.toAttribute, filtered))
      val sums = parts.zipWithIndex.map { case (b, i) =>
        val bit = Literal(1 << i)
        val member = EqualTo(BitwiseAnd(bits.toAttribute, bit), bit)
        val term = If(member, first.value, Literal.create(null, first.value.dataType))
        Alias(b.sum.copy(child = term).toAggregateExpression(), b.total.name)(
          b.total.exprId, b.total.qualifier, Some(b.total.metadata))
      }
      // A present group with all-null measures still participates in the inner join.
      val seen = Alias(BitOrAgg(bits.toAttribute).toAggregateExpression(), "_seen_sets")()
      val grouped = Aggregate(Seq(first.group), (first.group +: sums) :+ seen, input)
      val valid = And(IsNotNull(first.group),
        EqualTo(seen.toAttribute, Literal((1 << parts.size) - 1)))
      val output = parts.zip(sums).flatMap { case (b, s) =>
        val k = b.group
        Seq(Alias(first.group, k.name)(k.exprId, k.qualifier, Some(k.metadata)), s.toAttribute)
      }
      Project(output, Filter(valid, grouped))
    }

    def combine(a: Aggregate, b: Aggregate, c: Aggregate, x: EqualTo, y: EqualTo,
        anchored: Boolean): Option[LogicalPlan] = for {
      l <- branch(a)
      m <- branch(b)
      r <- branch(c)
      if (x.children ++ y.children).forall(_.isInstanceOf[Attribute])
      if x.references == AttributeSet(Seq(l.group, m.group)) &&
        y.references == AttributeSet(Seq(if (anchored) l.group else m.group, r.group))
      if l.common.sameResult(m.common) && l.common.sameResult(r.common)
      parts = Seq(l, m, r)
      if parts.map(_.semi.right.stats.sizeInBytes).sum <= plan.conf.autoBroadcastJoinThreshold
    } yield merge(parts)

    plan.transformUp {
      case j @ Join(Join(a: Aggregate, b: Aggregate, Inner, Some(x: EqualTo), JoinHint.NONE),
          c: Aggregate, Inner, Some(y: EqualTo), JoinHint.NONE)
          if j.outputSet.size == j.output.size =>
        combine(a, b, c, x, y, anchored = false).getOrElse(j)
      // When the sums join a common input, keep its join and both residuals.
      case j @ Join(Project(cols, Join(anchor @ Join(base, a: Aggregate, Inner,
          Some(_: EqualTo), JoinHint.NONE), b: Aggregate, Inner, Some(And(x: EqualTo, p)),
          JoinHint.NONE)), c: Aggregate, Inner, Some(And(y: EqualTo, q)), JoinHint.NONE)
          if cols.forall(_.isInstanceOf[Attribute]) && j.deterministic &&
            !p.throwable && !q.throwable && j.subqueriesAll.isEmpty &&
            (base.outputSet ++ a.outputSet ++ b.outputSet ++ c.outputSet).size ==
              base.output.size + a.output.size + b.output.size + c.output.size =>
        combine(a, b, c, x, y, anchored = true).map { grouped =>
          Project(j.output, Filter(q, Filter(p, anchor.copy(right = grouped))))
        }.getOrElse(j)
    }
  }

  // Put the union on the producer side of a private group shuffle. Keep the
  // branch ordinal in the group: summing all rows directly would change the
  // per-branch decimal overflow and null semantics of the original two sums.
  private def groupUnionSums(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.EvalMode
    import org.apache.spark.sql.catalyst.expressions.aggregate.Complete
    import org.apache.spark.sql.catalyst.plans.logical.{GlobalLimit, LocalLimit, Sort}
    import org.apache.spark.sql.types.DecimalType

    lazy val conf = new RapidsConf(SQLConf.get)
    case class Branch(agg: Aggregate, group: Attribute, value: Attribute)
    def branch(p: LogicalPlan): Option[Branch] = p match {
      case a @ Aggregate(Seq(k: Attribute), Seq(out: Attribute,
          Alias(AggregateExpression(s @ Sum(v: Attribute, _), Complete, false, None, _), _)),
          _, None) if k.semanticEquals(out) && !k.semanticEquals(v) &&
            v.dataType.isInstanceOf[DecimalType] &&
            s.evalContext.evalMode == EvalMode.LEGACY =>
        Some(Branch(a, k, v))
      case _ => None
    }

    // Only the terminal top-k path can align the two reader stages below.
    plan match {
      case limit @ GlobalLimit(Literal(n: Int, _), local @ LocalLimit(_, sort @ Sort(_, true,
          outer @ Aggregate(Seq(key: Attribute), _, u: Union, None), _)))
          if n > 0 && n < SQLConf.get.topKSortFallbackThreshold &&
            u.children.size >= 2 && !u.byName && !u.allowMissingCol && u.deterministic &&
            u.output.size == 2 && key.semanticEquals(u.output.head) &&
            plan.subqueriesAll.isEmpty &&
            SQLConf.get.adaptiveExecutionEnabled && conf.isSqlEnabled &&
            SQLConf.get.coalesceShufflePartitionsEnabled &&
            SQLConf.get.pipelinedShuffleFullPlanAQEEnabled &&
            !SQLConf.get.getConf(SQLConf.REQUIRE_ALL_CLUSTER_KEYS_FOR_DISTRIBUTION) &&
            PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf) =>
        val inputs = u.children.flatMap(branch)
        inputs.headOption match {
          case Some(Branch(first, k, v)) if inputs.size == u.children.size &&
              inputs.forall { b =>
                b.group.dataType == k.dataType && b.group.nullable == k.nullable &&
                  b.value.dataType == v.dataType && b.value.nullable == v.nullable &&
                  b.agg.output.last.dataType == first.output.last.dataType
              } =>
            val tagged = Union(inputs.zipWithIndex.map { case (b, i) =>
              Project(Seq(b.group, b.value, Alias(Literal(i), "_source_group")()), b.agg.child)
            })
            val grouped = first.copy(groupingExpressions = Seq(k, tagged.output.last),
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
          if hint.rightHint.exists(_.strategy.contains(SHUFFLE_HASH)) &&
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

  def applySafeSubplanMerging(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.ScalarSubquery
    import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, LogicalPlan}
    import org.apache.spark.sql.catalyst.trees.TreePattern.{CTE, PLAN_EXPRESSION}
    import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
    import org.apache.spark.sql.internal.SQLConf

    val folded =
      if (plan.resolved && !plan.isStreaming && plan.containsPattern(PLAN_EXPRESSION)) {
        foldSelfMembership(plan)
      } else {
        plan
      }
    val semiPlan = optimizeSmallDomainSemiJoins(
      if (folded.resolved && !folded.isStreaming) {
        combineMembershipSums(filterProbeBeforeOuterJoin(folded))
      } else folded)
    val basePlan = if (semiPlan.resolved && !semiPlan.isStreaming) {
      val grouped = groupUnionSums(
        constrainFactPairs(filterBeforeJoinChain(projectRollupMeasure(semiPlan))))
      val pruned = pruneImpliedLookupBounds(grouped)
      val conf = pruned.conf
      if (StreamingStageGroup.enabled(conf) && conf.adaptiveExecutionEnabled &&
          conf.pipelinedShuffleFullPlanAQEEnabled &&
          PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))) {
        mergeLookupSums(pruned)
      } else {
        pruned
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
          org.apache.spark.sql.execution.planmerging.MergeSubplans(basePlan)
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

    def completedShuffle(node: SparkPlan): Boolean = node match {
      case q: ShuffleQueryStageExec => q.isMaterialized
      case r: AQEShuffleReadExec => completedShuffle(r.child)
      case _ => false
    }

    def directInnerShuffle(node: SparkPlan): Option[ShuffleExchangeExec] = node match {
      case s: ShuffleExchangeExec if s.outputPartitioning.numPartitions > 1 => Some(s)
      case _: FileSourceScanExec |
           _: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanExecBase |
           _: BroadcastExchangeLike => None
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
              (ex.child match {
                case a: HashAggregateExec => !a.isStreaming && completedShuffle(a.child) &&
                  a.expressions.forall(_.deterministic) && a.subqueriesAll.isEmpty
                case _ => false
              }) =>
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

  private def rawLeafFileScanBytes(plan: SparkPlan): Option[Long] = {
    var total = 0L
    var sawLeaf = false
    def walk(p: SparkPlan): Boolean = p match {
      case f: FileSourceScanExec =>
        sawLeaf = true
        total = math.min(Long.MaxValue / 2, total + math.max(0L, f.relation.location.sizeInBytes))
        true
      case g: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
        sawLeaf = true
        total = math.min(Long.MaxValue / 2, total + math.max(0L, g.relation.location.sizeInBytes))
        true
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec => false
      case other => other.children.forall(walk)
    }
    if (walk(plan) && sawLeaf) Some(total) else None
  }

  /**
   * Fix 1: Slot-matched pipelined partition coalescing for internal exchanges (strictly below an
   * ancestor `Aggregate` or `ShuffleExchangeExec` so output file counts are never altered) whose
   * build side fits GPU VRAM, plus GPU `SortMergeJoin -> ShuffledHashJoin` promotion on 96 GB GPUs
   * when `preferSortMergeJoin=false` so AQE materializes `BuildRight` and streams `left` live into
   * multiplexed `GpuWriteFilesExec`.
   */
  private def optimizeLiveZeroD2hStagePrep(plan: SparkPlan, conf: SQLConf): SparkPlan = {
    if (!StreamingStageGroupPlanning.hasZeroD2hLivePolicy(conf) ||
        !isWriteSinkSubtree(plan) ||
        !isUcxPipelinedEligible(plan, conf)) {
      return plan
    }
    val scOpt = Option(plan.session).map(_.sparkContext)
      .orElse(org.apache.spark.SparkContext.getActive)
    val (executors, totalSlots) = scOpt.map { sc =>
      val prof = sc.resourceProfileManager.defaultResourceProfile
      val slots = math.max(2, sc.maxNumConcurrentTasks(prof))
      val execs = if (sc.isLocal) {
        1
      } else {
        val live = sc.getExecutorIds().size
        if (live > 0) live else math.max(1, sc.conf.getInt("spark.executor.instances", 1))
      }
      (execs, slots)
    }.getOrElse((1, 16))
    val slotsPerExec = math.max(2, totalSlots / executors)
    val rapidsConf = new RapidsConf(conf)
    val perGpuBytes = rapidsConf.rmmExactAlloc
      .orElse(org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
        .streamingStageGroupCapacity.map(_._1))
      .orElse(Option(com.nvidia.spark.rapids.GpuDeviceManager.getMemorySize).filter(_ > 0L))
      .getOrElse(24L << 30)
    val clusterVramBytes = perGpuBytes * executors.toLong
    // Count distinct stage boundaries so multi-hop pipelines (e.g. DualScan -> Join -> Agg)
    // divide live consumer slots across concurrent consumer stages within totalSlots.
    var consumerStagesEst = 0
    plan.foreach {
      case _: org.apache.spark.sql.execution.joins.ShuffledHashJoinExec |
           _: org.apache.spark.sql.execution.joins.SortMergeJoinExec =>
        consumerStagesEst += 1
      case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec
          if agg.children.headOption.exists {
            case _: ShuffleExchangeExec => true
            case _ => false
          } =>
        consumerStagesEst += 1
      case _ =>
    }
    val stageDivisor = math.max(1, math.min(3, consumerStagesEst))
    val writeSinkExtra = if (isWriteSinkSubtree(plan)) 1 else 0
    val effStages = math.min(3, stageDivisor + writeSinkExtra)
    val usableConsumerPool = math.max(2 * executors, totalSlots - executors * 3)
    val perExecLive = if (effStages >= 2) {
      math.max(2, math.min(4, usableConsumerPool / (executors * effStages)))
    } else if (slotsPerExec <= 8) {
      math.max(2, slotsPerExec / 2 - 1)
    } else {
      math.max(2, math.min(6, (slotsPerExec * 3) / 8))
    }
    val targetLiveParts = math.max(2, executors * perExecLive)
    // Conservative compressed-to-GPU expansion bound: 4x raw file bytes <= 38% of cluster VRAM.
    val maxInternalCompressedScanBytes = (clusterVramBytes * 38L) / 400L

    // 1. When preferSortMergeJoin=false under a write sink, promote Inner SortMergeJoin to
    //    ShuffledHashJoin when compressed build scan bytes fit within 32% of cluster VRAM
    //    (GpuOverrides replaces SortMergeJoin with GpuShuffledSymmetricHashJoin anyway).
    val maxPromoteScanBytes = (clusterVramBytes * 32L) / 100L
    val afterJoinPromote = if (!conf.preferSortMergeJoin && isWriteSinkSubtree(plan)) {
      plan.transformDown {
        case smj: org.apache.spark.sql.execution.joins.SortMergeJoinExec
            if smj.joinType == Inner && smj.condition.isEmpty && !smj.isSkewJoin =>
          (smj.left, smj.right) match {
            case (SortExec(_, false, lEx: ShuffleExchangeExec, _),
                  SortExec(_, false, rEx: ShuffleExchangeExec, _)) =>
              val rBytesOpt = rawLeafFileScanBytes(rEx.child)
              val lBytesOpt = rawLeafFileScanBytes(lEx.child)
              val buildRightOk = rBytesOpt.exists(_ <= maxPromoteScanBytes)
              val buildLeftOk = lBytesOpt.exists(_ <= maxPromoteScanBytes)
              if (buildRightOk || buildLeftOk) {
                val buildSide = if (buildRightOk && lBytesOpt.forall(rBytesOpt.get <= _)) {
                  org.apache.spark.sql.catalyst.optimizer.BuildRight
                } else if (buildLeftOk) {
                  org.apache.spark.sql.catalyst.optimizer.BuildLeft
                } else {
                  org.apache.spark.sql.catalyst.optimizer.BuildRight
                }
                val shj = org.apache.spark.sql.execution.joins.ShuffledHashJoinExec(
                  smj.leftKeys, smj.rightKeys, Inner, buildSide, None, lEx, rEx,
                  isSkewJoin = false)
                shj.copyTagsFrom(smj)
                shj
              } else {
                smj
              }
            case _ => smj
          }
      }
    } else {
      plan
    }

    // 2. Symmetrically right-size internal hash exchanges strictly underneath an ancestor
    //    Aggregate or ShuffleExchangeExec when build-side scan fits single-pass GPU VRAM.
    def resizeShuffleInUnaryChain(node: SparkPlan, newParts: Int): Option[SparkPlan] = node match {
      case s: ShuffleExchangeExec
          if s.outputPartitioning.isInstanceOf[HashPartitioning] &&
            !s.logicalLink.exists(
              _.getTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true)) =>
        val hp = s.outputPartitioning.asInstanceOf[HashPartitioning]
        val upd = s.copy(outputPartitioning = hp.copy(numPartitions = newParts))
        upd.copyTagsFrom(s)
        upd.copyPipelinedTransportStateFrom(s)
        Some(upd)
      case p: ProjectExec =>
        resizeShuffleInUnaryChain(p.child, newParts).map(c => p.copy(child = c))
      case f: FilterExec =>
        resizeShuffleInUnaryChain(f.child, newParts).map(c => f.copy(child = c))
      case s: SortExec if !s.global =>
        resizeShuffleInUnaryChain(s.child, newParts).map(c => s.copy(child = c))
      case _ => None
    }

    def findHashExchangeParts(node: SparkPlan): Option[(Int, SparkPlan)] = node match {
      case s: ShuffleExchangeExec if s.outputPartitioning.isInstanceOf[HashPartitioning] =>
        val hp = s.outputPartitioning.asInstanceOf[HashPartitioning]
        Some((hp.numPartitions, s.child))
      case p: ProjectExec => findHashExchangeParts(p.child)
      case f: FilterExec => findHashExchangeParts(f.child)
      case s: SortExec if !s.global => findHashExchangeParts(s.child)
      case _ => None
    }

    def maxLeafScanBytesInSubtree(node: SparkPlan): Option[Long] = {
      var maxB = 0L
      var found = false
      node.foreach {
        case f: FileSourceScanExec =>
          found = true
          maxB = math.max(maxB, f.relation.location.sizeInBytes)
        case g: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
          found = true
          maxB = math.max(maxB, g.relation.location.sizeInBytes)
        case _ =>
      }
      if (found) Some(maxB) else None
    }

    def walkInternal(
        node: SparkPlan,
        underRepartitionOrAgg: Boolean,
        mustPreservePartCount: Boolean): SparkPlan = node match {
      case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
        val allowResizeHere =
          !mustPreservePartCount && (underRepartitionOrAgg || !isWriteSinkSubtree(plan))
        // An Aggregate without a child ShuffleExchange inherits its child's partitioning, so
        // propagate mustPreservePartCount unless a ShuffleExchange sits in between.
        val mapped = agg.mapChildren(walkInternal(_,
          underRepartitionOrAgg = underRepartitionOrAgg || !isWriteSinkSubtree(plan),
          mustPreservePartCount = mustPreservePartCount))
        if (allowResizeHere) {
          mapped.children.headOption.flatMap(findHashExchangeParts) match {
            case Some((nParts, exChild))
                if nParts > targetLiveParts &&
                  maxLeafScanBytesInSubtree(exChild).exists(_ <= maxInternalCompressedScanBytes) =>
              resizeShuffleInUnaryChain(mapped.children.head, targetLiveParts)
                .map(nc => mapped.withNewChildren(Seq(nc)))
                .getOrElse(mapped)
            case _ => mapped
          }
        } else {
          mapped
        }
      case s: ShuffleExchangeExec =>
        // A ShuffleExchange establishes a new partitioning boundary, so its child need not
        // preserve the parent's partition count.
        s.mapChildren(walkInternal(_, underRepartitionOrAgg = true, mustPreservePartCount = false))
      case u: UnionExec =>
        u.mapChildren(walkInternal(_, underRepartitionOrAgg, mustPreservePartCount = true))
      case shj: org.apache.spark.sql.execution.joins.ShuffledHashJoinExec =>
        val mapped = shj.mapChildren(walkInternal(_,
          underRepartitionOrAgg = underRepartitionOrAgg,
          mustPreservePartCount = true))
          .asInstanceOf[org.apache.spark.sql.execution.joins.ShuffledHashJoinExec]
        if (underRepartitionOrAgg && !mustPreservePartCount) {
          (findHashExchangeParts(mapped.left), findHashExchangeParts(mapped.right)) match {
            case (Some((lp, lChild)), Some((rp, rChild)))
                if lp == rp && lp > targetLiveParts =>
              val minScanOpt = (rawLeafFileScanBytes(lChild), rawLeafFileScanBytes(rChild)) match {
                case (Some(lb), Some(rb)) => Some(math.min(lb, rb))
                case (Some(lb), None) => Some(lb)
                case (None, Some(rb)) => Some(rb)
                case _ => None
              }
              if (minScanOpt.exists(_ <= maxInternalCompressedScanBytes)) {
                (resizeShuffleInUnaryChain(mapped.left, targetLiveParts),
                  resizeShuffleInUnaryChain(mapped.right, targetLiveParts)) match {
                  case (Some(nl), Some(nr)) =>
                    val upd = mapped.copy(left = nl, right = nr)
                    upd.copyTagsFrom(mapped)
                    upd
                  case _ => mapped
                }
              } else {
                mapped
              }
            case _ => mapped
          }
        } else {
          mapped
        }
      case smj: org.apache.spark.sql.execution.joins.SortMergeJoinExec =>
        val mapped = smj.mapChildren(walkInternal(_,
          underRepartitionOrAgg = underRepartitionOrAgg,
          mustPreservePartCount = true))
          .asInstanceOf[org.apache.spark.sql.execution.joins.SortMergeJoinExec]
        if (underRepartitionOrAgg && !mustPreservePartCount) {
          (findHashExchangeParts(mapped.left), findHashExchangeParts(mapped.right)) match {
            case (Some((lp, lChild)), Some((rp, rChild)))
                if lp == rp && lp > targetLiveParts =>
              val minScanOpt = (rawLeafFileScanBytes(lChild), rawLeafFileScanBytes(rChild)) match {
                case (Some(lb), Some(rb)) => Some(math.min(lb, rb))
                case (Some(lb), None) => Some(lb)
                case (None, Some(rb)) => Some(rb)
                case _ => None
              }
              if (minScanOpt.exists(_ <= maxInternalCompressedScanBytes)) {
                (resizeShuffleInUnaryChain(mapped.left, targetLiveParts),
                  resizeShuffleInUnaryChain(mapped.right, targetLiveParts)) match {
                  case (Some(nl), Some(nr)) =>
                    val upd = mapped.copy(left = nl, right = nr)
                    upd.copyTagsFrom(mapped)
                    upd
                  case _ => mapped
                }
              } else {
                mapped
              }
            case _ => mapped
          }
        } else {
          mapped
        }
      case other if other.children.size >= 2 =>
        other.mapChildren(walkInternal(_, underRepartitionOrAgg, mustPreservePartCount = true))
      case other =>
        other.mapChildren(walkInternal(_, underRepartitionOrAgg, mustPreservePartCount))
    }

    val isWriteRoot = isWriteSinkSubtree(afterJoinPromote)
    walkInternal(
      afterJoinPromote,
      underRepartitionOrAgg = !isWriteRoot,
      mustPreservePartCount = isWriteRoot)
  }

  private def immediateStageShuffleExchanges(node: SparkPlan): Seq[ShuffleExchangeExec] =
    node match {
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
           _: BroadcastExchangeLike =>
        Nil
      case s: ShuffleExchangeExec =>
        Seq(s)
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) =>
        Seq(s)
      case _: Exchange =>
        Nil
      case other =>
        other.children.flatMap(immediateStageShuffleExchanges)
    }

  def prepareAqeQueryStagePrep(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.plans.physical.RangePartitioning
    markWriteSinkQueries(plan)
    val unwrappedCte = elideRedundantCteRebalance(plan)
    val flipped = flipLargeFactBuildBroadcastJoins(unwrappedCte)
    val preUcx = isUcxPipelinedEligible(flipped, flipped.conf)
    val elidedAgg = if (preUcx) flipped else elideLinearHighArityPushedAggregates(flipped)
    val cleanedRaw = elideTinyScanBloomSubqueries(elidedAgg)
    val cleaned = optimizeLiveZeroD2hStagePrep(cleanedRaw, cleanedRaw.conf)
    val conf = cleaned.conf
    val ucx = isUcxPipelinedEligible(cleaned, conf)
    val multicastReuseEnabled = RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)
    val skipPureSinkAndSort =
      RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)
    if (ucx && skipPureSinkAndSort) {
      val hostPoolBytes = org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
        .shuffleHostBytes(new RapidsConf(conf), 16L * 1024L * 1024L * 1024L)
      val totalSlots = org.apache.spark.SparkContext.getActive.map { sc =>
        val prof = sc.resourceProfileManager.defaultResourceProfile
        math.max(1, sc.maxNumConcurrentTasks(prof))
      }.getOrElse(16)
      val isWriteQuery = isWriteSinkSubtree(cleaned)
      val advisory = math.max(1L, conf.getConf(SQLConf.ADVISORY_PARTITION_SIZE_IN_BYTES))
      val exceedsTinyWriteFastPath = estimatedPlanBytes(cleaned) * 8 > BigInt(advisory)
      val misSizedMultiWave = (cleaned +: cleaned.subqueriesAll).flatMap { scope =>
        scope.collect {
          case s: ShuffleExchangeExec
              if (s.outputPartitioning.numPartitions > totalSlots * 2 &&
                  estimatedPlanBytes(s.child) * 4 > BigInt(hostPoolBytes)) ||
                (isWriteQuery &&
                  exceedsTinyWriteFastPath &&
                  conf.coalesceShufflePartitionsEnabled &&
                  advisory >= 16L * 1024L * 1024L &&
                  s.shuffleOrigin !=
                    org.apache.spark.sql.execution.exchange.REPARTITION_BY_NUM &&
                  s.outputPartitioning.numPartitions > totalSlots &&
                  estimatedPlanBytes(s.child) * 8 <
                    BigInt(s.outputPartitioning.numPartitions) * BigInt(advisory)) =>
            s
        }
      }
      val rangeSampledExchanges = (cleaned +: cleaned.subqueriesAll).flatMap { scope =>
        scope.collect {
          case rEx: ShuffleExchangeExec
              if rEx.outputPartitioning.isInstanceOf[RangePartitioning] &&
                rEx.outputPartitioning.numPartitions > 1 &&
                (isWriteQuery ||
                  estimatedPlanBytes(rEx.child) * 4 > BigInt(hostPoolBytes / 4L)) =>
            rEx +: immediateStageShuffleExchanges(rEx.child)
        }.flatten
      }
      val sinkOrSortCanons =
        (pureSinkOrImmediateSortExchanges(cleaned) ++ misSizedMultiWave ++ rangeSampledExchanges)
          .map(regularCanonicalForm).toSet
      if (sinkOrSortCanons.nonEmpty) {
        tagExchangesForMaterialization(cleaned, sinkOrSortCanons)
      }
    }
    val canUseDeferReuse = ucx && multicastReuseEnabled && conf.exchangeReuseEnabled &&
      conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(conf) &&
      RapidsConf.SQL_ENABLED.get(conf) &&
      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))
    val deferrableCanons = if (canUseDeferReuse) {
      StreamingExchangeReuse.deferrableCanonicalPlans(cleaned)
    } else {
      Set.empty[SparkPlan]
    }
    val mayReuse = if (ucx &&
        (!multicastReuseEnabled || org.apache.spark.SparkContext.getActive.exists(!_.isLocal))) {
      val deduped = ReuseExchangeAndSubquery.reuseShufflesAndSubqueries(cleaned)
      val mustMaterializeCanon = mutable.HashSet.empty[SparkPlan]
      if (!multicastReuseEnabled) {
        val (_, _, sharedCanons) = collectSharedShuffleState(cleaned)
        mustMaterializeCanon ++= sharedCanons
      }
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
      val directByKey = mutable.HashMap.empty[Int, ShuffleExchangeExec]
      dedupScopes.foreach { scope =>
        scope.foreach {
          case s: ShuffleExchangeExec => directByKey.put(s.pipelinedReuseKey, s)
          case _ =>
        }
      }
      dedupScopes.foreach { scope =>
        scope.foreach {
          case ReusedExchangeExec(_, s: ShuffleExchangeExec)
              if !multicastReuseEnabled || s.outputPartitioning.numPartitions > 1 =>
            val target = directByKey.getOrElse(s.pipelinedReuseKey, s)
            if (!deferrableCanons.contains(target.canonicalized)) {
              if (target.shuffleOrigin ==
                  org.apache.spark.sql.execution.exchange.REPARTITION_BY_NUM) {
                mustMaterializeCanon += target.canonicalized
              } else {
                target.foreach {
                  case inner: ShuffleExchangeExec
                      if (!multicastReuseEnabled || inner.outputPartitioning.numPartitions > 1) &&
                         !deferrableCanons.contains(inner.canonicalized) =>
                    mustMaterializeCanon += inner.canonicalized
                  case _ =>
                }
              }
            }
          case _ =>
        }
      }

      if (mustMaterializeCanon.nonEmpty) {
        val snapshot = mustMaterializeCanon.toSet
        execIdOpt.foreach { eid =>
          execReuseCanonCache.synchronized {
            execReuseCanonCache.put(eid, snapshot)
          }
        }
        tagExchangesForMaterialization(cleaned, snapshot)
      }
      if (!multicastReuseEnabled) {
        false
      } else if (deferrableCanons.nonEmpty) {
        true
      } else if (conf.coalesceShufflePartitionsEnabled) {
        mustMaterializeCanon.nonEmpty &&
          StreamingExchangeReuse.sameStageKeys(deduped, pipelinedOnly = false).nonEmpty
      } else {
        mustMaterializeCanon.nonEmpty || dedupScopes.size > 1
      }
    } else {
      ucx && multicastReuseEnabled
    }
    val skipSinkKey = RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.key
    val hasExplicitSkipSink =
      conf.getConfString(skipSinkKey, null) != null ||
        conf.getConfString(skipSinkKey.replace("cudf", "rapids"), null) != null
    val wantMulticastInCore = if (ucx) multicastReuseEnabled else true
    conf.setConfString(
      "spark.sql.adaptive.pipelinedShuffle.multicastReuse.enabled", wantMulticastInCore.toString)
    if (ucx && StreamingStageGroupPlanning.readerWaves(cleaned) &&
        conf.getConfString(
          "spark.sql.adaptive.pipelinedShuffle.maxPartitionToSlotRatio", null) == null) {
      conf.setConfString("spark.sql.adaptive.pipelinedShuffle.maxPartitionToSlotRatio", "12")
    }
    val afterSinkSortOverride =
      if (hasExplicitSkipSink) {
        val skipVal =
          RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)
        conf.setConfString(
          "spark.sql.adaptive.pipelinedShuffle.selectiveCostGate.enabled", skipVal.toString)
        if (!skipVal && conf.pipelinedShuffleFullPlanAQEEnabled && ucx) {
          org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle.apply(cleaned)
        } else {
          cleaned
        }
      } else {
        cleaned
      }
    val writeTuned = if (ucx && conf.coalesceShufflePartitionsEnabled &&
        conf.pipelinedShuffleFullPlanAQEEnabled && isWriteSinkSubtree(afterSinkSortOverride)) {
      tuneWriteSinkStagePrep(afterSinkSortOverride, conf)
    } else {
      afterSinkSortOverride
    }
    val reuseDeferred = if (mayReuse && multicastReuseEnabled && conf.exchangeReuseEnabled &&
        conf.pipelinedShuffleFullPlanAQEEnabled &&
        StreamingStageGroup.enabled(conf) && RapidsConf.SQL_ENABLED.get(conf) &&
        PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))) {
      StreamingExchangeReuse.defer(writeTuned)
    } else {
      writeTuned
    }
    promoteDualSideJoinFrontiers(reuseDeferred, deferInAqePrep = true)
  }

  private val parquetColBoundsCache =
    new java.util.concurrent.ConcurrentHashMap[(String, String), Option[(Long, Long)]]()

  private def lookupParquetColLongBounds(
      fs: org.apache.spark.sql.execution.datasources.HadoopFsRelation,
      colName: String): Option[(Long, Long)] = {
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
              val inFile = org.apache.parquet.hadoop.util.HadoopInputFile.fromPath(
                new org.apache.hadoop.fs.Path(uri), hadoopConf)
              com.nvidia.spark.rapids.Arm.withResource(
                org.apache.parquet.hadoop.ParquetFileReader.open(inFile)
              ) { reader =>
                val blocks = reader.getFooter.getBlocks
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
  private val SMALL_GLOBAL_SORT_MAX_BYTES: BigInt = BigInt(32L * 1024L * 1024L)
  private val MAX_BCAST_DOMAIN_ROWS: Int = 262144
  private val MAX_DOMAIN_BROADCAST_BYTES = 8L * 1024 * 1024
  private val MAX_EXACT_IN_VALUES: Int = 32
  private val MAX_DENSE_DOMAIN_VALUES: Int = 4096
  private val MAX_RANGE_SPAN_FRACTION: BigDecimal = BigDecimal("0.85")

  private final case class LabelSplit(lastLowKey: Long, low: Int, high: Int)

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

  private final case class BroadcastKeyDomain(
      nonNullCount: Int,
      minLong: Long,
      maxLong: Long,
      exactSmallValues: Option[Seq[Long]],
      isDenseRange: Boolean = false,
      labels: Option[LabelSplit] = None)

  private final case class BroadcastKeyConstraint(
      bcKeyId: (Int, Int),
      targetExprId: org.apache.spark.sql.catalyst.expressions.ExprId,
      domain: BroadcastKeyDomain)

  // Identity hashes can collide, and a domain must never outlive its broadcast.
  private val broadcastDomainCache = new java.util.WeakHashMap[
    org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch,
    Map[Int, BroadcastKeyDomain]]()

  private val pushedBcBoundsTag =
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

  private def isSmallMaterializedSortInput(exchange: ShuffleExchangeExec): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.Final
    import org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    val node = exchange.child
    // A grouped final reduction cannot increase the partial row count. Avoid a
    // range sampling job for up to 64 MiB of measured partials, not scan estimates.
    def smallFinalReduction(bytes: BigInt): Boolean = node match {
      case a: HashAggregateExec if bytes <= 64L * 1024 * 1024 =>
        exchange.shuffleOrigin == ENSURE_REQUIREMENTS && !a.isStreaming &&
          a.child.isInstanceOf[ShuffleQueryStageExec] && a.groupingExpressions.nonEmpty &&
          a.aggregateExpressions.nonEmpty && a.aggregateExpressions.forall(_.mode == Final) &&
          StreamingStageGroup.enabled(node.conf) && isUcxPipelinedEligible(node, node.conf)
      case _ => false
    }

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
          allReady && (totalBytes <= SMALL_GLOBAL_SORT_MAX_BYTES || smallFinalReduction(totalBytes))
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
             isSmallMaterializedSortInput(s) =>
        s.copy(outputPartitioning = singlePart)
      case other =>
        other.transformUp {
          case sort @ SortExec(_, true, s: ShuffleExchangeExec, _)
              if rangeCls.isInstance(s.outputPartitioning) &&
                 s.outputPartitioning.numPartitions > 1 &&
                 isSmallMaterializedSortInput(s) =>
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

  private def toIntegralOrDateLiteral(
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

  // Decide before AQE starts the build. A driverless stage completes with a shuffle ID,
  // which cannot supply completedBatch's exact keys, bounds or labels. Keep small key
  // domains on the standard path without collecting a second copy of a large build.
  def requiresBroadcastPayload(build: BroadcastExchangeExec): Boolean = {
    import org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode

    def smallKeyDomain: Boolean = build.mode match {
      case HashedRelationBroadcastMode(keys, false) =>
        keys.exists(k => isIntegralOrDateType(k.dataType)) &&
          build.child.logicalLink.exists(_.stats.sizeInBytes <= MAX_DOMAIN_BROADCAST_BYTES)
      case _ => false
    }

    // Even a materialized driverless shuffle remains an RDD dependency of the probe.
    // Spark rejects pipelined producers with indeterminate round-robin ancestors.
    isUcxPipelinedEligible(build, build.conf) &&
      (hasIndeterminateAncestor(build.child) ||
        (StreamingStageGroup.enabled(build.conf) && smallKeyDomain))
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

  private def extractBroadcastKeyDomain(
      bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec,
      colOrdinal: Int,
      dt: org.apache.spark.sql.types.DataType): Option[(Int, BroadcastKeyDomain)] = {
    if (!bqs.isMaterialized || colOrdinal < 0 || !isIntegralOrDateType(dt)) {
      None
    } else {
      val inner = bqs.plan match {
        case ReusedExchangeExec(_, b) => b
        case b => b
      }
      inner match {
        case gpuBc: GpuBroadcastExchangeExec if gpuBc.relationFuture.isDone =>
          completedBatch(gpuBc).flatMap { serBatch =>
            val bcId = gpuBc.id
            val cached = broadcastDomainCache.synchronized {
              Option(broadcastDomainCache.get(serBatch)).flatMap(_.get(colOrdinal))
            }
            if (cached.isDefined) {
              cached.map(bcId -> _)
            } else {
              try {
                val computed = com.nvidia.spark.rapids.Arm.withResource(serBatch.hostBatch) { cb =>
                  val rows = cb.numRows()
                  if (rows == 0 || cb.numCols() <= colOrdinal) {
                    BroadcastKeyDomain(0, 0L, -1L, Some(Nil))
                  } else {
                    val col = cb.column(colOrdinal)
                    var lo = Long.MaxValue
                    var hi = Long.MinValue
                    var nonNull = 0
                    val smallSet = new mutable.HashSet[Long]()
                    var keepSmall = true
                    var i = 0
                    while (i < rows) {
                      if (!col.isNullAt(i)) {
                        val v: Long = dt match {
                          case org.apache.spark.sql.types.ByteType => col.getByte(i).toLong
                          case org.apache.spark.sql.types.ShortType => col.getShort(i).toLong
                          case org.apache.spark.sql.types.IntegerType |
                               org.apache.spark.sql.types.DateType => col.getInt(i).toLong
                          case _ => col.getLong(i)
                        }
                        nonNull += 1
                        if (v < lo) lo = v
                        if (v > hi) hi = v
                        if (keepSmall) {
                          smallSet.add(v)
                          if (smallSet.size > MAX_DENSE_DOMAIN_VALUES) {
                            keepSmall = false
                            smallSet.clear()
                          }
                        }
                      }
                      i += 1
                    }
                    val exactSeq = if (nonNull == 0) {
                      Some(Nil)
                    } else if (keepSmall && smallSet.size <= MAX_EXACT_IN_VALUES) {
                      Some(smallSet.toSeq.sorted)
                    } else {
                      None
                    }
                    val dense = nonNull > 0 &&
                      keepSmall &&
                      hi >= lo &&
                      (hi - lo + 1L) == smallSet.size.toLong
                    val labels = if (dense && colOrdinal == 0 && dt == LongType &&
                        rows == nonNull && rows == smallSet.size && cb.numCols() == 2 &&
                        cb.column(1).dataType() == IntegerType) {
                      labelSplit(cb, lo)
                    } else {
                      None
                    }
                    BroadcastKeyDomain(nonNull, lo, hi, exactSeq, dense, labels)
                  }
                }
                broadcastDomainCache.synchronized {
                  val previous = Option(broadcastDomainCache.get(serBatch)).getOrElse(Map.empty)
                  broadcastDomainCache.put(serBatch, previous.updated(colOrdinal, computed))
                }
                Some((bcId, computed))
              } catch {
                case scala.util.control.NonFatal(_) => None
              }
            }
          }
        case _ => None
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

  private def isPartitionKey(scan: FileSourceScanExec, attr: Attribute): Boolean =
    scan.relation.partitionSchema.exists(field => scan.conf.resolver(field.name, attr.name))

  private def buildScanDomainPredicates(
      scan: FileSourceScanExec,
      attr: Attribute,
      domain: BroadcastKeyDomain)
    : (Seq[org.apache.spark.sql.catalyst.expressions.Expression],
       Seq[org.apache.spark.sql.catalyst.expressions.Expression]) = {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.types._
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
      (rangePreds, rangePreds)
    } else {
      val admitRange = isPartitionKey(scan, attr) || (scan.relation match {
        case fs: org.apache.spark.sql.execution.datasources.HadoopFsRelation =>
          // Use existing column statistics to decide whether a range is selective.
          // Both predicate endpoints still come from the completed broadcast.
          val known = for {
            link <- scan.logicalLink
            if scan.conf.cboEnabled && StreamingStageGroup.enabled(scan.conf) &&
              fs.fileFormat.isInstanceOf[ParquetFileFormat]
            stat <- link.stats.attributeStats.get(attr)
            lo <- stat.min.collect { case n: Number => n.longValue() }
            hi <- stat.max.collect { case n: Number => n.longValue() }
          } yield (lo, hi)
          known.orElse(lookupParquetColLongBounds(fs, attr.name))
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
      domain.exactSmallValues match {
        case Some(vals) =>
          val typedSet: Set[Any] = vals.map { v =>
            (dt match {
              case ByteType => java.lang.Byte.valueOf(v.toByte)
              case ShortType => java.lang.Short.valueOf(v.toShort)
              case IntegerType | DateType => java.lang.Integer.valueOf(v.toInt)
              case _ => java.lang.Long.valueOf(v)
            }): Any
          }.toSet
          val inPred =
            if (vals.size <= 32) In(attr, vals.map(toIntegralOrDateLiteral(_, dt)))
            else InSet(attr, typedSet)
          val scanPreds = if (vals.size <= 32) rangePreds :+ inPred else rangePreds
          (scanPreds, rangePreds :+ inPred)
        case None =>
          (rangePreds, rangePreds)
      }
    }
  }

  private def pushBroadcastKeyBoundsToScans(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Alias, Expression}
    import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
    import org.apache.spark.sql.catalyst.plans.{Inner, LeftAnti, LeftOuter, LeftSemi, RightOuter}
    import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, ShuffledHashJoinExec, SortMergeJoinExec}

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
      case ProjectExec(list, child) if list.exists(_.semanticEquals(key)) =>
        enforcesDomain(child, key, domain)
      case FilterExec(cond, child) =>
        val low = toIntegralOrDateLiteral(domain.minLong, key.dataType)
        val high = toIntegralOrDateLiteral(domain.maxLong, key.dataType)
        def contains(e: Expression, target: Expression): Boolean = e match {
          case And(l, r) => contains(l, target) || contains(r, target)
          case other => other.semanticEquals(target)
        }
        val exact = if (domain.minLong == domain.maxLong) {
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
              // Density proves membership. For an inner join we must also prove
              // there is exactly one matching build row per non-null key.
              d.isDenseRange && (bhj.joinType == LeftSemi ||
                d.maxLong - d.minLong == d.nonNullCount.toLong - 1L) &&
                enforcesDomain(newLeft, key, d)
            }
          case _ => false
        }
        def unchangedJoin: SparkPlan = {
          if ((newLeft eq bhj.left) && (newRight eq bhj.right)) bhj
          else bhj.copy(left = newLeft, right = newRight)
        }
        if (redundant) newLeft else (streamKeys, buildKeys, buildPlan.output) match {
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
        val partitionPreds = mutable.ArrayBuffer.empty[Expression]
        val addedScanPreds = mutable.ArrayBuffer.empty[Expression]
        val addedFilterPreds = mutable.ArrayBuffer.empty[Expression]
        var nextTags = already
        active.foreach { c =>
          val tagKey = (c.bcKeyId._1 * 31 + c.bcKeyId._2, c.targetExprId)
          if (!nextTags.contains(tagKey)) {
            scan.output.find(_.exprId == c.targetExprId).foreach { attr =>
              val (sPreds, fPreds) = buildScanDomainPredicates(scan, attr, c.domain)
              if (fPreds.nonEmpty) {
                // FileIndex prunes directories before the reader sees data filters.
                // Use the full exact set here even when too large for Parquet pushdown.
                if (isPartitionKey(scan, attr)) partitionPreds ++= fPreds
                else addedScanPreds ++= sPreds
                addedFilterPreds ++= fPreds
                nextTags = nextTags + tagKey
              }
            }
          }
        }
        if (addedFilterPreds.isEmpty) {
          scan
        } else {
          val updatedScan = scan.copy(
            partitionFilters = scan.partitionFilters ++ partitionPreds,
            dataFilters = scan.dataFilters ++ addedScanPreds)
          updatedScan.copyTagsFrom(scan)
          updatedScan.setTagValue(pushedBcBoundsTag, nextTags)
          val combined = addedFilterPreds.reduceLeft(org.apache.spark.sql.catalyst.expressions.And)
          FilterExec(combined, updatedScan)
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

    // Repeating an identical probe row cannot change a group's bitwise OR.
    // Only compact locally: the outer aggregate still combines partitions.
    plan.transformUp {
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

  private def compactAggregateShuffles(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Ascending, Concat, GetMapValue, If,
      Murmur3Hash, NamedExpression, Substring}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Count, Final, Partial}
    import org.apache.spark.sql.catalyst.optimizer.BuildRight
    import org.apache.spark.sql.catalyst.util.{ArrayBasedMapData, GenericArrayData}
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
    import org.apache.spark.sql.execution.window.{Partial => PartialRank, WindowGroupLimitExec}
    import org.apache.spark.sql.types.MapType
    import org.apache.spark.unsafe.types.UTF8String

    lazy val shared = plan.collect {
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => s.pipelinedReuseKey
    }.toSet

    // Only actual conjuncts on the probe input prove the range and reject nulls.
    // File statistics, estimates and predicates nested under OR are not sufficient.
    def nonNegativeMax(input: SparkPlan, key: Attribute): Option[Long] = {
      def conjuncts(e: Expression): Seq[Expression] = e match {
        case And(l, r) => conjuncts(l) ++ conjuncts(r)
        case _ => Seq(e)
      }
      def predicates(node: SparkPlan): Seq[Expression] = node match {
        case FilterExec(cond, child) => conjuncts(cond) ++ predicates(child)
        case _ => Nil
      }
      val terms = predicates(input)
      val lower = terms.exists {
        case GreaterThanOrEqual(a: Attribute, Literal(lo: Long, LongType)) =>
          a.semanticEquals(key) && lo >= 0
        case _ => false
      }
      if (lower) {
        terms.collect {
          case LessThanOrEqual(a: Attribute, Literal(hi: Long, LongType))
              if a.semanticEquals(key) && hi >= 0 => hi
        }.minOption
      } else {
        None
      }
    }

    // The date distinguishes groups but is not returned. Reserve the code after
    // the last day for NULL and leave the sign bit clear for arithmetic decoding.
    def packFrequencyKeys(f: HashAggregateExec, s: ShuffleExchangeExec,
        hp: HashPartitioning, j: BroadcastHashJoinExec): Option[SparkPlan] = {
      val keys = f.groupingExpressions
      for {
        id <- keys.collectFirst {
          case a: Attribute if a.dataType == LongType && j.left.outputSet.contains(a) => a
        }
        day <- keys.collectFirst {
          case a: Attribute if a.dataType == DateType && j.right.outputSet.contains(a) => a
        }
        if f.resultExpressions.forall {
          case a: Attribute => a.semanticEquals(id) || f.aggregateAttributes.contains(a)
          case Alias(a: Attribute, _) => a.semanticEquals(id) || f.aggregateAttributes.contains(a)
          case _ => false
        }
        maxId <- nonNegativeMax(j.left, id)
        stage <- unwrapMaterializedBroadcastStage(j.right)
        index = j.right.output.indexWhere(_.semanticEquals(day))
        domain <- extractBroadcastKeyDomain(stage, index, DateType).map(_._2)
        if domain.nonNullCount > 0
        nullCode = domain.maxLong - domain.minLong + 1
        bits = java.lang.Long.SIZE - java.lang.Long.numberOfLeadingZeros(nullCode)
        if bits < Integer.SIZE && maxId <= (Int.MaxValue >> bits)
      } yield {
        val offset = DateDiff(day, Literal(domain.minLong.toInt, DateType))
        val code = Coalesce(Seq(offset, Literal(nullCode.toInt)))
        val packed = Alias(BitwiseOr(ShiftLeft(Cast(id, IntegerType), Literal(bits)), code),
          "_frequency_key")()
        val grouped = Seq(packed.toAttribute)
        val shuffle = s.copy(outputPartitioning = hp.copy(expressions = grouped),
          child = ProjectExec(Seq(packed), j))
        shuffle.copyTagsFrom(s)
        shuffle.copyPipelinedTransportStateFrom(s)
        val decoded = Cast(ShiftRight(packed.toAttribute, Literal(bits)), LongType)
        val output = f.resultExpressions.map {
          case a: Attribute if a.semanticEquals(id) =>
            Alias(decoded, a.name)(a.exprId, a.qualifier, Some(a.metadata))
          case alias @ Alias(a: Attribute, _) if a.semanticEquals(id) =>
            Alias(decoded, alias.name)(alias.exprId, alias.qualifier, Some(alias.metadata))
          case other => other
        }
        f.copy(groupingExpressions = grouped, requiredChildDistributionExpressions = Some(grouped),
          resultExpressions = output, child = shuffle)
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
          p.child match {
            case ProjectExec(_, j: BroadcastHashJoinExec)
                if s.shuffleOrigin == ENSURE_REQUIREMENTS =>
              packFrequencyKeys(complete, s, hp, j).getOrElse(complete)
            case _ => complete
          }
        case _ => f
      }
    }

    // For a rollup below a partial rank, carry small dimension values through
    // the private aggregate shuffle at their proven width. Never use sampled
    // scan statistics here: the exact broadcast supplying the key is required.
    case class Encoding(key: Attribute, encode: Expression => Expression, decode: Expression,
        lookup: Option[(BroadcastHashJoinExec, Attribute)] = None) {
      def deferred: Boolean = lookup.isDefined || decode.isInstanceOf[GetMapValue]
    }

    // A high-cardinality string cannot use a small literal map. If the materialized
    // build proves a one-to-one correspondence, carry its key and reuse that exact
    // broadcast to restore the few rows that survive partial ranking.
    def surrogate(child: SparkPlan, value: Attribute, out: Attribute,
        output: AttributeSet): Option[Encoding] = child match {
      case p @ ProjectExec(cols, j: BroadcastHashJoinExec) if j.joinType == Inner &&
          j.buildSide == BuildRight && !j.isSkewJoin && j.condition.isEmpty &&
          j.rightKeys.size == 1 && j.right.outputSet.contains(value) &&
          j.right.outputSet.size == j.right.output.size &&
          (j.left.outputSet ++ output).intersect(j.right.outputSet).isEmpty &&
          p.outputSet.size == p.output.size && cols.exists {
            case a: Attribute => a.semanticEquals(value)
            case _ => false
          } =>
        for {
          id <- j.rightKeys.headOption.collect { case a: Attribute if a.dataType == LongType => a }
          if j.right.outputSet.contains(id) && !p.outputSet.contains(id)
          stage <- unwrapMaterializedBroadcastStage(j.right)
          if stage.getRuntimeStatistics.sizeInBytes <= SMALL_GLOBAL_SORT_MAX_BYTES
          build <- Option(stage.plan).collect { case g: GpuBroadcastExchangeExec => g }
          batch <- completedBatch(build, 2 * MAX_BCAST_DOMAIN_ROWS)
          if batch.numRows > 1024
          if com.nvidia.spark.rapids.Arm.withResource(batch.hostBatch) { cb =>
            val ids = cb.column(j.right.output.indexWhere(_.semanticEquals(id)))
            val labels = cb.column(j.right.output.indexWhere(_.semanticEquals(value)))
            val seenIds = mutable.HashSet.empty[Int]
            val seenLabels = mutable.HashSet.empty[UTF8String]
            (0 until cb.numRows()).forall { i =>
              !ids.isNullAt(i) && ids.getLong(i).isValidInt &&
                seenIds.add(ids.getLong(i).toInt) &&
                (labels.isNullAt(i) || seenLabels.add(labels.getUTF8String(i)))
            }
          }
        } yield {
          // Real NULLs and rolled-up NULLs must not acquire an arbitrary build key.
          val key = AttributeReference("_surrogate_" + out.name, IntegerType, out.nullable)()
          Encoding(key, e => If(IsNotNull(e), Cast(id, IntegerType), Literal(null, IntegerType)),
            value.withNullability(true), Some(j -> id))
        }
      case _ => None
    }

    class Restore {
      val columns = mutable.Map.empty[Attribute, NamedExpression]
      var lookup: Option[(Attribute, BroadcastHashJoinExec)] = None
      var partitionKey: Option[Attribute] = None

      def apply(ranked: SparkPlan): SparkPlan = {
        if (columns.isEmpty) {
          ranked
        } else {
          val joined = lookup.map { case (key, join) =>
            // Left outer preserves every grouping set, including null keys.
            join.copy(leftKeys = Seq(Cast(key, LongType)), left = ranked,
              joinType = org.apache.spark.sql.catalyst.plans.LeftOuter)
          }.getOrElse(ranked)
          ProjectExec(ranked.output.map(a => columns.getOrElse(a, a)), joined)
        }
      }
    }

    // For fixed-width identifiers keep only the varying middle. Verify every
    // byte: substring indexes characters, and the grouping must remain binary.
    def identifier(exchange: SparkPlan, index: Int, out: Attribute): Option[Encoding] = {
      val batch = exchange match {
        case b: GpuBroadcastExchangeExec if b.relationFuture.isDone => completedBatch(b)
        case _ => None
      }
      batch.filter(_.numRows <= MAX_DENSE_DOMAIN_VALUES).flatMap { data =>
        com.nvidia.spark.rapids.Arm.withResource(data.hostBatch) { cb =>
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
              Some(Encoding(key, e => Substring(e, Literal(start + 1), Literal(end - start)),
                Concat(Seq(prefix, key, suffix))))
            } else {
              None
            }
          }
        }
      }
    }

    // Hashes are codes only after checking injectivity on the entire broadcast.
    // Copy strings before the host batch closes. Limit the reverse dictionary
    // since a literal map may be expanded for each surviving rank row.
    def label(exchange: SparkPlan, index: Int, out: Attribute,
        allowUnique: Boolean): Option[Encoding] = {
      val maxLabels = 1024
      val maxWidth = 64
      val batch = exchange match {
        case b: GpuBroadcastExchangeExec if b.relationFuture.isDone =>
          completedBatch(b, 2 * MAX_BCAST_DOMAIN_ROWS)
        case _ => None
      }
      batch.flatMap { data =>
        com.nvidia.spark.rapids.Arm.withResource(data.hostBatch) { cb =>
          val col = cb.column(index)
          val labels = mutable.LinkedHashMap.empty[Int, UTF8String]
          val valid = (0 until cb.numRows()).forall { i =>
            col.isNullAt(i) || {
              val value = col.getUTF8String(i)
              val code = value.hashCode()
              value.numBytes() <= maxWidth && labels.getOrElseUpdate(code, value.copy()) == value &&
                labels.size <= maxLabels
            }
          }
          if (valid && labels.nonEmpty && (labels.size * 2 < cb.numRows() ||
              (allowUnique && cb.numRows() <= maxLabels))) {
            val dict = new ArrayBasedMapData(new GenericArrayData(labels.keys.toArray),
              new GenericArrayData(labels.values.toArray))
            val lookup = Literal.create(dict, MapType(IntegerType, StringType, false))
            val key = AttributeReference("_label_" + out.name, IntegerType, out.nullable)()
            // UTF8String.hashCode and Spark's single-string hash use seed 42.
            Some(Encoding(key, e => If(IsNotNull(e), new Murmur3Hash(Seq(e)),
              Literal(null, IntegerType)), GetMapValue(lookup, key)))
          } else {
            None
          }
        }
      }
    }

    def encoding(node: SparkPlan, key: Attribute, out: Attribute,
        repeated: Boolean, smallLabels: Boolean): Option[Encoding] = node match {
      case p: ProjectExec if p.outputSet.size == p.output.size && p.projectList.exists {
          case a: Attribute => a.semanticEquals(key)
          case _ => false
        } => encoding(p.child, key, out, repeated, smallLabels)
      case j: BroadcastHashJoinExec if j.joinType == Inner && j.buildSide == BuildRight &&
          !j.isSkewJoin && j.left.outputSet.intersect(j.right.outputSet).isEmpty =>
        if (j.left.outputSet.contains(key)) {
          encoding(j.left, key, out, repeated, smallLabels)
        } else {
          val index = j.right.output.indexWhere(_.semanticEquals(key))
          unwrapMaterializedBroadcastStage(j.right).flatMap { stage =>
            if (index < 0 || j.right.output(index).dataType != key.dataType) {
              None
            } else if (key.dataType == StringType) {
              if (repeated) label(stage.plan, index, out, allowUnique = false)
              else if (smallLabels) label(stage.plan, index, out, allowUnique = true)
                .orElse(identifier(stage.plan, index, out))
              else identifier(stage.plan, index, out)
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
                Encoding(attr, e => Cast(e, dt), Cast(attr, LongType))
              }
            }
          }
        }
      case _ => None
    }

    def compact(fin: HashAggregateExec, s: ShuffleExchangeExec, hp: HashPartitioning,
        partial: HashAggregateExec, expand: ExpandExec, rank: WindowGroupLimitExec,
        restore: Restore): SparkPlan = {
      val keys = partial.groupingExpressions
      // A collision-free code preserves partition equality, not string order.
      // Only rebind the grouping prefix of the partial rank's own local sort.
      val partition = rank.partitionSpec match {
        case Seq(a: Attribute) if a.dataType == StringType &&
            StreamingStageGroup.enabled(plan.conf) &&
            !rank.orderSpec.exists(_.references.contains(a)) &&
            !rank.rankLikeFunction.references.contains(a) =>
          rank.child match {
            case s: SortExec if s.global ||
                s.sortOrder != (SortOrder(a, Ascending) +: rank.orderSpec) => None
            case _ => Some(a)
          }
        case _ => None
      }
      val required = rank.references ++ (rank.child match {
        case sort: SortExec => sort.references
        case _ => AttributeSet.empty
      })
      val replacements = expand.output.zipWithIndex.flatMap { case (out, i) =>
        val bindPartition = partition.exists(_.semanticEquals(out))
        val canDefer = (!required.contains(out) || bindPartition) && fin.outputSet.contains(out)
        val values = expand.projections.map(_(i)).filterNot {
          case Literal(null, dt) if dt == out.dataType => true
          case _ => false
        }
        values.headOption.collect {
          case a: Attribute if a.dataType == out.dataType &&
              (a.dataType == LongType || (a.dataType == StringType &&
                (values.size == 1 || canDefer))) &&
              values.forall {
                case v: Attribute => v.semanticEquals(a)
                case _ => false
              } && keys.exists(_.semanticEquals(out)) => a
        }.flatMap { a =>
          val encoded = encoding(expand.child, a, out, values.size > 1,
            smallLabels = partition.isDefined && canDefer)
          if (bindPartition) {
            restore.partitionKey = encoded.filter(_.deferred).map(_.key)
            encoded
          } else encoded.orElse {
            if (a.dataType == StringType && values.size > 1 && restore.lookup.isEmpty &&
                StreamingStageGroup.enabled(plan.conf)) {
              surrogate(expand.child, a, out, fin.outputSet).map { code =>
                restore.lookup = code.lookup.map { case (join, _) => (code.key, join) }
                code
              }
            } else {
              None
            }
          }
        }.map(out.exprId -> _)
      }.toMap
      def replace(a: NamedExpression): NamedExpression =
        replacements.get(a.exprId).map(_.key).getOrElse(a)
      if (replacements.isEmpty) {
        fin
      } else {
        // Compute each repeated code once per input row, not once per grouping set.
        val codes = mutable.LinkedHashMap.empty[Attribute, Alias]
        val projections = expand.projections.map(_.zip(expand.output).map { case (e, attr) =>
          replacements.get(attr.exprId).map { code =>
            if (e.isInstanceOf[Literal]) Literal.create(null, code.key.dataType)
            else if (code.deferred) {
              codes.getOrElseUpdate(attr, Alias(code.encode(e), code.key.name)()).toAttribute
            } else code.encode(e)
          }.getOrElse(e)
        })
        val child = if (codes.isEmpty) expand.child else {
          val used = AttributeSet(projections.flatten.flatMap(_.references))
          val input = expand.child match {
            case p: ProjectExec if restore.lookup.isDefined =>
              val ids = replacements.values.flatMap(_.lookup.map(_._2))
              p.copy(projectList = p.projectList ++ ids)
            case other => other
          }
          ProjectExec(input.output.filter(used.contains) ++ codes.values, input)
        }
        val input = expand.copy(projections = projections, child = child,
          output = expand.output.map(a => replacements.get(a.exprId).map(_.key).getOrElse(a)))
        val grouped = keys.map(replace)
        val next = partial.copy(groupingExpressions = grouped,
          resultExpressions = partial.resultExpressions.map(replace), child = input)
        val shuffle = s.copy(outputPartitioning = hp.copy(expressions = grouped), child = next)
        shuffle.copyTagsFrom(s)
        shuffle.copyPipelinedTransportStateFrom(s)
        val output = fin.resultExpressions.map { e =>
          replacements.get(e.exprId).map { code =>
            val decoded = Alias(code.decode, e.name)(e.exprId, e.qualifier, Some(e.metadata))
            if (code.deferred) {
              restore.columns.put(code.key, decoded)
              code.key
            } else {
              decoded
            }
          }.getOrElse(e)
        }
        fin.copy(groupingExpressions = grouped,
          requiredChildDistributionExpressions = Some(grouped),
          resultExpressions = output, child = shuffle)
      }
    }

    def rewrite(node: SparkPlan, rank: WindowGroupLimitExec, restore: Restore): SparkPlan =
        node match {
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
                compact(f, s, hp, p, e, rank, restore)
              case _ => f
            }
          case _ => f
        }
      case other => other
    }

    plan.transformUp {
      case filter @ FilterExec(GreaterThan(tested: Attribute, Literal(_: Long, LongType)),
          f: HashAggregateExec) =>
        filter.withNewChildren(Seq(frequencyCount(f, tested)))
      case s: ShuffleExchangeExec if s.child.isInstanceOf[WindowGroupLimitExec] &&
          s.child.asInstanceOf[WindowGroupLimitExec].mode == PartialRank =>
        val limit = s.child.asInstanceOf[WindowGroupLimitExec]
        val restore = new Restore
        val ranked = limit.mapChildren {
          case sort: SortExec => sort.mapChildren(rewrite(_, limit, restore))
          case child => rewrite(child, limit, restore)
        }
        val bound = restore.partitionKey.map { key =>
          val child = ranked.children.head match {
            case sort: SortExec =>
              val local = sort.copy(sortOrder = SortOrder(key, Ascending) +: limit.orderSpec)
              local.copyTagsFrom(sort)
              local
            case other => other
          }
          val rebound = limit.copy(partitionSpec = Seq(key), child = child)
          rebound.copyTagsFrom(limit)
          rebound
        }.getOrElse(ranked)
        s.withNewChildren(Seq(restore(bound)))
    }
  }

  // Pipelined reductions have no map statistics for AQE to coalesce. Only resize a
  // private final aggregation under top-k, never a join input or a user repartition.
  private def coalesceTerminalGroups(plan: SparkPlan): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial}
    import org.apache.spark.sql.catalyst.optimizer.BuildLeft
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec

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

    def lookupWidth(p: HashAggregateExec): Option[Int] = {
      // Keep four reducers for partial batches: the final group count does not
      // bound how often a group occurs across distinct mapper outputs.
      val maxGroupsPerReducer = 65536
      val keys = p.groupingExpressions
      if (keys.nonEmpty && keys.forall(_.isInstanceOf[Attribute])) {
        lookupBound(p.child, AttributeSet(keys)).collect {
          case groups if groups <= 4 * maxGroupsPerReducer => 4
          case groups if stageGroups && groups <= 8 * maxGroupsPerReducer => 8
        }
      } else {
        None
      }
    }

    // Partition partial groups by a subset of their keys when this also satisfies
    // the final aggregate. Keep the window's local sort and its exact distribution.
    def alignGroups(sort: SortExec, window: WindowExec): SparkPlan = sort.child match {
      case ShuffleExchangeExec(h: HashPartitioning, f: HashAggregateExec,
          ENSURE_REQUIREMENTS, None, true)
          if !f.isStreaming && f.aggregateExpressions.forall(_.mode == Final) &&
            h.expressions == window.partitionSpec &&
            h.expressions.size < f.groupingExpressions.size &&
            h.satisfies(f.requiredChildDistribution.head) && h.expressions.forall {
              case key: Attribute =>
                f.groupingExpressions.exists(_.semanticEquals(key)) &&
                  f.resultExpressions.exists {
                    case a: Attribute => a.semanticEquals(key)
                    case _ => false
                  }
              case _ => false
            } =>
        f.child match {
          case lower @ ShuffleExchangeExec(g: HashPartitioning, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, None, true)
              if g.numPartitions == h.numPartitions && g.expressions == f.groupingExpressions &&
                g.expressions == p.groupingExpressions && !p.isStreaming &&
                p.aggregateExpressions.forall(_.mode == Partial) =>
            val target = if (h.numPartitions > 4) {
              lookupWidth(p).filter(_ < h.numPartitions)
                .map(n => h.copy(numPartitions = n)).getOrElse(h)
            } else {
              h
            }
            val aligned = lower.copy(outputPartitioning = target)
            aligned.copyTagsFrom(lower)
            aligned.copyPipelinedTransportStateFrom(lower)
            sort.withNewChildren(Seq(f.withNewChildren(Seq(aligned))))
          case _ => sort
        }
      case _ => sort
    }

    def terminalWindow(node: SparkPlan): SparkPlan = node match {
      case _: FilterExec | _: ProjectExec => node.mapChildren(terminalWindow)
      case w: WindowExec if w.partitionSpec.nonEmpty && w.orderSpec.isEmpty =>
        w.child match {
          case s: SortExec if !s.global => w.withNewChildren(Seq(alignGroups(s, w)))
          case _ => w
        }
      case _ => node
    }

    def smallLookup(child: SparkPlan, keys: Seq[Expression]): Boolean = child match {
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
          bytes > 0 && bytes <= TINY_BCAST_JOIN_SORT_MAX_BYTES
        }
      case _ => false
    }

    plan match {
      case top @ TakeOrderedAndProjectExec(_, _, _, f: HashAggregateExec, _)
          if !f.isStreaming && top.subqueriesAll.isEmpty =>
        f.child match {
          case s @ ShuffleExchangeExec(h: HashPartitioning, p: HashAggregateExec,
              ENSURE_REQUIREMENTS, _, true)
              if h.numPartitions > 1 && h.expressions == f.groupingExpressions &&
                f.groupingExpressions == p.groupingExpressions &&
                f.aggregateExpressions.forall(_.mode == Final) &&
                p.aggregateExpressions.forall(_.mode == Partial) &&
                StreamingExchangeReuse.replayOwner(s).isEmpty &&
                !plan.exists {
                  case ReusedExchangeExec(_, r: ShuffleExchangeExec) =>
                    r.pipelinedReuseKey == s.pipelinedReuseKey
                  case _ => false
                } =>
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
                  inner.groupingExpressions.size == 2 && h.expressions.size == 1 &&
                  h.expressions.head.isInstanceOf[Attribute] &&
                  inner.groupingExpressions.head.semanticEquals(h.expressions.head) &&
                  inner.resultExpressions.headOption.exists(_.semanticEquals(h.expressions.head)) =>
                inner.child match {
                  case lower @ ShuffleExchangeExec(g: HashPartitioning, pre: HashAggregateExec,
                      ENSURE_REQUIREMENTS, None, true)
                      if !pre.isStreaming && pre.aggregateExpressions.forall(_.mode == Partial) &&
                        pre.child.isInstanceOf[UnionExec] &&
                        g.expressions == inner.groupingExpressions &&
                        g.expressions == pre.groupingExpressions &&
                        !plan.exists {
                          case ReusedExchangeExec(_, r: ShuffleExchangeExec) =>
                            r.pipelinedReuseKey == lower.pipelinedReuseKey
                          case _ => false
                        } &&
                        h.satisfies(inner.requiredChildDistribution.head) =>
                    // The union can change qualifiers on the same key. Bind
                    // the partition expression against the lower input.
                    val target = HashPartitioning(g.expressions.take(1), width)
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
          case _ => top
        }
      case top: TakeOrderedAndProjectExec if top.subqueriesAll.isEmpty &&
          !top.exists(_.isInstanceOf[ReusedExchangeExec]) =>
        top.mapChildren(terminalWindow)
      case _ => plan
    }
  }

  private val WRITE_SINK_QUERY_TAG =
    org.apache.spark.sql.catalyst.trees.TreeNodeTag[Boolean]("rapids.pipelined.writeSinkQuery")

  private def stampWriteSinkSubtree(node: SparkPlan): Unit = {
    node.foreach { n =>
      n.setTagValue(WRITE_SINK_QUERY_TAG, true)
      n.logicalLink.foreach(_.setTagValue(WRITE_SINK_QUERY_TAG, true))
      n match {
        case aqe: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec =>
          stampWriteSinkSubtree(aqe.inputPlan)
        case _ =>
      }
    }
  }

  private def markWriteSinkQueries(plan: SparkPlan): Unit = {
    plan.foreach {
      case v2: org.apache.spark.sql.execution.datasources.v2.V2TableWriteExec =>
        v2.children.foreach(stampWriteSinkSubtree)
      case gv2: org.apache.spark.sql.execution.datasources.v2.GpuV2TableWriteExec =>
        stampWriteSinkSubtree(gv2.child)
      case d: org.apache.spark.sql.execution.command.DataWritingCommandExec =>
        stampWriteSinkSubtree(d.child)
      case gd: com.nvidia.spark.rapids.GpuDataWritingCommandExec =>
        stampWriteSinkSubtree(gd.child)
      case wf: org.apache.spark.sql.execution.datasources.WriteFilesExecBase =>
        wf.children.foreach(stampWriteSinkSubtree)
      case gwf: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec =>
        stampWriteSinkSubtree(gwf.child)
      case _ =>
    }
  }

  private[exchange] def isWriteSinkSubtree(plan: SparkPlan): Boolean = {
    unwrapWriteSinkChild(plan).isDefined || plan.exists { n =>
      n.getTagValue(WRITE_SINK_QUERY_TAG).contains(true) ||
        n.logicalLink.exists(_.getTagValue(WRITE_SINK_QUERY_TAG).contains(true))
    }
  }

  private def tuneWriteSinkStagePrep(plan: SparkPlan, conf: SQLConf): SparkPlan = {
    val advisory = math.max(1L, conf.getConf(SQLConf.ADVISORY_PARTITION_SIZE_IN_BYTES))
    val defaultParts = conf.numShufflePartitions
    if (defaultParts <= 8 || estimatedPlanBytes(plan) * 8 > BigInt(advisory)) {
      return plan
    }
    val preview = org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle.apply(plan)
    val hasStage = preview.exists(
      _.isInstanceOf[org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec])
    if (hasStage ||
        preview.exists(_.isInstanceOf[ReusedExchangeExec]) ||
        preview.exists {
          case s: ShuffleExchangeExec => !s.pipelined && s.outputPartitioning.numPartitions > 1
          case _ => false
        }) {
      return plan
    }

    var hasPipelinedDefaultHash = false
    var allDefaultResizable = true
    preview.foreach {
      case s: ShuffleExchangeExec if s.outputPartitioning.numPartitions == defaultParts =>
        val validOrigin =
          s.shuffleOrigin == ENSURE_REQUIREMENTS || s.shuffleOrigin == REPARTITION_BY_COL
        if (!validOrigin || !s.outputPartitioning.isInstanceOf[HashPartitioning]) {
          allDefaultResizable = false
        } else if (s.pipelined) {
          hasPipelinedDefaultHash = true
        }
      case _ =>
    }
    if (!hasPipelinedDefaultHash || !allDefaultResizable) {
      return plan
    }

    val gpuTasks = RapidsConf.CONCURRENT_GPU_TASKS.get(conf).map(_.intValue()).getOrElse(2)
    val gpuFloor = org.apache.spark.SparkContext.getActive.map { sc =>
      val execCount = if (sc.isLocal) 1 else math.max(1, sc.getExecutorMemoryStatus.size - 1)
      math.max(4, execCount * math.max(1, gpuTasks))
    }.getOrElse(4)
    val cfgMin = conf.getConf(SQLConf.COALESCE_PARTITIONS_MIN_PARTITION_NUM)
      .map(_.intValue()).getOrElse(4)
    val minParts = math.min(defaultParts, math.max(gpuFloor, cfgMin))
    val inflatedBytes = estimatedPlanBytes(plan) * 4
    val rawTarget =
      ((inflatedBytes + BigInt(advisory) - 1) / BigInt(advisory)).min(BigInt(defaultParts)).toInt
    val wantParts = math.max(minParts, rawTarget)
    if (wantParts * 2 > defaultParts) {
      plan
    } else {
      plan.transformUp {
        case s @ ShuffleExchangeExec(hp: HashPartitioning, _, _, _, _)
            if hp.numPartitions == defaultParts =>
          val upd = s.copy(outputPartitioning = hp.copy(numPartitions = wantParts))
          upd.copyTagsFrom(s)
          upd.copyPipelinedTransportStateFrom(s)
          upd
      }
    }
  }

  def applyPreOverridePlanRules(plan: SparkPlan): SparkPlan = {
    markWriteSinkQueries(plan)
    if (com.nvidia.spark.rapids.GpuOverrides.isInAqeQueryStagePrep) {
      // Tag the real exchange, not the temporary AQE placement node.
      plan.transformUp { case deferred: DeferredHashExchange => deferred.exchange }
    } else {
      val conf = plan.conf
      if (conf.adaptiveExecutionEnabled) {
        val withCollapsedSort = elideLinearHighArityPushedAggregates(
          collapseSmallGlobalSortExchange(plan))
        val withPushedBounds = compactMembershipProbes(
          pushBroadcastKeyBoundsToScans(withCollapsedSort))
        // When AQE materializes a ShuffleQueryStageExec (e.g. CTE stageCache reuse or < 128 MiB
        // dimension stage) and runs `reOptimize`, newly planned ShuffleExchangeExec nodes in the
        // final ResultQueryStage start with `pipelined = false`. Re-run `AQEEnablePipelinedShuffle`
        // on that post-reOptimize CPU plan before `GpuOverrides` converts exchanges to GPU.
        def reselect(rawInput: SparkPlan, allowLeafSubstage: Boolean = false): SparkPlan = {
          val input = if (!conf.preferSortMergeJoin &&
              StreamingStageGroupPlanning.hasZeroD2hLivePolicy(conf) &&
              isWriteSinkSubtree(rawInput) && isUcxPipelinedEligible(rawInput, conf)) {
            val rapidsConf = new RapidsConf(conf)
            val perGpuBytes = rapidsConf.rmmExactAlloc
              .orElse(org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
                .streamingStageGroupCapacity.map(_._1))
              .orElse(Option(com.nvidia.spark.rapids.GpuDeviceManager.getMemorySize)
                .filter(_ > 0L))
              .getOrElse(24L << 30)
            val execs = Option(rawInput.session).map(_.sparkContext)
              .orElse(org.apache.spark.SparkContext.getActive)
              .map { sc =>
                if (sc.isLocal) 1 else math.max(1, sc.conf.getInt("spark.executor.instances", 1))
              }.getOrElse(1)
            val maxBuildStats = BigInt((perGpuBytes * execs.toLong * 45L) / 100L)
            rawInput.transformDown {
              case smj: org.apache.spark.sql.execution.joins.SortMergeJoinExec
                  if smj.joinType == Inner && smj.condition.isEmpty && !smj.isSkewJoin =>
                (smj.left, smj.right) match {
                  case (SortExec(_, false,
                          sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec, _),
                        SortExec(_, false, rEx: ShuffleExchangeExec, _))
                      if sqs.isMaterialized &&
                        sqs.getRuntimeStatistics.sizeInBytes >= 0 &&
                        sqs.getRuntimeStatistics.sizeInBytes <= maxBuildStats =>
                    val shj = org.apache.spark.sql.execution.joins.ShuffledHashJoinExec(
                      smj.leftKeys, smj.rightKeys, Inner,
                      org.apache.spark.sql.catalyst.optimizer.BuildLeft,
                      None, sqs, rEx, isSkewJoin = false)
                    shj.copyTagsFrom(smj)
                    shj
                  case (SortExec(_, false, lEx: ShuffleExchangeExec, _),
                        SortExec(_, false,
                          sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec, _))
                      if sqs.isMaterialized &&
                        sqs.getRuntimeStatistics.sizeInBytes >= 0 &&
                        sqs.getRuntimeStatistics.sizeInBytes <= maxBuildStats =>
                    val shj = org.apache.spark.sql.execution.joins.ShuffledHashJoinExec(
                      smj.leftKeys, smj.rightKeys, Inner,
                      org.apache.spark.sql.catalyst.optimizer.BuildRight,
                      None, lEx, sqs, isSkewJoin = false)
                    shj.copyTagsFrom(smj)
                    shj
                  case _ => smj
                }
            }
          } else {
            rawInput
          }
          val skipSinkSort =
            RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)
          val hasStage = allowLeafSubstage || input.exists {
            case q: org.apache.spark.sql.execution.adaptive.QueryStageExec => q.isMaterialized
            case _ => false
          }
          val base = if ((hasStage || !skipSinkSort) && input.exists {
              case s: ShuffleExchangeExec => !s.pipelined
              case _ => false
            }) {
            if (!skipSinkSort) {
              val relaxed = conf.clone()
              relaxed.setConfString(
                "spark.sql.adaptive.pipelinedShuffle.selectiveCostGate.enabled", "false")
              SQLConf.withExistingConf(relaxed) {
                org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle.apply(input)
              }
            } else {
              org.apache.spark.sql.execution.adaptive.AQEEnablePipelinedShuffle.apply(input)
            }
          } else input
          val promoted = promoteDualSideJoinFrontiers(base)
          if (skipSinkSort) {
            import org.apache.spark.sql.catalyst.plans.physical.RangePartitioning
            val hostPoolBytes =
              org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
                .shuffleHostBytes(new RapidsConf(conf), 16L * 1024L * 1024L * 1024L)
            val totalSlots = org.apache.spark.SparkContext.getActive.map { sc =>
              val prof = sc.resourceProfileManager.defaultResourceProfile
              math.max(1, sc.maxNumConcurrentTasks(prof))
            }.getOrElse(16)
            val isWriteQuery = isWriteSinkSubtree(promoted)
            val advisory = math.max(1L, conf.getConf(SQLConf.ADVISORY_PARTITION_SIZE_IN_BYTES))
            val rangeSampledKeys = (promoted +: promoted.subqueriesAll).flatMap { scope =>
              scope.collect {
                case rEx: ShuffleExchangeExec
                    if rEx.outputPartitioning.isInstanceOf[RangePartitioning] &&
                      rEx.outputPartitioning.numPartitions > 1 &&
                      (isWriteQuery ||
                        estimatedPlanBytes(rEx.child) * 4 > BigInt(hostPoolBytes / 4L)) =>
                  rEx.pipelinedReuseKey +:
                    immediateStageShuffleExchanges(rEx.child).map(_.pipelinedReuseKey)
              }.flatten
            }.toSet
            promoted.transformUp {
              case s: ShuffleExchangeExec
                  if s.pipelined &&
                    (rangeSampledKeys.contains(s.pipelinedReuseKey) ||
                      s.logicalLink.exists(
                        _.getTagValue(
                          EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true)) ||
                      (s.outputPartitioning.numPartitions > totalSlots * 2 &&
                        estimatedPlanBytes(s.child) * 4 > BigInt(hostPoolBytes)) ||
                      (isWriteQuery &&
                        conf.coalesceShufflePartitionsEnabled &&
                        advisory >= 16L * 1024L * 1024L &&
                        s.shuffleOrigin !=
                          org.apache.spark.sql.execution.exchange.REPARTITION_BY_NUM &&
                        s.outputPartitioning.numPartitions > totalSlots &&
                        estimatedPlanBytes(s.child) * 8 <
                          BigInt(s.outputPartitioning.numPartitions) * BigInt(advisory))) =>
                val upd = s.copy(pipelined = false)
                upd.copyTagsFrom(s)
                upd
            }
          } else {
            promoted
          }
        }
        val reenabled = if (conf.pipelinedShuffleFullPlanAQEEnabled &&
            isUcxPipelinedEligible(withPushedBounds, conf)) {
          if (StreamingStageGroupPlanning.readerWaves(withPushedBounds) &&
              conf.getConfString(
                "spark.sql.adaptive.pipelinedShuffle.maxPartitionToSlotRatio", null) == null) {
            conf.setConfString("spark.sql.adaptive.pipelinedShuffle.maxPartitionToSlotRatio", "12")
          }
          withPushedBounds match {
            // AQE owns this map-stage output. Only reconsider inline probes and
            // aggregates below it. Leave range sampling and broadcast roots alone.
            case s: ShuffleExchangeExec if !s.pipelined &&
                (s.outputPartitioning.isInstanceOf[HashPartitioning] ||
                  (s.outputPartitioning ==
                    org.apache.spark.sql.catalyst.plans.physical.SinglePartition &&
                    !Thread.currentThread().getName.startsWith("subquery"))) &&
                StreamingStageGroupPlanning.readerWaves(s) =>
              s.mapChildren(reselect(
                _,
                allowLeafSubstage = s.shuffleOrigin ==
                  org.apache.spark.sql.execution.exchange.REPARTITION_BY_NUM))
            case rEx: ShuffleExchangeExec
                if rEx.outputPartitioning
                  .isInstanceOf[org.apache.spark.sql.catalyst.plans.physical.RangePartitioning] &&
                  rEx.outputPartitioning.numPartitions > 1 =>
              val hostPoolBytes =
                org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
                  .shuffleHostBytes(new RapidsConf(conf), 16L * 1024L * 1024L * 1024L)
              if (RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf) &&
                  (isWriteSinkSubtree(rEx) ||
                    estimatedPlanBytes(rEx.child) * 4 > BigInt(hostPoolBytes / 4L))) {
                val frontierKeys =
                  immediateStageShuffleExchanges(rEx.child).map(_.pipelinedReuseKey).toSet
                if (frontierKeys.isEmpty) {
                  rEx
                } else {
                  rEx.mapChildren(_.transformUp {
                    case s: ShuffleExchangeExec
                        if s.pipelined && frontierKeys.contains(s.pipelinedReuseKey) =>
                      val upd = s.copy(pipelined = false)
                      upd.copyTagsFrom(s)
                      upd
                  })
                }
              } else {
                rEx
              }
            case _: Exchange => withPushedBounds
            case other => reselect(other)
          }
        } else withPushedBounds
        val reduced = if (conf.coalesceShufflePartitionsEnabled &&
            conf.pipelinedShuffleFullPlanAQEEnabled && isUcxPipelinedEligible(reenabled, conf)) {
          coalesceTerminalGroups(reenabled)
        } else {
          reenabled
        }
        val compacted = compactAggregateShuffles(reduced)
        sanitizeAqePreOverridePlan(StreamingExchangeReuse.restore(compacted), conf)
      } else if (PipelinedShuffleEligibility.enabled(plan, conf) ||
          (!StreamingStageGroup.enabled(conf) && isUcxPipelinedEligible(plan, conf))) {
        val withReuse = if (conf.exchangeReuseEnabled) {
          ReuseExchangeAndSubquery.reuseShufflesAndSubqueries(plan)
        } else {
          plan
        }
        val rewritten = EnablePipelinedShuffle.apply(withReuse)
        val ucx = isUcxPipelinedEligible(rewritten, conf)
        val multicastReuse = RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)
        val skipSinkSort =
          RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)
        val blockedKeys = mutable.HashSet.empty[Int]
        if (skipSinkSort) {
          pureSinkOrImmediateSortExchanges(rewritten).foreach {
            case s: ShuffleExchangeExec => blockedKeys += s.pipelinedReuseKey
            case _ =>
          }
        }
        val (_, sharedKeys, _) = collectSharedShuffleState(rewritten)
        if (ucx && !multicastReuse) {
          blockedKeys ++= sharedKeys
        } else if (sharedKeys.nonEmpty) {
          // Even when multicast is enabled, never split a shared exchange into mixed
          // pipelined and regular copies across branches.
          (rewritten +: rewritten.subqueriesAll).foreach { scope =>
            scope.foreach {
              case s: ShuffleExchangeExec
                  if sharedKeys.contains(s.pipelinedReuseKey) && !s.pipelined =>
                blockedKeys += s.pipelinedReuseKey
              case _ =>
            }
          }
        }
        val gated = if (blockedKeys.isEmpty) {
          rewritten
        } else {
          StreamingStageGroupPlanning.demote(rewritten, blockedKeys.toSet)
        }
        if (conf.exchangeReuseEnabled) {
          unwrapRegularReusedExchanges(gated, conf)
        } else {
          gated
        }
      } else if (conf.getConf(SQLConf.DISTRIBUTED_PIPELINED_SHUFFLE_ENABLED)) {
        val multicastReuse = RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)
        val skipSinkSort =
          RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)
        val (sharedIds, _, _) = collectSharedShuffleState(plan)
        val sinkSortIds = if (skipSinkSort) {
          pureSinkOrImmediateSortExchanges(plan).map(_.id).toSet
        } else {
          Set.empty[Int]
        }
        val excludedIds = sinkSortIds ++ (if (!multicastReuse) sharedIds else Set.empty[Int])
        DistributedPipelinedShuffle.apply(plan) match {
          case PipelinedShuffleResultExec(inner, ids) =>
            val filteredIds = ids -- excludedIds
            if (filteredIds.nonEmpty) inner.setTagValue(gpuResultIdsTag, filteredIds)
            inner
          case other if StreamingStageGroup.enabled(conf) && isUcxPipelinedEligible(other, conf) =>
            // On a cluster without prepared receive, Spark tags eligible exchanges but
            // only installs its result wrapper for the native manager. UCX admits the
            // tagged GPU exchanges at collect time, after transition insertion.
            val sc = other.session.sparkContext
            if (!sc.isLocal && sc.cleaner.isDefined && !sc.conf.get(config.SPECULATION_ENABLED) &&
                !sc.conf.get(config.DYN_ALLOCATION_ENABLED) &&
                sc.conf.get(config.PIPELINED_GROUP_SLOT_CHECK_ENABLED)) {
              val ids = other.collect { case s: ShuffleExchangeExec =>
                s.getTagValue(DistributedPipelinedShuffle.candidate)
              }.flatten.toSet -- excludedIds
              if (ids.nonEmpty) other.setTagValue(gpuResultIdsTag, ids)
            }
            other
          case other =>
            other
        }
      } else {
        plan
      }
    }
  }

  private def isGpuEligibleScalarOrHashAgg(
      agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec): Boolean = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.BloomFilterAggregate
    import org.apache.spark.sql.execution.aggregate.{HashAggregateExec, ObjectHashAggregateExec}
    agg match {
      case _: HashAggregateExec => true
      case o: ObjectHashAggregateExec =>
        o.groupingExpressions.isEmpty && o.aggregateExpressions.nonEmpty &&
          o.aggregateExpressions.forall(_.aggregateFunction.isInstanceOf[BloomFilterAggregate])
      case _ => !agg.isInstanceOf[ObjectHashAggregateExec]
    }
  }

  // A global aggregate consumes its single partition to completion. A private
  // partial over scan branches needs just one reader, with no cross-job replay.
  private def privateScalarExchange(plan: SparkPlan): Option[Int] = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial}
    import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
    import org.apache.spark.sql.execution.aggregate.BaseAggregateExec

    def scan(p: SparkPlan): Boolean = p match {
      case _: FileSourceScanExec => true
      case p: ProjectExec => p.projectList.forall(_.deterministic) && scan(p.child)
      case f: FilterExec => f.condition.deterministic && scan(f.child)
      case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec =>
        val (probeSide, buildSide) =
          if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildRight) {
            (bhj.left, bhj.right)
          } else {
            (bhj.right, bhj.left)
          }
        val buildReady = buildSide match {
          case q: org.apache.spark.sql.execution.adaptive.QueryStageExec => q.isMaterialized
          case ReusedExchangeExec(_, _: BroadcastExchangeLike) => true
          case _ => false
        }
        buildReady && scan(probeSide)
      case _ => false
    }
    plan match {
      case f: BaseAggregateExec if !f.isStreaming && isGpuEligibleScalarOrHashAgg(f) &&
          f.groupingExpressions.isEmpty &&
          f.aggregateExpressions.nonEmpty && f.aggregateExpressions.forall(_.mode == Final) &&
          f.subqueriesAll.isEmpty =>
        f.child match {
          case s @ ShuffleExchangeExec(SinglePartition, p: BaseAggregateExec,
              ENSURE_REQUIREMENTS, None, true)
              if !p.isStreaming && isGpuEligibleScalarOrHashAgg(p) &&
                p.groupingExpressions.isEmpty &&
                p.aggregateExpressions.forall(_.mode == Partial) &&
                (scan(p.child) ||
                  (p.child.isInstanceOf[UnionExec] && p.child.children.forall(scan))) =>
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
   * 2) Only retain UCX reuse within one admitted stage or with a reserved sequential lease.
   *    Other plans use the original regular exchange and AQE's stage cache.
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
    val multicastReuseEnabled = RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)
    if (RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)) {
      pureSinkOrImmediateSortExchanges(plan).foreach {
        case s: ShuffleExchangeExec => demoteKeys += s.pipelinedReuseKey
        case _ =>
      }
    }
    if (isRapidsUcx && !multicastReuseEnabled) {
      val (_, sharedKeys, _) = collectSharedShuffleState(plan)
      demoteKeys ++= sharedKeys
    }
    val multicast = if (isRapidsUcx && multicastReuseEnabled && StreamingStageGroup.enabled(conf) &&
        conf.pipelinedShuffleFullPlanAQEEnabled && !isBroadcastStage && !inSubqueryThread &&
        reuseCountByKey.nonEmpty) {
      StreamingExchangeReuse.sameStageKeys(plan)
    } else Set.empty[Int]
    reuseCountByKey.foreach { case (k, cnt) =>
      if (!localPipeKeys.contains(k) ||
          (!multicast(k) && (isRapidsUcx || isSubStage || cnt >= 2))) {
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

    def sanitizeTree(p: SparkPlan): SparkPlan = {
      val regularByKey = mutable.HashMap.empty[Int, ShuffleExchangeExec]
      val directRewritten = p.transformUp {
        case s: ShuffleExchangeExec
            if s.pipelined && (((isBroadcastStage ||
              (inSubqueryThread && !privateScalar.contains(s.pipelinedReuseKey))) &&
              StreamingExchangeReuse.replayOwner(s).isEmpty) ||
              demoteKeys.contains(s.pipelinedReuseKey)) =>
          regularByKey.getOrElseUpdate(s.pipelinedReuseKey, {
            val regular = s.copy(pipelined = false)
            regular.copyTagsFrom(s)
            regular.copyPipelinedTransportStateFrom(s)
            regular
          })
        case s: ShuffleExchangeExec if !s.pipelined =>
          regularByKey.getOrElseUpdate(s.pipelinedReuseKey, s)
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
      directRewritten.transformUp {
        case r @ ReusedExchangeExec(output, s: ShuffleExchangeExec)
            if regularByKey.contains(s.pipelinedReuseKey) =>
          val target = regularByKey(s.pipelinedReuseKey)
          val updated = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
          updated.copyTagsFrom(r)
          updated
        case r @ ReusedExchangeExec(_, s: ShuffleExchangeExec)
            if !s.pipelined || !localPipeKeys.contains(s.pipelinedReuseKey) ||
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

  // GPU conversion introduces a private gather for the two halves of a final Top-N.
  // AQE has already chosen and materialized its inputs. Leave every upstream exchange
  // untouched and let normal group admission account for the single consumer.
  private def pipelineResultGather(plan: SparkPlan): SparkPlan = {
    import com.nvidia.spark.rapids.{GpuSinglePartitioning, GpuTopN}

    import org.apache.spark.sql.execution.adaptive.QueryStageExec

    plan match {
      case top: GpuTopN if plan.conf.adaptiveExecutionEnabled &&
          !plan.conf.pipelinedShuffleFullPlanAQEEnabled &&
          isUcxPipelinedEligible(plan, plan.conf) &&
          PipelinedShuffleEligibility.enabled(plan, plan.conf) &&
          StreamingStageGroup.enabled(plan.conf) &&
          !Thread.currentThread().getName.startsWith("subquery") =>
        top.child match {
          case g: GpuShuffleExchangeExec if !g.pipelined &&
              g.gpuOutputPartitioning == GpuSinglePartitioning &&
              g.shuffleOrigin == ENSURE_REQUIREMENTS && g.child.isInstanceOf[GpuTopN] &&
              g.child.exists(_.isInstanceOf[QueryStageExec]) &&
              !g.child.exists {
                case stage: QueryStageExec => !stage.isMaterialized
                case _: Exchange | _: ReusedExchangeExec => true
                case _ => false
              } && !hasIndeterminateAncestor(g.child) =>
            top.withNewChildren(Seq(g.withPipelinedShuffle))
          case _ => top
        }
      case _ => plan
    }
  }

  /**
   * Rewire `ReusedExchangeExec` leaves wrapping a pipelined CPU `ShuffleExchangeExec` to the
   * converted `GpuShuffleExchangeExec` right after `GpuOverrides` (before Spark's
   * `InsertTransitions` inspects `ReusedExchangeExec.supportsColumnar`).
   */
  def rewirePipelinedReusedExchanges(
      originalPlan: SparkPlan,
      convertedPlan: SparkPlan): SparkPlan = {
    if (com.nvidia.spark.rapids.GpuOverrides.isInAqeQueryStagePrep) {
      convertedPlan
    } else {
      originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
        convertedPlan.setTagValue(gpuResultIdsTag, ids)
      }
      val resultPlan = pipelineResultGather(convertedPlan)
      val gpuByReuseKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
      val pipelinedKeys = mutable.HashSet.empty[Int]
      (resultPlan +: resultPlan.subqueriesAll).foreach { scope =>
        scope.foreach {
          case g: GpuShuffleExchangeExec =>
            gpuByReuseKey.put(g.pipelinedReuseKey, g)
            if (g.pipelined) pipelinedKeys += g.pipelinedReuseKey
          case _ =>
        }
      }
      if (gpuByReuseKey.isEmpty) {
        resultPlan
      } else {
        val rewired = resultPlan.transformUpWithSubqueries {
          case r @ ReusedExchangeExec(output, s: ShuffleExchangeExec)
              if gpuByReuseKey.contains(s.pipelinedReuseKey) =>
            val target = gpuByReuseKey(s.pipelinedReuseKey)
            val updated = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
            updated.copyTagsFrom(r)
            updated
        }
        val capped = if (pipelinedKeys.isEmpty) {
          rewired
        } else {
          capConnectedPipelinedGroups(rewired, pipelinedKeys.toSet)
        }
        val annotated = StreamingStageGroupPlanning.annotate(capped, allowDemote = false)
        originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
          annotated.setTagValue(gpuResultIdsTag, ids)
        }
        annotated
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
      // Local consumer tasks also occupy scheduler slots while waiting for their maps.
      // Leave room for producers even when the driver is the only executor.
      val checkSlots = !memoryOnly && clusterSlots > 0 &&
        !StreamingStageGroupPlanning.readerWaves(plan)
      clusterSlotAdmissionLock.synchronized {
        val isSubStage = plan.isInstanceOf[Exchange]
        val isPostStageCreation = isSubStage ||
          plan.exists(_.isInstanceOf[org.apache.spark.sql.execution.adaptive.QueryStageExec])
        val execution = Option(sc.getLocalProperty(SQLExecution.EXECUTION_ID_KEY))
        val inFlight = if (checkSlots && isPostStageCreation) {
          currentClusterInFlightConsumerTasks(keys, execution)
        } else 0
        val (singleStageCap, chainedGroupCap) = if (isSubStage || inFlight >= 32) {
          // Parallel AQE ShuffleQueryStage or concurrent ScalarSubquery waves (e.g. TPC-DS Q23b)
          // can pack tasks asymmetrically across executors; cap total concurrent wave consumer
          // tasks at <= 50% of cluster slots (128/256) and <= 64 per wave.
          val subWaveCap = math.max(1, clusterSlots / 2)
          val rem = math.max(0, subWaveCap - inFlight)
          (math.min(64, rem), math.min(64, rem))
        } else {
          val resultCap =
            math.max(1, math.min(clusterSlots - 1, math.floor(clusterSlots * 0.75).toInt))
          (resultCap, resultCap)
        }
        val multicastReuseEnabled =
          RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(plan.conf)
        val (_, sharedKeys, _) = collectSharedShuffleState(plan)
        val reusedKeys = mutable.HashSet.empty[Int] ++= sharedKeys
        (plan +: plan.subqueriesAll).foreach { scope =>
          scope.foreach {
            case g: GpuShuffleExchangeExec if g.pipelined && g.replayOwner.nonEmpty =>
              reusedKeys += g.pipelinedReuseKey
            case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
              reusedKeys += g.pipelinedReuseKey
            case _ =>
          }
        }
        val protectedKeys = if (multicastReuseEnabled) reusedKeys.toSet else Set.empty[Int]
        val initialDemoted = collectDemotedKeysInTree(
          plan, singleStageCap, chainedGroupCap, protectedKeys, execution, checkSlots) ++
          (if (!multicastReuseEnabled) reusedKeys else Set.empty[Int])
        // Never allow an unshared streaming split where one occurrence of a shared key stays
        // pipelined while another occurrence is regular or demoted.
        val splitDemoted = mutable.HashSet.empty[Int]
        if (reusedKeys.nonEmpty) {
          (plan +: plan.subqueriesAll).foreach { scope =>
            scope.foreach {
              case g: GpuShuffleExchangeExec
                  if reusedKeys.contains(g.pipelinedReuseKey) &&
                    (!g.pipelined || initialDemoted.contains(g.pipelinedReuseKey)) =>
                splitDemoted += g.pipelinedReuseKey
              case ReusedExchangeExec(_, g: GpuShuffleExchangeExec)
                  if !g.pipelined || initialDemoted.contains(g.pipelinedReuseKey) =>
                splitDemoted += g.pipelinedReuseKey
              case _ =>
            }
          }
        }
        val demotedKeys = initialDemoted ++ splitDemoted
        if (demotedKeys.isEmpty) {
          plan
        } else {
          val regularByKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
          val rewrittenDirect = plan.transformUpWithSubqueries {
            case g: GpuShuffleExchangeExec
                if g.pipelined && demotedKeys.contains(g.pipelinedReuseKey) =>
              regularByKey.getOrElseUpdate(g.pipelinedReuseKey, {
                val regular = g.copy(pipelined = false)(g.outputPartitioning)
                regular.copyTagsFrom(g)
                regular.copyPipelinedStateFrom(g)
                regular.streamingStageGroup = None
                regular
              })
            case g: GpuShuffleExchangeExec
                if !g.pipelined && demotedKeys.contains(g.pipelinedReuseKey) =>
              regularByKey.getOrElseUpdate(g.pipelinedReuseKey, g)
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
  private val MAX_JOIN_CONSUMER_STAGES_PER_GROUP: Int = 4
  private val MAX_PIPELINED_EXCHANGES_PER_SCOPE: Int = 8

  private[sql] def estimatedSubtreeBytes(node: SparkPlan): BigInt = estimatedPlanBytes(node)

  private def promoteDualSideJoinFrontiers(
      plan: SparkPlan,
      deferInAqePrep: Boolean = false): SparkPlan = {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Final}
    import org.apache.spark.sql.catalyst.plans.{ExistenceJoin, Inner, LeftAnti, LeftOuter, LeftSemi, RightOuter}
    import org.apache.spark.sql.catalyst.plans.physical.{RangePartitioning, SinglePartition}
    import org.apache.spark.sql.execution.aggregate.{BaseAggregateExec, ObjectHashAggregateExec}
    import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}

    val conf = plan.conf
    if (!StreamingStageGroupPlanning.readerWaves(plan) ||
        !isUcxPipelinedEligible(plan, conf) ||
        !RapidsConf.SQL_ENABLED.get(conf) ||
        !PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))) {
      return plan
    }
    def hasUnsupportedReader(p: SparkPlan): Boolean = p match {
      case n if !n.isInstanceOf[org.apache.spark.sql.execution.aggregate.SortAggregateExec] &&
          PipelinedShuffleEligibility.isUnsupportedConsumer(n, true) =>
        n.children.exists(_.exists(_.isInstanceOf[ShuffleExchangeExec]))
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec => false
      case other => other.children.exists(hasUnsupportedReader)
    }
    if (hasUnsupportedReader(plan)) {
      return plan
    }
    val replaceSmj = RapidsConf.ENABLE_REPLACE_SORTMERGEJOIN.get(conf)
    val bcastThreshold = conf.getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
      .getOrElse(conf.autoBroadcastJoinThreshold)
    val bcastCap: BigInt = if (bcastThreshold > 0) BigInt(bcastThreshold) * 2 else BigInt(0)

    val canonCounts = mutable.HashMap.empty[SparkPlan, Int].withDefaultValue(0)
    val reusedCanon = mutable.HashSet.empty[SparkPlan]
    val blockedKeys = mutable.HashSet.empty[Int]
    def scanExclusions(p: SparkPlan): Unit = p match {
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) =>
        reusedCanon += s.canonicalized
        blockedKeys += s.pipelinedReuseKey
      case s: ShuffleExchangeExec =>
        canonCounts(s.canonicalized) += 1
        if (s.outputPartitioning.isInstanceOf[RangePartitioning]) {
          blockedKeys += s.pipelinedReuseKey
          directCpuExchanges(s.child, allowLocalSort = true).foreach(c =>
            blockedKeys += c.pipelinedReuseKey)
        }
        val isMatRepartition =
          s.shuffleOrigin == org.apache.spark.sql.execution.exchange.REPARTITION_BY_NUM &&
            s.logicalLink.exists(
              _.getTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true))
        if (s.logicalLink.exists(_.getTagValue(
            EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true))) {
          if (s.outputPartitioning.isInstanceOf[RangePartitioning] ||
              s.outputPartitioning == SinglePartition ||
              isMatRepartition) {
            blockedKeys += s.pipelinedReuseKey
          } else {
            s.collect { case inner: ShuffleExchangeExec => blockedKeys += inner.pipelinedReuseKey }
          }
        }
        if (!isMatRepartition) {
          scanExclusions(s.child)
        }
      case o: ObjectHashAggregateExec =>
        directCpuExchanges(o.child, allowLocalSort = true).foreach(c =>
          blockedKeys += c.pipelinedReuseKey)
        scanExclusions(o.child)
      case u: UnionExec =>
        u.children.flatMap(directCpuExchanges(_, allowLocalSort = true)).foreach(c =>
          blockedKeys += c.pipelinedReuseKey)
        u.children.foreach(scanExclusions)
      case other =>
        other.children.foreach(scanExclusions)
    }
    def directCpuExchanges(node: SparkPlan, allowLocalSort: Boolean): Seq[ShuffleExchangeExec] =
      node match {
        case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
             _: BroadcastExchangeLike => Nil
        case s: ShuffleExchangeExec => Seq(s)
        case SortExec(_, false, child, _) if allowLocalSort =>
          directCpuExchanges(child, allowLocalSort)
        case _: SortExec | _: Exchange | _: ReusedExchangeExec => Nil
        case other => other.children.flatMap(directCpuExchanges(_, allowLocalSort))
      }
    (plan +: plan.subqueriesAll).foreach(scanExclusions)
    if (RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(conf)) {
      pureSinkOrImmediateSortExchanges(plan).foreach {
        case s: ShuffleExchangeExec => blockedKeys += s.pipelinedReuseKey
        case _ =>
      }
    }
    canonCounts.foreach { case (canon, cnt) =>
      if (cnt > 1) reusedCanon += canon
    }
    val inBroadcastOrSubquery =
      plan.isInstanceOf[BroadcastExchangeLike] ||
        Thread.currentThread().getName.startsWith("subquery")
    val shuffledJoinCount = plan.collect {
      case _: ShuffledHashJoinExec | _: SortMergeJoinExec => 1
    }.size
    val useDeferred = deferInAqePrep && !inBroadcastOrSubquery &&
      conf.adaptiveExecutionEnabled && conf.pipelinedShuffleFullPlanAQEEnabled &&
      StreamingStageGroup.enabled(conf) && shuffledJoinCount <= 1
    def eligibleExchange(
        s: ShuffleExchangeExec,
        allowSinglePartition: Boolean = false): Boolean = {
      val validPart = (s.outputPartitioning.isInstanceOf[HashPartitioning] &&
        s.outputPartitioning.numPartitions > 1) ||
        (allowSinglePartition && s.outputPartitioning == SinglePartition)
      (!s.pipelined || (useDeferred && s.outputPartitioning.isInstanceOf[HashPartitioning] &&
        s.outputPartitioning.numPartitions > 1)) &&
        s.shuffleOrigin == ENSURE_REQUIREMENTS &&
        validPart &&
        !blockedKeys.contains(s.pipelinedReuseKey) &&
        !reusedCanon.contains(s.canonicalized) &&
        !hasIndeterminateAncestor(s.child)
    }
    def canBroadcastSide(
        joinType: org.apache.spark.sql.catalyst.plans.JoinType,
        isRight: Boolean): Boolean = joinType match {
      case Inner => true
      case RightOuter => !isRight
      case LeftOuter | LeftSemi | LeftAnti | _: ExistenceJoin => isRight
      case _ => false
    }
    val toPromote = mutable.HashSet.empty[Int]
    val heldForBroadcastIds = mutable.HashSet.empty[Int]
    def collectPromotions(node: SparkPlan, atRootScope: Boolean): Unit = node match {
      case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
           _: BroadcastExchangeLike =>
      case j @ (_: ShuffledHashJoinExec | _: SortMergeJoinExec) =>
        val isSmj = j.isInstanceOf[SortMergeJoinExec]
        if (!isSmj || replaceSmj) {
          val Seq(left, right) = j.children
          val jType = j match {
            case shj: ShuffledHashJoinExec => shj.joinType
            case smj: SortMergeJoinExec => smj.joinType
          }
          val leftBound = conservativeLowerBoundBytes(left)
          val rightBound = conservativeLowerBoundBytes(right)
          val allowAqeDefer = !deferInAqePrep ||
            (useDeferred && jType == LeftOuter &&
              (estimatedPlanBytes(left) + estimatedPlanBytes(right)) <= BigInt(512L << 20))
          val maxHoldCap =
            if (bcastThreshold > 0) BigInt(math.min(bcastThreshold, 1600L << 20)) else BigInt(0)
          if (allowAqeDefer) {
            Seq((left, false, leftBound, rightBound),
                (right, true, rightBound, leftBound)).foreach {
              case (side, isRight, sideLowerBound, peerLowerBound) =>
                val peerCouldAlsoBc = canBroadcastSide(jType, !isRight) &&
                  !isMaterializedQueryStage(if (isRight) left else right)
                val canBc = maxHoldCap > 0 && canBroadcastSide(jType, isRight) &&
                  !isMaterializedQueryStage(side) && !joinedStages(side) &&
                  (!peerCouldAlsoBc || sideLowerBound <= peerLowerBound)
                directCpuExchanges(side, allowLocalSort = isSmj)
                  .filter(s => eligibleExchange(s))
                  .foreach { s =>
                    val holdEx = canBc &&
                      sideLowerBound <= maxHoldCap &&
                      conservativeLowerBoundBytes(s.child) <= bcastCap * 2
                    if (holdEx) {
                      heldForBroadcastIds += s.id
                    } else {
                      toPromote += s.id
                    }
                  }
            }
          }
        }
        j.children.foreach(collectPromotions(_, atRootScope = false))
      case agg: BaseAggregateExec
          if isGpuEligibleScalarOrHashAgg(agg) &&
             agg.aggregateExpressions.forall(ae => ae.mode == Final || ae.mode == Complete) =>
        collectPromotions(agg.child, atRootScope = false)
        val isLeafScalarSubquery = !plan.isInstanceOf[BroadcastExchangeLike] &&
          plan.subqueriesAll.isEmpty &&
          !agg.child.exists {
            case innerEx: ShuffleExchangeExec => innerEx.outputPartitioning != SinglePartition
            case _: DeferredHashExchange => true
            case _ => false
          }
        val allowSingle = atRootScope && (!inBroadcastOrSubquery || isLeafScalarSubquery) &&
          agg.groupingExpressions.isEmpty
        if (!deferInAqePrep || inBroadcastOrSubquery || toPromote.nonEmpty) {
          directCpuExchanges(agg.child, allowLocalSort = true)
            .filter(s => eligibleExchange(s, allowSinglePartition = allowSingle) &&
              !heldForBroadcastIds.contains(s.id))
            .foreach(s => toPromote += s.id)
        }
      case s: ShuffleExchangeExec =>
        collectPromotions(s.child, atRootScope = false)
      case other =>
        other.children.foreach(collectPromotions(_, atRootScope))
    }
    collectPromotions(plan, atRootScope = true)
    if (toPromote.isEmpty) {
      plan
    } else {
      plan.transformDown {
        case s: ShuffleExchangeExec if toPromote.contains(s.id) =>
          s.outputPartitioning match {
            case hp: HashPartitioning if useDeferred && hp.numPartitions > 1 =>
              val d = DeferredHashExchange(hp, s.child, s.shuffleOrigin, s.advisoryPartitionSize)
              d.copyTagsFrom(s)
              d
            case _ if !s.pipelined =>
              s.withPipelinedShuffle
            case _ =>
              s
          }
      }
    }
  }

  private def countSelectiveConjuncts(
      expr: org.apache.spark.sql.catalyst.expressions.Expression): Int = {
    import org.apache.spark.sql.catalyst.expressions._
    expr match {
      case And(l, r) =>
        countSelectiveConjuncts(l) + countSelectiveConjuncts(r)
      case org.apache.spark.sql.rapids.GpuAnd(l, r) =>
        countSelectiveConjuncts(l) + countSelectiveConjuncts(r)
      case _: com.nvidia.spark.rapids.GpuIsNotNull | _: IsNotNull => 0
      case Not(_: EqualTo | _: Like | _: Contains | _: StartsWith | _: EndsWith |
               _: In | _: InSet) => 0
      case e if e.getClass.getSimpleName == "GpuNot" => 0
      case _: com.nvidia.spark.rapids.GpuBloomFilterMightContain |
           _: BloomFilterMightContain |
           _: DynamicPruning => 1
      case StartsWith(_, Literal(s, StringType)) if s != null && s.toString.length >= 3 => 4
      case Contains(_, Literal(s, StringType)) if s != null && s.toString.length >= 4 => 4
      case EqualTo(_, Literal(s, StringType)) if s != null && s.toString.length >= 2 => 3
      case EqualTo(Literal(s, StringType), _) if s != null && s.toString.length >= 2 => 3
      case EqualTo(_, Literal(_: Number, _)) | EqualTo(Literal(_: Number, _), _) => 3
      case _: In | _: InSet | _: com.nvidia.spark.rapids.GpuInSet => 2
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
      } else {
        val raw = if (agg.groupingExpressions.length >= 3) {
          (estimatedPlanBytes(agg.child) * 60) / 100
        } else {
          (estimatedPlanBytes(agg.child) * 35) / 100
        }
        val logicalCap = agg.logicalLink.map(_.stats.sizeInBytes)
          .filter(b => b > 0 && b < MAX_REASONABLE_SCAN_BYTES)
          .map(_ * math.max(1, agg.child.outputPartitioning.numPartitions))
        logicalCap.map(_.min(raw)).getOrElse(raw)
      }
    case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
      if (agg.groupingExpressions.isEmpty) {
        BigInt(4096)
      } else {
        val raw = if (agg.groupingExpressions.length >= 3) {
          (estimatedPlanBytes(agg.child) * 60) / 100
        } else {
          (estimatedPlanBytes(agg.child) * 35) / 100
        }
        val logicalCap = agg.logicalLink.map(_.stats.sizeInBytes)
          .filter(b => b > 0 && b < MAX_REASONABLE_SCAN_BYTES)
          .map(_ * math.max(1, agg.child.outputPartitioning.numPartitions))
        logicalCap.map(_.min(raw)).getOrElse(raw)
      }
    case bhj: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase =>
      val (bSide, pSide) = if (bhj.buildSide == com.nvidia.spark.rapids.GpuBuildRight) {
        (bhj.right, bhj.left)
      } else {
        (bhj.left, bhj.right)
      }
      val isInnerOrSemi = bhj.joinType == org.apache.spark.sql.catalyst.plans.Inner ||
        bhj.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi
      val hasSelectiveBuild = isInnerOrSemi &&
        bSide.exists {
          case _: FilterExec | _: com.nvidia.spark.rapids.GpuFilterExec => true
          case sq: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
            sq.plan.exists {
              case _: FilterExec | _: com.nvidia.spark.rapids.GpuFilterExec => true
              case _ => false
            }
          case _ => false
        }
      val pEst = estimatedPlanBytes(pSide)
      if (bhj.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi &&
          isMaterializedQueryStage(bSide)) {
        val bEst = estimatedPlanBytes(bSide)
        if (bEst > 0 && bEst * 32 < pEst) (bEst * 32).min((pEst * 30) / 100)
        else (pEst * (if (hasSelectiveBuild) 30 else 75)) / 100
      } else {
        (pEst * (if (hasSelectiveBuild) 30 else 75)) / 100
      }
    case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec =>
      val (bSide, pSide) =
        if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildRight) {
          (bhj.right, bhj.left)
        } else {
          (bhj.left, bhj.right)
        }
      val isInnerOrSemi = bhj.joinType == org.apache.spark.sql.catalyst.plans.Inner ||
        bhj.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi
      val hasSelectiveBuild = isInnerOrSemi &&
        bSide.exists {
          case _: FilterExec | _: com.nvidia.spark.rapids.GpuFilterExec => true
          case sq: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
            sq.plan.exists {
              case _: FilterExec | _: com.nvidia.spark.rapids.GpuFilterExec => true
              case _ => false
            }
          case _ => false
        }
      val pEst = estimatedPlanBytes(pSide)
      if (bhj.joinType == org.apache.spark.sql.catalyst.plans.LeftSemi &&
          isMaterializedQueryStage(bSide)) {
        val bEst = estimatedPlanBytes(bSide)
        if (bEst > 0 && bEst * 32 < pEst) (bEst * 32).min((pEst * 30) / 100)
        else (pEst * (if (hasSelectiveBuild) 30 else 75)) / 100
      } else {
        (pEst * (if (hasSelectiveBuild) 30 else 75)) / 100
      }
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
      val linkSizeOpt = leaf.logicalLink
        .map(_.stats.sizeInBytes)
        .filter(b => b > 0 && b < MAX_REASONABLE_SCAN_BYTES)
      leaf match {
        case fss: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
          val base = linkSizeOpt.getOrElse(DEFAULT_LEAF_SCAN_BYTES)
          val dataCols = math.max(1, fss.relation.dataSchema.length)
          val reqCols = math.max(1, fss.requiredSchema.length)
          if (reqCols < dataCols) (base * reqCols) / dataCols else base
        case fss: FileSourceScanExec =>
          val base = linkSizeOpt.getOrElse(DEFAULT_LEAF_SCAN_BYTES)
          val dataCols = math.max(1, fss.relation.dataSchema.length)
          val reqCols = math.max(1, fss.requiredSchema.length)
          if (reqCols < dataCols) (base * reqCols) / dataCols else base
        case v2: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanExecBase =>
          linkSizeOpt
            .orElse {
              val v2Sz = v2ScanSizeInBytes(v2)
              if (v2Sz > 0L) Some(BigInt(v2Sz)) else None
            }
            .getOrElse(DEFAULT_LEAF_SCAN_BYTES)
        case _ =>
          linkSizeOpt.getOrElse(DEFAULT_LEAF_SCAN_BYTES)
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

  /**
   * Conservative Parquet-footer-backed lower bound on uncompressed subtree bytes so medium/large
   * build sides (> 2x broadcastThreshold) stream immediately without pausing for pointless AQE
   * broadcast-probe materialization.
   */
  private def conservativeLowerBoundBytes(node: SparkPlan): BigInt = node match {
    case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec =>
      val rt = sqs.getRuntimeStatistics.sizeInBytes
      if (rt >= 0 && rt < MAX_REASONABLE_SCAN_BYTES) rt
      else conservativeLowerBoundBytes(sqs.plan)
    case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec =>
      val rt = bqs.getRuntimeStatistics.sizeInBytes
      if (rt >= 0 && rt < MAX_REASONABLE_SCAN_BYTES) rt
      else conservativeLowerBoundBytes(bqs.plan)
    case ReusedExchangeExec(_, child) =>
      conservativeLowerBoundBytes(child)
    case g: GpuShuffleExchangeExec =>
      conservativeLowerBoundBytes(g.child)
    case s: ShuffleExchangeExec =>
      conservativeLowerBoundBytes(s.child)
    case b: BroadcastExchangeLike =>
      conservativeLowerBoundBytes(b.child)
    case f: com.nvidia.spark.rapids.GpuFilterExec =>
      val sel = countSelectiveConjuncts(f.condition)
      if (sel <= 0) (conservativeLowerBoundBytes(f.child) * 85) / 100
      else scaleBySelectivity(conservativeLowerBoundBytes(f.child), sel)
    case f: FilterExec =>
      val sel = countSelectiveConjuncts(f.condition)
      if (sel <= 0) (conservativeLowerBoundBytes(f.child) * 85) / 100
      else scaleBySelectivity(conservativeLowerBoundBytes(f.child), sel)
    case p: com.nvidia.spark.rapids.GpuProjectExec =>
      val base = conservativeLowerBoundBytes(p.child)
      val inCols = math.max(1, p.child.output.length)
      val outCols = math.max(1, p.output.length)
      if (outCols < inCols) (base * outCols) / inCols else base
    case p: ProjectExec =>
      val base = conservativeLowerBoundBytes(p.child)
      val inCols = math.max(1, p.child.output.length)
      val outCols = math.max(1, p.output.length)
      if (outCols < inCols) (base * outCols) / inCols else base
    case agg: com.nvidia.spark.rapids.GpuHashAggregateExec =>
      if (agg.groupingExpressions.isEmpty) BigInt(4096)
      else (conservativeLowerBoundBytes(agg.child) * 35) / 100
    case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
      if (agg.groupingExpressions.isEmpty) BigInt(4096)
      else (conservativeLowerBoundBytes(agg.child) * 35) / 100
    case bhj: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase =>
      val isRight = bhj.buildSide == com.nvidia.spark.rapids.GpuBuildRight
      val pSide = if (isRight) bhj.left else bhj.right
      val bSide = if (isRight) bhj.right else bhj.left
      def hasNonTrivialFilter(p: SparkPlan): Boolean = p.exists {
        case f: FilterExec => countSelectiveConjuncts(f.condition) > 0
        case f: com.nvidia.spark.rapids.GpuFilterExec => countSelectiveConjuncts(f.condition) > 0
        case sq: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          hasNonTrivialFilter(sq.plan)
        case _ => false
      }
      val hasSel = bhj.joinType == org.apache.spark.sql.catalyst.plans.Inner &&
        hasNonTrivialFilter(bSide)
      (conservativeLowerBoundBytes(pSide) * (if (hasSel) 25 else 85)) / 100
    case bhj: org.apache.spark.sql.execution.joins.BroadcastHashJoinExec =>
      val pSide =
        if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildRight) bhj.left
        else bhj.right
      val bSide =
        if (bhj.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildRight) bhj.right
        else bhj.left
      def hasNonTrivialFilter(p: SparkPlan): Boolean = p.exists {
        case f: FilterExec => countSelectiveConjuncts(f.condition) > 0
        case f: com.nvidia.spark.rapids.GpuFilterExec => countSelectiveConjuncts(f.condition) > 0
        case sq: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          hasNonTrivialFilter(sq.plan)
        case _ => false
      }
      val hasSel = bhj.joinType == org.apache.spark.sql.catalyst.plans.Inner &&
        hasNonTrivialFilter(bSide)
      (conservativeLowerBoundBytes(pSide) * (if (hasSel) 25 else 85)) / 100
    case shj: com.nvidia.spark.rapids.GpuShuffledHashJoinExec =>
      combineShuffledJoinLowerBound(
        shj.joinType, conservativeLowerBoundBytes(shj.left), conservativeLowerBoundBytes(shj.right))
    case sym: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_] =>
      combineShuffledJoinLowerBound(
        sym.joinType, conservativeLowerBoundBytes(sym.left), conservativeLowerBoundBytes(sym.right))
    case sj: org.apache.spark.sql.execution.joins.ShuffledJoin =>
      combineShuffledJoinLowerBound(
        sj.joinType, conservativeLowerBoundBytes(sj.left), conservativeLowerBoundBytes(sj.right))
    case fss: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
      val rowWidth = math.max(8, fss.requiredSchema.defaultSize)
      val footerRows = fss.logicalLink.flatMap(_.stats.rowCount).filter(_ > 0)
      footerRows.map(_ * rowWidth).getOrElse {
        val raw = BigInt(math.max(0L, fss.relation.location.sizeInBytes))
        val dataW = math.max(1, fss.relation.dataSchema.defaultSize)
        val reqW = math.max(1, fss.requiredSchema.defaultSize)
        val projCompressed = if (reqW < dataW) (raw * reqW) / dataW else raw
        projCompressed * 2
      }
    case fss: FileSourceScanExec =>
      val rowWidth = math.max(8, fss.requiredSchema.defaultSize)
      val footerRows = fss.logicalLink.flatMap(_.stats.rowCount).filter(_ > 0)
      footerRows.map(_ * rowWidth).getOrElse {
        val raw = BigInt(math.max(0L, fss.relation.location.sizeInBytes))
        val dataW = math.max(1, fss.relation.dataSchema.defaultSize)
        val reqW = math.max(1, fss.requiredSchema.defaultSize)
        val projCompressed = if (reqW < dataW) (raw * reqW) / dataW else raw
        projCompressed * 2
      }
    case leaf if leaf.children.isEmpty =>
      estimatedPlanBytes(leaf)
    case other =>
      other.children.map(conservativeLowerBoundBytes).sum
  }

  private def combineShuffledJoinLowerBound(
      joinType: org.apache.spark.sql.catalyst.plans.JoinType,
      leftBytes: BigInt,
      rightBytes: BigInt): BigInt = joinType match {
    case org.apache.spark.sql.catalyst.plans.FullOuter => leftBytes + rightBytes
    case org.apache.spark.sql.catalyst.plans.LeftOuter => leftBytes
    case org.apache.spark.sql.catalyst.plans.RightOuter => rightBytes
    case org.apache.spark.sql.catalyst.plans.LeftExistence(_) => (leftBytes * 45) / 100
    case _ => (leftBytes.max(rightBytes) * 65) / 100
  }

  private val MIN_WIDE_PIPELINED_EXCHANGE_BYTES: BigInt = BigInt(128L * 1024L * 1024L)
  private val MAX_LOCAL_READ_DEMOTE_BYTES: BigInt = BigInt(4L * 1024L * 1024L * 1024L)

  private def isMaterializedQueryStage(node: SparkPlan): Boolean = node match {
    case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec => sqs.isMaterialized
    case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec => bqs.isMaterialized
    case p: org.apache.spark.sql.execution.UnaryExecNode => isMaterializedQueryStage(p.child)
    case _ => false
  }

  // A join of completed stages has no pending build statistics for AQE.
  // Preserve a single streamed probe instead of waiting for a broadcast
  // conversion that cannot happen in this result stage.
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
    // The producer reads the completed broadcast value, not the RDD that
    // built it. Still follow every shuffle stage, even a materialized one.
    case b: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
        if b.isMaterialized => false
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

  private def hasLargeRawFactLeaf(node: SparkPlan): Boolean = node match {
    case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
         _: BroadcastExchangeLike => false
    case g: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
      g.relation.location.sizeInBytes >= LARGE_RAW_FACT_SCAN_MIN_BYTES
    case f: FileSourceScanExec =>
      f.relation.location.sizeInBytes >= LARGE_RAW_FACT_SCAN_MIN_BYTES
    case v2: org.apache.spark.sql.execution.datasources.v2.DataSourceV2ScanExecBase =>
      v2ScanSizeInBytes(v2) >= LARGE_RAW_FACT_SCAN_MIN_BYTES
    case other =>
      other.children.exists(hasLargeRawFactLeaf)
  }

  private def collectDemotedKeysInTree(
      plan: SparkPlan,
      singleStageCap: Int,
      chainedGroupCap: Int,
      protectedReuseKeys: Set[Int],
      execution: Option[String],
      checkSlots: Boolean): Set[Int] = {
    val demoted = mutable.HashSet.empty[Int]
    val waves = StreamingStageGroupPlanning.readerWaves(plan)
    val rapidsConf = new RapidsConf(plan.conf)
    if (RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.get(plan.conf)) {
      pureSinkOrImmediateSortExchanges(plan).foreach {
        case g: GpuShuffleExchangeExec => demoted += g.pipelinedReuseKey
        case _ =>
      }
    }
    val lowPermitSingle = StreamingStageGroupPlanning.isLowPermitSingleExecutor(plan, rapidsConf)
    val maxConsumerStagesPerGroup = if (lowPermitSingle) 1 else Int.MaxValue
    val maxExchangesPerGroup =
      if (lowPermitSingle && !waves) {
        1
      } else {
        MAX_PIPELINED_EXCHANGES_PER_SCOPE
      }
    val memory = Option.when(StreamingStageGroup.enabled(plan.conf)) {
      StreamingStageGroupPlanning.budget(plan)
    }
    val bcastThreshold = SQLConf.get
      .getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
      .getOrElse(SQLConf.get.autoBroadcastJoinThreshold)
    val aqeBcastCandidateCap: BigInt =
      if (bcastThreshold > 0) BigInt(bcastThreshold) * 2 else BigInt(0)

    def capScope(scopeRoot: SparkPlan): Unit = {
      def demoteJoinBuildFrontiers(node: SparkPlan): Unit = {
        node.subqueries.foreach(capScope)
        node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          case b: BroadcastExchangeLike =>
            demoteJoinBuildFrontiers(b.child)
          case g: GpuShuffleExchangeExec =>
            if (g.pipelined &&
                (g.gpuOutputPartitioning
                  .isInstanceOf[com.nvidia.spark.rapids.GpuRoundRobinPartitioning] ||
                  hasIndeterminateAncestor(g.child))) {
              demoted += g.pipelinedReuseKey
            } else if (g.pipelined &&
                g.outputPartitioning.numPartitions >= 16 &&
                !protectedReuseKeys.contains(g.pipelinedReuseKey)) {
              val isRange = g.gpuOutputPartitioning
                .isInstanceOf[com.nvidia.spark.rapids.shims.GpuRangePartitioning]
              val isLeafSegment = gpuPipelinedFrontier(g.child).isEmpty
              // Small wide exchanges pay network startup costs only across executors.
              // Local streams still have to fit the same memory and task-slot checks.
              if (isRange ||
                  (!scopeRoot.session.sparkContext.isLocal && isLeafSegment &&
                    !hasLargeRawFactLeaf(g.child) &&
                    estimatedPlanBytes(g.child) < MIN_WIDE_PIPELINED_EXCHANGE_BYTES)) {
                demoted += g.pipelinedReuseKey
              }
            }
            demoteJoinBuildFrontiers(g.child)
          case shj: com.nvidia.spark.rapids.GpuShuffledHashJoinExec =>
            val (bPlan, sPlan) =
              if (shj.buildSide == com.nvidia.spark.rapids.GpuBuildRight) {
                (shj.right, shj.left)
              } else {
                (shj.left, shj.right)
              }
            if (!waves) {
              gpuPipelinedFrontier(bPlan)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
            }
            if (!waves && aqeBcastCandidateCap > 0 &&
                !isMaterializedQueryStage(bPlan) &&
                estimatedPlanBytes(bPlan) <= aqeBcastCandidateCap &&
                estimatedPlanBytes(sPlan) <= MAX_LOCAL_READ_DEMOTE_BYTES) {
              directJoinExchangeKeys(sPlan)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
            }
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
            if (!waves && leftKeys.nonEmpty && rightKeys.nonEmpty) {
              smallKeys.foreach(demoted += _)
            }
            if (!waves && smallCanBc &&
                aqeBcastCandidateCap > 0 &&
                !isMaterializedQueryStage(smallPlan) &&
                !joinedStages(smallPlan) && !joinedStages(largePlan) &&
                smallBytes <= aqeBcastCandidateCap) {
              directJoinExchangeKeys(smallPlan)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
              if (!waves && largeBytes <= MAX_LOCAL_READ_DEMOTE_BYTES) {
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
      val stageBuilds = mutable.HashMap.empty[Int, Int].withDefaultValue(0)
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
            stageBuilds(currentStage) += 1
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
            stageBuilds.contains(e.consumerStage) &&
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
          val schedulable = mergedExchanges <= maxExchangesPerGroup &&
            prospectiveConsumers.size <= maxConsumerStagesPerGroup && (!checkSlots || (
            maxSingleStageWidth <= 64 &&
            totalConsumerTasks <= limit &&
            prospectiveConsumers.count(stageBuilds.contains) <=
              MAX_JOIN_CONSUMER_STAGES_PER_GROUP &&
            fitsSeriesParallelSchedule(k)))
          // Only attached readers own receive credits. Buffered partitions share
          // the per-exchange output queue, including its spill reservation.
          val readers = if (waves) {
            val sc = plan.session.sparkContext
            math.min(totalConsumerTasks,
              sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile))
          } else totalConsumerTasks
          if (schedulable && memory.forall(_.fits(mergedExchanges, readers,
              prospectiveConsumers.iterator.map(stageBuilds).toSeq, predictedBytes))) {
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

  // Run after transition insertion, including on late non-AQE candidates. A terminal
  // columnar-to-row conversion alone is normal, not a CPU island. Cut both the inputs
  // and the output of a heavy narrow stage, not every stream below a CPU ancestor.
  private[sql] def cutCpuIslands(plan: SparkPlan): SparkPlan = {
    if (!StreamingStageGroup.enabled(plan.conf) ||
        !SparkEnv.get.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]) {
      plan
    } else {
      val cuts = mutable.Set.empty[Int]
      def stage(root: SparkPlan, output: Option[Int]): Unit = {
        val inputs = mutable.Set.empty[Int]
        var heavy = false
        def visit(node: SparkPlan): Unit = node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
            inputs += g.pipelinedReuseKey
          case g: GpuShuffleExchangeExec if g.pipelined =>
            inputs += g.pipelinedReuseKey
            stage(g.child, Some(g.pipelinedReuseKey))
          case ReusedExchangeExec(_, s: ShuffleExchangeExec) if s.pipelined =>
            inputs += s.pipelinedReuseKey
          case s: ShuffleExchangeExec if s.pipelined =>
            inputs += s.pipelinedReuseKey
            stage(s.child, Some(s.pipelinedReuseKey))
          case e: Exchange => stage(e.child, None)
          case other =>
            heavy ||= (other match {
              case _: RowToColumnarTransition | _: com.nvidia.spark.rapids.GpuRowToColumnarExec |
                  _: SortExec => true
              case _ => other.expressions.exists(_.exists {
                case _: org.apache.spark.sql.catalyst.expressions.ScalaUDF |
                    _: org.apache.spark.sql.catalyst.expressions.PythonUDF |
                    _: com.nvidia.spark.rapids.GpuRowBasedUserDefinedFunction => true
                case _ => false
              })
            })
            other.children.foreach(visit)
        }
        visit(root)
        if (heavy) {
          cuts ++= inputs
          cuts ++= output
        }
      }
      stage(plan, None)
      StreamingStageGroupPlanning.demote(plan, cuts.toSet)
    }
  }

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
      tuneStreamingCoalesceTargets(syncMultiplicityAndReplay(cutCpuIslands(plan))))
    resultIdsOpt match {
      case Some(ids) if !synced.supportsColumnar &&
          !synced.isInstanceOf[GpuPipelinedShuffleResultExec] =>
        GpuPipelinedShuffleResultExec(synced, ids)
      case None if !synced.supportsColumnar && !synced.isInstanceOf[Exchange] &&
          !synced.isInstanceOf[GpuPipelinedShuffleResultExec] &&
          StreamingStageGroupRecovery.containsGroup(synced) =>
        StreamingStageGroupPlanning.resultPlan(synced)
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
    val allDirectExchanges = scopes.flatMap(_.collect {
      case g: GpuShuffleExchangeExec => g
    })
    if (allDirectExchanges.isEmpty) {
      plan
    } else {
      val allDirectByKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
      allDirectExchanges.foreach { g =>
        allDirectByKey.getOrElseUpdate(g.pipelinedReuseKey, g)
      }
      val directExchanges = allDirectExchanges.filter(_.pipelined)
      val canonicalDirectByKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
      directExchanges.foreach { g =>
        canonicalDirectByKey.getOrElseUpdate(g.pipelinedReuseKey, g)
      }
      val sameScopeReuseCount = mutable.HashMap.empty[Int, Int]
      val crossScopeReplayCount = mutable.HashMap.empty[Int, Int]
      val targetByReuseKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]

      scopes.foreach { scope =>
        val scopeAllDirect = scope.collect {
          case g: GpuShuffleExchangeExec => g
        }
        val scopeDirect = scopeAllDirect.filter(_.pipelined)
        val reusedAll = scope.collect {
          case r @ ReusedExchangeExec(_, _: GpuShuffleExchangeExec) => r
        }
        reusedAll.foreach { r =>
          val reusedChild = r.child.asInstanceOf[GpuShuffleExchangeExec]
          if (reusedChild.pipelined) {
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
          } else {
            scopeAllDirect.find(g => !g.pipelined &&
                g.pipelinedReuseKey == reusedChild.pipelinedReuseKey)
              .orElse(allDirectByKey.get(reusedChild.pipelinedReuseKey).filter(!_.pipelined))
              .foreach(target => targetByReuseKey.put(reusedChild.pipelinedReuseKey, target))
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
          case r @ ReusedExchangeExec(output, g: GpuShuffleExchangeExec)
              if targetByReuseKey.contains(g.pipelinedReuseKey) =>
            val target = targetByReuseKey(g.pipelinedReuseKey)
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
}
