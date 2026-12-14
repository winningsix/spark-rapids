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

import org.apache.spark.SparkEnv
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, Partitioning}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution._
import org.apache.spark.sql.execution.reuse.ReuseExchangeAndSubquery
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike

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
    if (id == null) {
      child
    } else {
      val qe = SQLExecution.getQueryExecution(id.toLong)
      if (qe == null || !(qe.executedPlan eq this)) {
        child
      } else {
        val selected = fullInput.clone()
        selected.setTagValue(DistributedPipelinedShuffle.ownsShuffles, ())
        SQLExecution.updatePhysicalPlan(id.toLong, qe.withExecutedPlan(selected))
        selected
      }
    }
  }

  override def executeCollect(): Array[InternalRow] = collectPlan().executeCollect()

  override private[spark] def executeCollectIterator(): (Long, Iterator[InternalRow]) = {
    val plan = if (child.isInstanceOf[TakeOrderedAndProjectExec]) child else collectPlan()
    plan.executeCollectIterator()
  }

  override protected def doExecute(): RDD[InternalRow] = child.execute()

  override protected def withNewChildInternal(newChild: SparkPlan): SparkPlan =
    copy(child = newChild)
}

object RapidsPipelinedExchangeUtils {
  private val gpuCandidateIdTag = TreeNodeTag[Int]("rapids.gpu.batchPipelinedCandidateId")
  private val gpuResultIdsTag = TreeNodeTag[Set[Int]]("rapids.gpu.batchPipelinedResultIds")
  private val pendingBudgetLock = new Object()
  private val pendingReservations = new java.util.ArrayDeque[(Long, Int)]()
  private val PENDING_RESERVATION_TTL_MS: Long = 300L

  private def pruneExpiredReservationsLocked(nowMs: Long): Unit = {
    while (!pendingReservations.isEmpty &&
        (nowMs - pendingReservations.peekFirst()._1) > PENDING_RESERVATION_TTL_MS) {
      pendingReservations.removeFirst()
    }
  }

  def onDriverPipelinedShuffleRegistered(tasks: Int): Unit = pendingBudgetLock.synchronized {
    val nowMs = System.currentTimeMillis()
    pruneExpiredReservationsLocked(nowMs)
    var rem = math.max(0, tasks)
    while (rem > 0 && !pendingReservations.isEmpty) {
      val (ts, cur) = pendingReservations.removeFirst()
      if (cur > rem) {
        pendingReservations.addFirst((ts, cur - rem))
        rem = 0
      } else {
        rem -= cur
      }
    }
  }

  private def currentClusterInFlightConsumerTasks(): Int = pendingBudgetLock.synchronized {
    val nowMs = System.currentTimeMillis()
    pruneExpiredReservationsLocked(nowMs)
    var pending = 0
    val it = pendingReservations.iterator()
    while (it.hasNext) {
      pending += it.next()._2
    }
    val live = org.apache.spark.sql.rapids.shims.RapidsPipelinedShuffleInternalManager
      .currentActiveConsumerTaskDemand
    live + pending
  }

  private def reservePendingConsumerTasks(tasks: Int): Unit = {
    if (tasks > 0) {
      pendingBudgetLock.synchronized {
        val nowMs = System.currentTimeMillis()
        pruneExpiredReservationsLocked(nowMs)
        pendingReservations.addLast((nowMs, tasks))
      }
    }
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
    syncMultiplicityAndReplay(marked)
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

  def applyPreOverridePlanRules(plan: SparkPlan): SparkPlan = {
    val conf = plan.conf
    if (conf.adaptiveExecutionEnabled) {
      sanitizeAqePreOverridePlan(plan, conf)
    } else if (PipelinedShuffleEligibility.enabled(plan, conf) ||
        isUcxPipelinedEligible(plan, conf)) {
      val withReuse = if (conf.exchangeReuseEnabled) {
        ReuseExchangeAndSubquery.reuseShufflesAndSubqueries(plan)
      } else {
        plan
      }
      val rewritten = EnablePipelinedShuffle.apply(withReuse)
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
      if (isSubStage || !localPipeKeys.contains(k) || cnt >= 2) {
        demoteKeys += k
      }
    }

    def unwrapReusedSubquery(sub: BaseSubqueryExec): BaseSubqueryExec = sub match {
      case ReusedSubqueryExec(inner) => unwrapReusedSubquery(inner)
      case other => other
    }
    def sanitizeSubquery(sub: BaseSubqueryExec): BaseSubqueryExec = sub match {
      case _: ReusedSubqueryExec =>
        unwrapReusedSubquery(sub) match {
          case s: SubqueryExec =>
            s.child match {
              case a: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec =>
                val clonedAqe = a.copy()
                clonedAqe.copyTagsFrom(a)
                val clonedSub = s.copy(child = clonedAqe)
                clonedSub.copyTagsFrom(s)
                sanitizeTree(clonedSub).asInstanceOf[BaseSubqueryExec]
              case _ =>
                sanitizeTree(s).asInstanceOf[BaseSubqueryExec]
            }
          case other =>
            sanitizeTree(other).asInstanceOf[BaseSubqueryExec]
        }
      case other =>
        sanitizeTree(other).asInstanceOf[BaseSubqueryExec]
    }

    def sanitizeTree(p: SparkPlan): SparkPlan = p.transformUp {
      case s: ShuffleExchangeExec
          if s.pipelined && (isSubStage && reuseCountByKey.contains(s.pipelinedReuseKey) ||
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
  def rewirePipelinedReusedExchanges(
      originalPlan: SparkPlan,
      convertedPlan: SparkPlan): SparkPlan = {
    originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
      convertedPlan.setTagValue(gpuResultIdsTag, ids)
    }
    val gpuByReuseKey = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
    (convertedPlan +: convertedPlan.subqueriesAll).foreach { scope =>
      scope.foreach {
        case g: GpuShuffleExchangeExec if g.pipelined =>
          gpuByReuseKey.put(g.pipelinedReuseKey, g)
        case _ =>
      }
    }
    if (gpuByReuseKey.isEmpty) {
      convertedPlan
    } else {
      val rewired = convertedPlan.transformUpWithSubqueries {
        case r @ ReusedExchangeExec(output, s: ShuffleExchangeExec)
            if s.pipelined && gpuByReuseKey.contains(s.pipelinedReuseKey) =>
          val target = gpuByReuseKey(s.pipelinedReuseKey)
          val updated = ReusedExchangeExec(alignOutputTypes(output, target.output), target)
          updated.copyTagsFrom(r)
          updated
      }
      val capped = capConnectedPipelinedGroups(rewired)
      originalPlan.getTagValue(gpuResultIdsTag).foreach { ids =>
        capped.setTagValue(gpuResultIdsTag, ids)
      }
      capped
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
  private def capConnectedPipelinedGroups(plan: SparkPlan): SparkPlan = {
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
      if (clusterSlots <= 0) {
        plan
      } else {
        val maxClusterConsumerBudget =
          math.max(1, math.min(clusterSlots - 1, math.floor(clusterSlots * 0.75).toInt))
        val isSubStage = plan.isInstanceOf[Exchange]
        val remainingClusterBudget = if (isSubStage) {
          math.max(0, maxClusterConsumerBudget - currentClusterInFlightConsumerTasks())
        } else {
          maxClusterConsumerBudget
        }
        val singleStageCap = remainingClusterBudget
        val chainedGroupCap = remainingClusterBudget
        val reusedKeys = mutable.HashSet.empty[Int]
        (plan +: plan.subqueriesAll).foreach { scope =>
          scope.foreach {
            case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
              reusedKeys += g.pipelinedReuseKey
            case _ =>
          }
        }
        val demotedKeys = collectDemotedKeysInTree(
          plan, singleStageCap, chainedGroupCap, reusedKeys.toSet)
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
      } else {
        (estimatedPlanBytes(agg.child) * 20) / 100
      }
    case agg: org.apache.spark.sql.execution.aggregate.BaseAggregateExec =>
      if (agg.groupingExpressions.isEmpty) {
        BigInt(4096)
      } else {
        (estimatedPlanBytes(agg.child) * 20) / 100
      }
    case bhj: org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase =>
      val probe = if (bhj.buildSide == com.nvidia.spark.rapids.GpuBuildRight) {
        estimatedPlanBytes(bhj.left)
      } else {
        estimatedPlanBytes(bhj.right)
      }
      (probe * 75) / 100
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

  private val MIN_WIDE_PIPELINED_EXCHANGE_BYTES: BigInt = BigInt(8L * 1024L * 1024L)
  private val MAX_LOCAL_READ_DEMOTE_BYTES: BigInt = BigInt(4L * 1024L * 1024L * 1024L)

  private def isMaterializedQueryStage(node: SparkPlan): Boolean = node match {
    case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec => sqs.isMaterialized
    case bqs: org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec => bqs.isMaterialized
    case p: org.apache.spark.sql.execution.UnaryExecNode => isMaterializedQueryStage(p.child)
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

  private def collectDemotedKeysInTree(
      plan: SparkPlan,
      singleStageCap: Int,
      chainedGroupCap: Int,
      protectedReuseKeys: Set[Int]): Set[Int] = {
    val demoted = mutable.HashSet.empty[Int]
    val bcastThreshold = SQLConf.get.autoBroadcastJoinThreshold
    val aqeBcastCandidateCap: BigInt =
      if (bcastThreshold > 0) BigInt(bcastThreshold) * 3 else BigInt(0)

    def capScope(scopeRoot: SparkPlan): Unit = {
      def demoteJoinBuildFrontiers(node: SparkPlan): Unit = {
        node.subqueries.foreach(capScope)
        node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
          case b: BroadcastExchangeLike =>
            demoteJoinBuildFrontiers(b.child)
          case g: GpuShuffleExchangeExec =>
            if (g.pipelined &&
                g.outputPartitioning.numPartitions >= 16 &&
                !protectedReuseKeys.contains(g.pipelinedReuseKey)) {
              val isRange = g.gpuOutputPartitioning
                .isInstanceOf[com.nvidia.spark.rapids.shims.GpuRangePartitioning]
              if (isRange || estimatedPlanBytes(g.child) < MIN_WIDE_PIPELINED_EXCHANGE_BYTES) {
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
            gpuPipelinedFrontier(bPlan)
              .filterNot(protectedReuseKeys.contains)
              .foreach(demoted += _)
            if (aqeBcastCandidateCap > 0 &&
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
              case org.apache.spark.sql.catalyst.plans.LeftExistence(_) => true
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
                aqeBcastCandidateCap > 0 &&
                !isMaterializedQueryStage(smallPlan) &&
                smallBytes <= aqeBcastCandidateCap) {
              directJoinExchangeKeys(smallPlan)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
              if (largeBytes <= MAX_LOCAL_READ_DEMOTE_BYTES) {
                directJoinExchangeKeys(largePlan)
                  .filterNot(protectedReuseKeys.contains)
                  .foreach(demoted += _)
              }
            }
            demoteJoinBuildFrontiers(sym.left)
            demoteJoinBuildFrontiers(sym.right)
          case s: com.nvidia.spark.rapids.GpuSortExec if !s.global =>
            if (estimatedPlanBytes(s.child) >= BigInt(2L * 1024L * 1024L * 1024L)) {
              gpuPipelinedFrontier(s.child)
                .filterNot(protectedReuseKeys.contains)
                .foreach(demoted += _)
            }
            demoteJoinBuildFrontiers(s.child)
          case other =>
            other.children.foreach(demoteJoinBuildFrontiers)
        }
      }

      demoteJoinBuildFrontiers(scopeRoot)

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
            if (g.pipelined && (insideFrozen || !demoted.contains(g.pipelinedReuseKey))) {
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
          }
          compConsumers(rv) += e.consumerStage
        }

        val byKey = edges.groupBy(_.key)
        // Always accept already-frozen AQE keys first; reused keys still check slot capacity!
        byKey.keysIterator.filter(frozenStageKeys.contains).foreach { k =>
          byKey(k).foreach(acceptEdge)
        }
        val candidates = byKey.keysIterator
          .filterNot(frozenStageKeys.contains)
          .toSeq
          .sortBy { k =>
            val g = byKey(k)
            val reusePri = if (protectedReuseKeys.contains(k)) 0 else 1
            (reusePri, -g.map(_.estBytes).max, -g.map(_.depth).max, k)
          }

        val acceptedStages = mutable.HashSet.empty[Int]
        candidates.foreach { k =>
          val groupEdges = byKey(k)
          val mergedRoots = mutable.HashSet.empty[Int]
          val prospectiveConsumers = mutable.HashSet.empty[Int]
          groupEdges.foreach { e =>
            mergedRoots += find(e.producerStage)
            mergedRoots += find(e.consumerStage)
            prospectiveConsumers += e.consumerStage
          }
          mergedRoots.foreach { r =>
            prospectiveConsumers ++= compConsumers(r)
          }
          // Sum consumer tasks across BOTH this component AND any disconnected pipelined
          // components already accepted in this same plan/wave so total concurrent consumer
          // tasks across the entire cluster never exceed `remainingClusterBudget`.
          val allActiveStages = acceptedStages.union(prospectiveConsumers)
          val totalConsumerTasks = allActiveStages.iterator
            .map(s => stageWidth.getOrElse(s, 1))
            .sum
          val joinConsumerStages = prospectiveConsumers.count(stageHasShuffledJoin.contains)
          val limit =
            if (allActiveStages.size <= 1) singleStageCap else chainedGroupCap
          if (totalConsumerTasks <= limit &&
              joinConsumerStages <= MAX_JOIN_CONSUMER_STAGES_PER_GROUP) {
            groupEdges.foreach(acceptEdge)
            acceptedStages ++= prospectiveConsumers
          } else {
            demoted += k
          }
        }
        if (plan.isInstanceOf[Exchange]) {
          val newlyReservedTasks = acceptedStages.iterator
            .map(s => stageWidth.getOrElse(s, 1))
            .sum
          reservePendingConsumerTasks(newlyReservedTasks)
        }
      }
    }

    capScope(plan)
    demoted.toSet
  }

  private val PIPELINED_STREAMING_COALESCE_BYTES: Long = 256L * 1024L * 1024L

  /**
   * Reconnect any `ReusedExchangeExec` whose target `GpuShuffleExchangeExec` was rebuilt during
   * transition insertion, compute exact same-scope route multiplicity and cross-scope replay
   * counts, bound post-shuffle `GpuCoalesceBatches` target size (`32 MiB`) so pre-coalesced
   * `32–64 MiB` reader batches pass through with `length == 1` (zero duplicate GPU concat!),
   * and attach `GpuPipelinedShuffleResultExec` if tagged by `DistributedPipelinedShuffle`.
   */
  def finalizePipelinedPlan(plan: SparkPlan): SparkPlan = {
    val resultIdsOpt = plan.getTagValue(gpuResultIdsTag).orElse {
      plan.children.headOption.flatMap(_.getTagValue(gpuResultIdsTag))
    }
    val synced = tuneStreamingCoalesceTargets(syncMultiplicityAndReplay(plan))
    resultIdsOpt match {
      case Some(ids) if !synced.supportsColumnar &&
          !synced.isInstanceOf[GpuPipelinedShuffleResultExec] =>
        GpuPipelinedShuffleResultExec(synced, ids)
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
}
