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
import scala.concurrent.{ExecutionContext, Future}
import scala.jdk.CollectionConverters._
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.{GpuBuildLeft, GpuBuildRight, GpuCoalesceBatches,
  GpuDeviceManager, GpuShuffleCoalesceExec, GpuShuffledHashJoinExec,
  GpuShuffledSizedHashJoinExec, RapidsConf, TargetSize}
import com.nvidia.spark.rapids.shims.GpuRangePartitioning
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsUcxExchangeQueue,
  RapidsUcxOutputQueueManager}

import org.apache.spark.{MapOutputStatistics, SparkEnv}
import org.apache.spark.internal.Logging
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.scheduler.{Pool, TaskSetManager}
import org.apache.spark.sql.execution.{SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, QueryStageExec,
  ResultQueryStageExec}
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPipelinedShuffleManagerLike}
import org.apache.spark.sql.rapids.execution.GpuDriverlessBroadcastHashJoinExec
import org.apache.spark.sql.rapids.shims.{RapidsPipelinedShuffleInternalManager, StreamingStageGroup}
import org.apache.spark.util.Utils

private[sql] case class StreamingStageGroupBudget(
    device: Long, host: Long, batch: Long, executors: Int,
    maxConsumerStages: Int = Int.MaxValue,
    maxExchanges: Int = Int.MaxValue) {
  private val MaxChainedBuilds = if (device >= (16L << 30)) 4 else 2

  // One input and one output per active stage, a build batch per join, plus channel
  // residency. Bound the prediction by the data available, not total scan volume.
  def fits(exchanges: Int, consumers: Int, buildsPerStage: Seq[Int], bytes: BigInt,
      observedDevice: Long = 0L, observedHost: Long = 0L): Boolean = {
    // A narrow join chain can hold several hash tables. Avoid overlapping a third
    // build across stages, but don't cut a stream for joins in just one stage.
    val builds = buildsPerStage.sum
    val overlapping = builds > MaxChainedBuilds && buildsPerStage.count(_ > 0) > 1
    val readers = (consumers.toLong + executors - 1) / executors
    val channels = BigInt(RapidsUcxOutputQueueManager.DEFAULT_MAX_OUTPUT_BUFFER_BYTES) *
      exchanges + BigInt(RapidsUcxExchangeQueue.DefaultCreditBytes) * readers
    val scratch = (BigInt(batch) * 2).max(observedDevice) * (exchanges + 1)
    val staging = BigInt(batch).max(observedHost) * exchanges
    exchanges <= maxExchanges && buildsPerStage.size <= maxConsumerStages && !overlapping &&
      scratch + BigInt(batch) * builds + channels.min(bytes) <= device &&
      staging + staging.min(bytes) <= host
  }
}

// Owned by the driver manager, not a session, thread, scheduler pool or SQL execution.
private[spark] final class StreamingGroupCapacity(val limit: Int) {
  private var active = 0
  private var reserved = 0L
  private val leases = mutable.Map.empty[String, Int]

  def acquire(groups: Int, slots: Long, available: Long,
      execution: Option[String] = None): Option[() => Unit] = synchronized {
    // Sibling AQE jobs share a tenant, but their concurrent readers still need
    // distinct slots. Without SQL ownership retain the per-group watermark.
    val charge = execution.fold(groups)(id => if (leases.contains(id)) 0 else 1)
    if (charge > limit - active || slots > available - reserved) {
      None
    } else {
      active += charge
      execution.foreach(id => leases(id) = leases.getOrElse(id, 0) + 1)
      reserved += slots
      Some(() => synchronized {
        execution match {
          case Some(id) if leases(id) > 1 => leases(id) -= 1
          case Some(id) =>
            leases.remove(id)
            active -= 1
          case None => active -= groups
        }
        reserved -= slots
      })
    }
  }
}

private[sql] object StreamingStageGroupPlanning extends Logging {
  private[sql] def executionId(property: String => String): Option[String] =
    Option(property(SQLExecution.EXECUTION_ROOT_ID_KEY))
      .orElse(Option(property(SQLExecution.EXECUTION_ID_KEY)))

  def readerWaves(plan: SparkPlan): Boolean = {
    val conf = plan.conf
    StreamingStageGroup.enabled(conf) && conf.adaptiveExecutionEnabled &&
      conf.pipelinedShuffleFullPlanAQEEnabled &&
      conf.getConfString("spark.sql.shuffle.pipelined.nestedProbe.enabled", "false").toBoolean &&
      SparkEnv.get.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike] &&
      !SparkEnv.get.conf.getBoolean("spark.shuffle.streaming.groupAdmission.enabled", false) &&
      RapidsPipelinedShuffleInternalManager.readerWaves
  }

  private[sql] def hasZeroD2hLivePolicy(conf: org.apache.spark.sql.internal.SQLConf): Boolean = {
    val ext = conf.getConfString("spark.sql.extensions", "")
    val defaultEnabled =
      ext.contains("RapidsSparkSqlExtensionPolicies") || ext.contains("SelfWitnessDomain")
    conf.getConfString(
      "spark.cudf.sql.pipelinedShuffle.zeroD2hLiveMode.enabled",
      defaultEnabled.toString).toBoolean
  }

  private def findMuxWriteExec(node: SparkPlan): Option[SparkPlan] = node match {
    case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec => Some(w)
    case rqs: ResultQueryStageExec => findMuxWriteExec(rqs.plan)
    case aqe: AdaptiveSparkPlanExec if aqe.isFinalPlan => findMuxWriteExec(aqe.executedPlan)
    case d: com.nvidia.spark.rapids.GpuDataWritingCommandExec => findMuxWriteExec(d.child)
    case c2r @ (_: com.nvidia.spark.rapids.GpuColumnarToRowExec |
                _: org.apache.spark.sql.execution.ColumnarToRowExec |
                _: GpuPipelinedShuffleResultExec) =>
      c2r.children.headOption.flatMap(findMuxWriteExec)
    case _ => None
  }

  private def immediateStagePipelinedExchanges(node: SparkPlan): Seq[GpuShuffleExchangeExec] =
    node match {
      case _: QueryStageExec | _: BroadcastExchangeLike => Nil
      case g: GpuShuffleExchangeExec => if (g.pipelined) Seq(g) else Nil
      case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
        if (g.pipelined) Seq(g) else Nil
      case _: Exchange => Nil
      case other => other.children.flatMap(immediateStagePipelinedExchanges)
    }

  private def multiplexedExchangeTaskCounts(plan: SparkPlan): Map[Int, Int] = {
    val out = mutable.HashMap.empty[Int, Int]
    def scanPlan(p: SparkPlan): Unit = {
      p match {
        case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec =>
          org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
            .multiplexedWriteTaskCount(w)
            .foreach { k =>
              immediateStagePipelinedExchanges(w.child).foreach { ex =>
                out.put(ex.pipelinedReuseKey, k)
              }
            }
          w.children.foreach(scanPlan)
        case aqe: AdaptiveSparkPlanExec if aqe.isFinalPlan =>
          scanPlan(aqe.executedPlan)
        case rqs: ResultQueryStageExec =>
          scanPlan(rqs.plan)
        case other =>
          other.children.foreach(scanPlan)
      }
      p.subqueries.foreach(scanPlan)
    }
    scanPlan(plan)
    out.toMap
  }

  private[sql] def effectiveConcurrentGpuTasks(conf: RapidsConf): Int = {
    val base = conf.concurrentGpuTasks.map(_.intValue()).getOrElse {
      val totalMemory = GpuDeviceManager.getMemorySize
      if (totalMemory > 0) {
        math.max(1, math.min(4, (totalMemory / (4L * conf.gpuTargetBatchSizeBytes)).toInt))
      } else {
        2
      }
    }
    val maxCap = conf.maxConcurrentGpuTasks.intValue()
    if (maxCap > 0) math.min(base, maxCap) else base
  }

  private[sql] def isLowPermitSingleExecutor(plan: SparkPlan, conf: RapidsConf): Boolean = {
    val nestedWaves =
      plan.conf.getConfString("spark.sql.shuffle.pipelined.nestedProbe.enabled", "false")
        .toBoolean && readerWaves(plan)
    !nestedWaves &&
      RapidsConf.PIPELINED_SHUFFLE_LOW_PERMIT_SINGLE_GPU_GUARD_ENABLED.get(plan.conf) && {
        val executors = Option(SparkEnv.get).map { env =>
          if (plan.session != null && plan.session.sparkContext.isLocal) {
            1
          } else {
            math.max(1, env.conf.getInt("spark.executor.instances", 1))
          }
        }.getOrElse(1)
        executors <= 1 && effectiveConcurrentGpuTasks(conf) <= 2
      }
  }

  def budget(plan: SparkPlan): StreamingStageGroupBudget = {
    val conf = new RapidsConf(plan.conf)
    val batch = conf.gpuTargetBatchSizeBytes
    val capacity = RapidsPipelinedShuffleInternalManager.streamingStageGroupCapacity
    // Before registration use explicit limits, or the same four-batch working set
    // per concurrent task used to size cold GPU admission.
    val device = conf.rmmExactAlloc.orElse(capacity.map(_._1))
      .orElse(Option(GpuDeviceManager.getMemorySize).filter(_ > 0))
      .getOrElse(batch * 4 * conf.concurrentGpuTasks.fold(2)(_.intValue()))
    val configured = RapidsPipelinedShuffleInternalManager.shuffleHostBytes(conf, device)
    val asyncKey = RapidsConf.ASYNC_READ_MAX_IN_FLIGHT_HOST_MEMORY_BYTES.key
    val withAsyncCap =
      if (plan.conf.getConfString(asyncKey, null) != null ||
          plan.conf.getConfString(asyncKey.replace("cudf", "rapids"), null) != null) {
        math.min(configured, conf.asyncReadMaxInFlightHostMemoryBytes)
      } else {
        configured
      }
    val host = capacity.map(_._2).filter(_ > 0).fold(withAsyncCap)(math.min(_, withAsyncCap))
    // The placement SPI also runs with Spark's native manager, which has no UCX tenants.
    val groups = SparkEnv.get.pipelinedShuffleManager match {
      case _: RapidsPipelinedShuffleManagerLike =>
        RapidsPipelinedShuffleInternalManager.groupCapacity.limit
      case _ => 1
    }
    val executors = Option(SparkEnv.get).map { env =>
      if (plan.session != null && plan.session.sparkContext.isLocal) {
        1
      } else {
        math.max(1, env.conf.getInt("spark.executor.instances", 1))
      }
    }.getOrElse(1)
    val lowPermit = isLowPermitSingleExecutor(plan, conf)
    val singleGpuWaves =
      executors <= 1 && effectiveConcurrentGpuTasks(conf) <= 2 && readerWaves(plan)
    val isWriteQuery = RapidsPipelinedExchangeUtils.isWriteSinkSubtree(plan)
    val maxConsumerStages = if (lowPermit) 1 else if (isWriteQuery) 3 else 6
    val maxExchanges = if (lowPermit && !readerWaves(plan)) {
      1
    } else if (isWriteQuery) {
      if (singleGpuWaves) 3 else 4
    } else {
      8
    }
    StreamingStageGroupBudget(
      device / groups, host / groups, batch, executors, maxConsumerStages, maxExchanges)
  }

  def demote(plan: SparkPlan, keys: Set[Int]): SparkPlan = {
    if (keys.isEmpty) {
      plan
    } else {
      plan match {
        case aqe: AdaptiveSparkPlanExec if aqe.isFinalPlan =>
          return demote(aqe.executedPlan, keys)
        case rqs: ResultQueryStageExec =>
          val inner = demote(rqs.plan, keys)
          return if (inner eq rqs.plan) rqs else rqs.copy(plan = inner)
        case _ =>
      }
      val rapidsConf = new RapidsConf(plan.conf)
      val needHostCoalesce =
        !rapidsConf.isUCXShuffleManagerMode || !GpuShuffleEnv.useGPUShuffle(rapidsConf)
      val targetBytes = rapidsConf.gpuTargetBatchSizeBytes
      val regular = mutable.HashMap.empty[Int, Exchange]
      def isDemotedChild(node: SparkPlan): Boolean = node match {
        case g: GpuShuffleExchangeExec => regular.contains(g.pipelinedReuseKey)
        case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
          regular.contains(g.pipelinedReuseKey)
        case _ => false
      }
      val direct = plan.transformUpWithSubqueries {
        case g: GpuShuffleExchangeExec if g.pipelined && keys(g.pipelinedReuseKey) =>
          val ex = regular.getOrElseUpdate(g.pipelinedReuseKey, {
            val fresh = g.copy(pipelined = false)(g.outputPartitioning)
            fresh.copyTagsFrom(g)
            fresh.setPipelinedReuseKey(g.pipelinedReuseKey)
            fresh
          })
          if (needHostCoalesce && !(g eq plan)) {
            val sc = GpuShuffleCoalesceExec(ex, targetBytes)
            sc.copyTagsFrom(g)
            sc
          } else {
            ex
          }
        case s: ShuffleExchangeExec if s.pipelined && keys(s.pipelinedReuseKey) =>
          regular.getOrElseUpdate(s.pipelinedReuseKey, {
            val fresh = s.copy(pipelined = false)
            fresh.copyTagsFrom(s)
            fresh
          })
      }
      val rewired = direct.transformUpWithSubqueries {
        case r @ ReusedExchangeExec(_, g: GpuShuffleExchangeExec)
            if regular.contains(g.pipelinedReuseKey) =>
          val rc = r.copy(child = regular(g.pipelinedReuseKey))
          rc.copyTagsFrom(r)
          if (needHostCoalesce && !(r eq plan)) {
            val sc = GpuShuffleCoalesceExec(rc, targetBytes)
            sc.copyTagsFrom(r)
            sc
          } else {
            rc
          }
        case r @ ReusedExchangeExec(_, s: ShuffleExchangeExec)
            if regular.contains(s.pipelinedReuseKey) =>
          val rc = r.copy(child = regular(s.pipelinedReuseKey))
          rc.copyTagsFrom(r)
          rc
      }
      if (!needHostCoalesce || regular.isEmpty) {
        rewired
      } else {
        val collapsed = rewired.transformUpWithSubqueries {
          case GpuShuffleCoalesceExec(inner: GpuShuffleCoalesceExec, _) =>
            inner
          case cb @ GpuCoalesceBatches(sc: GpuShuffleCoalesceExec, _: TargetSize) =>
            sc.copyTagsFrom(cb)
            sc
        }
        collapsed.transformUpWithSubqueries {
          case j: GpuShuffledSizedHashJoinExec[_] =>
            val newChildren = Seq(j.left, j.right).map {
              case GpuCoalesceBatches(GpuShuffleCoalesceExec(c, _), _) if isDemotedChild(c) => c
              case GpuShuffleCoalesceExec(c, _) if isDemotedChild(c) => c
              case other => other
            }
            if ((newChildren.head eq j.left) && (newChildren(1) eq j.right)) {
              j
            } else {
              val updated = j.withNewChildren(newChildren)
              updated.copyTagsFrom(j)
              updated
            }
          case x @ GpuShuffledHashJoinExec(
              _, _, _, buildSide, _,
              left: GpuShuffleCoalesceExec,
              GpuCoalesceBatches(GpuShuffleCoalesceExec(rc, _), _), _, _)
              if buildSide == GpuBuildRight && rapidsConf.shuffledHashJoinOptimizeShuffle &&
                isDemotedChild(rc) =>
            val updated = x.withNewChildren(Seq(left, rc))
            updated.copyTagsFrom(x)
            updated
          case x @ GpuShuffledHashJoinExec(
              _, _, _, buildSide, _,
              GpuCoalesceBatches(GpuShuffleCoalesceExec(lc, _), _),
              right: GpuShuffleCoalesceExec, _, _)
              if buildSide == GpuBuildLeft && rapidsConf.shuffledHashJoinOptimizeShuffle &&
                isDemotedChild(lc) =>
            val updated = x.withNewChildren(Seq(lc, right))
            updated.copyTagsFrom(x)
            updated
        }
      }
    }
  }

  def blocking(plan: SparkPlan): SparkPlan = {
    val keys = mutable.HashSet.empty[Int]
    plan.foreach {
      case g: GpuShuffleExchangeExec if g.pipelined =>
        keys += g.pipelinedReuseKey
      case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
        keys += g.pipelinedReuseKey
      case _ =>
    }
    demote(plan, keys.toSet)
  }

  // Sibling map stages can overlap, but a durable shuffle completes before its reader
  // wave. Reserve peak slots across that boundary, not the sum of successive waves.
  // Keep the group watermark independent of slot reuse.
  private[sql] def demand(plan: SparkPlan): (Int, Long) = {
    val waves = readerWaves(plan)
    val muxCounts = multiplexedExchangeTaskCounts(plan)
    val groups = mutable.Set.empty[Set[Int]]
    val producers = mutable.Set.empty[Int]
    case class Slots(active: Long, peak: Long)
    def stage(root: SparkPlan, producer: Long = 0L): Slots = {
      var readers = 0
      var stageUsesWaves = false
      var active = producer
      var prefixes = 0L
      var branches = 0L
      def input(g: GpuShuffleExchangeExec): Long = {
        g.streamingStageGroup.fold(0L) { group =>
          groups += group.keys
          val effParts =
            muxCounts.getOrElse(g.pipelinedReuseKey, g.outputPartitioning.numPartitions)
          readers = math.max(readers, effParts)
          if (group.readerWaves) stageUsesWaves = true
          if (group.leafBatchBytes > 0 && producers.add(g.pipelinedReuseKey)) 1L else 0L
        }
      }
      def visit(node: SparkPlan): Unit = node match {
        case _: QueryStageExec =>
        case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined => active += input(g)
        case g: GpuShuffleExchangeExec if g.pipelined =>
          val child = stage(g.child, input(g))
          branches += child.peak
          active += child.active
        case j @ (_: GpuShuffledHashJoinExec | _: GpuShuffledSizedHashJoinExec[_]) if waves =>
          var maxChildActive = 0L
          j.children.foreach { c =>
            val before = active
            visit(c)
            val delta = active - before
            active = before
            maxChildActive = math.max(maxChildActive, delta)
          }
          active += maxChildActive
        case e: Exchange => prefixes += stage(e.child).peak
        case other => other.children.foreach(visit)
      }
      visit(root)
      // Reserve one initial reader per wave-scheduled stage; for live non-wave stages
      // (including multiplexed GpuWriteFilesExec stages), reserve the exact live consumer count.
      if (readers > 0 && stageUsesWaves) {
        active += 1L
      } else if (readers > 0) {
        val muxRootOpt = findMuxWriteExec(root).flatMap(
          org.apache.spark.sql.rapids.shims.PipelinedShuffleShims.multiplexedWriteTaskCount)
        val stageTasks =
          muxRootOpt.getOrElse(math.max(readers, root.outputPartitioning.numPartitions))
        active += stageTasks
      }
      Slots(active, math.max(active, math.max(prefixes, branches)))
    }
    val slots = stage(plan)
    (groups.size, slots.peak)
  }

  def admit(plan: SparkPlan): (SparkPlan, () => Unit) = {
    val (groups, slots) = demand(plan)
    if (groups == 0) {
      (plan, () => ())
    } else {
      val sc = plan.session.sparkContext
      val total = sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      val capacity = RapidsPipelinedShuffleInternalManager.groupCapacity
      val execution = executionId(sc.getLocalProperty)
      // Read owner and running count from the same scheduler snapshot. Listener
      // events can lag submission, making a sibling look like a competing tenant.
      // Its durable maps drain independently; its readers already reserve slots.
      val scheduler = sc.taskScheduler
      // The sorted scheduling queue omits fully launched task sets.
      def competingTasks(pool: Pool): Long = pool.schedulableQueue.iterator().asScala.map {
        case nested: Pool => competingTasks(nested)
        case manager: TaskSetManager =>
          val props = manager.taskSet.properties
          if (props != null && execution.exists(executionId(props.getProperty).contains)) 0L
          else manager.runningTasks.toLong
        case other => other.runningTasks.toLong
      }.sum
      def ownTasks(pool: Pool): Long = pool.schedulableQueue.iterator().asScala.map {
        case nested: Pool => ownTasks(nested)
        case manager: TaskSetManager =>
          val props = manager.taskSet.properties
          if (props != null && execution.exists(executionId(props.getProperty).contains)) {
            manager.runningTasks.toLong
          } else 0L
        case _ => 0L
      }.sum
      val running = scheduler.synchronized {
        val fromQueue = competingTasks(scheduler.rootPool)
        val totalActive = scheduler match {
          case tsi: org.apache.spark.scheduler.TaskSchedulerImpl =>
            tsi.runningTasksByExecutors.valuesIterator.sum.toLong
          case _ => fromQueue
        }
        math.max(fromQueue, math.max(0L, totalActive - ownTasks(scheduler.rootPool)))
      }
      val hasMultiWaveGroup = plan.exists {
        case g: GpuShuffleExchangeExec =>
          g.pipelined && g.streamingStageGroup.exists(_.readerWaves)
        case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
          g.pipelined && g.streamingStageGroup.exists(_.readerWaves)
        case _ => false
      }
      if (running > 0 && (hasMultiWaveGroup || slots * 2 > total - running)) {
        logInfo(s"Shedding $groups streaming groups to BSP under concurrent " +
          s"tenant load ($slots slots, $running/$total busy, execution=$execution)")
        (blocking(plan), () => ())
      } else {
        capacity.acquire(groups, slots, total - running, execution) match {
          case Some(release) =>
            logInfo(s"Admitted $groups streaming groups ($slots slots)")
            (plan, release)
          case None =>
            logInfo(s"Shedding $groups streaming groups to BSP " +
              s"($slots slots, $running/$total busy, execution=$execution)")
            (blocking(plan), () => ())
        }
      }
    }
  }

  // AQE reads shuffle IDs from the original result plan during cleanup. That can
  // launch a range sample even after the action ran a blocking copy. Reject oversized
  // range plans early; ordinary shuffles need only the action-time admission check.
  def resultPlan(plan: SparkPlan): SparkPlan = {
    val samplesRange = plan.conf.adaptiveExecutionEnabled && plan.exists {
      case g: GpuShuffleExchangeExec => g.gpuOutputPartitioning.isInstanceOf[GpuRangePartitioning]
      case _ => false
    }
    def overCapacity: Boolean = {
      val sc = plan.session.sparkContext
      val (groups, slots) = demand(plan)
      val total = sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      (executionId(sc.getLocalProperty).isEmpty &&
        groups > RapidsPipelinedShuffleInternalManager.groupCapacity.limit) || slots > total
    }
    if (samplesRange && overCapacity) {
      blocking(plan)
    } else {
      GpuPipelinedShuffleResultExec(plan, Set.empty)
    }
  }

  // Count shuffle hops on the final graph, after cuts and reuse rewiring. A join,
  // union or project within a narrow stage does not add a hop.
  def annotate(rawPlan: SparkPlan, allowDemote: Boolean = true): SparkPlan = {
    if (StreamingStageGroup.enabled(rawPlan.conf) &&
        Option(SparkEnv.get).exists(_.pipelinedShuffleManager
        .isInstanceOf[RapidsPipelinedShuffleManagerLike]) &&
        rawPlan.exists { case g: GpuShuffleExchangeExec => g.pipelined; case _ => false }) {
      val limits = budget(rawPlan)
      val scOpt = Option(rawPlan.session).map(_.sparkContext)
        .orElse(org.apache.spark.SparkContext.getActive)
      val totalSlots = scOpt.map { sc =>
        math.max(2, sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile))
      }.getOrElse(16)
      val maxLiveConsumerSlots = math.max(2, totalSlots - limits.executors * 2)
      val initialMuxCounts = multiplexedExchangeTaskCounts(rawPlan)
      val plan = if (allowDemote && hasZeroD2hLivePolicy(rawPlan.conf)) {
        // Demote any non-multiplexable pipelined exchange whose consumer partition count exceeds
        // live slot capacity AND whose estimated stream volume exceeds GPU HBM queue capacity
        // (so it executes on GPU nvcomp shuffle instead of spilling D2H to host RAM across waves).
        val perExecDevQueueCap = if (limits.device >= (80L << 30)) 8L << 30 else 3L << 30
        val clusterDevQueueCap = perExecDevQueueCap * limits.executors.toLong
        def rawScanBytesInStage(p: SparkPlan): Long = p match {
          case f: org.apache.spark.sql.execution.FileSourceScanExec =>
            math.max(0L, f.relation.location.sizeInBytes)
          case g: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
            math.max(0L, g.relation.location.sizeInBytes)
          case sqs: org.apache.spark.sql.execution.adaptive.ShuffleQueryStageExec
              if sqs.isMaterialized =>
            sqs.getRuntimeStatistics.sizeInBytes.min(BigInt(Long.MaxValue / 4)).toLong.max(0L)
          case _: Exchange => 0L
          case other => other.children.map(rawScanBytesInStage).sum
        }
        val multiNodeSmallGpu = !scOpt.exists(_.isLocal) && limits.executors >= 2 &&
          limits.device < (64L << 30)
        val deferredKeys = mutable.HashSet.empty[Int]
        def collectDeferred(p: SparkPlan): Unit = {
          p match {
            case g: GpuShuffleExchangeExec if g.pipelined =>
              val hasMux = initialMuxCounts.contains(g.pipelinedReuseKey)
              val effTasks =
                initialMuxCounts.getOrElse(g.pipelinedReuseKey, g.outputPartitioning.numPartitions)
              val wideSmallGpuUnmux = multiNodeSmallGpu && !hasMux && g.output.length > 32 &&
                rawScanBytesInStage(g.child) > (2L << 30)
              if (wideSmallGpuUnmux ||
                  (effTasks > maxLiveConsumerSlots &&
                    rawScanBytesInStage(g.child) * 3L > clusterDevQueueCap)) {
                deferredKeys += g.pipelinedReuseKey
              }
              collectDeferred(g.child)
            case aqe: AdaptiveSparkPlanExec if aqe.isFinalPlan =>
              collectDeferred(aqe.executedPlan)
            case rqs: ResultQueryStageExec =>
              collectDeferred(rqs.plan)
            case other =>
              other.children.foreach(collectDeferred)
          }
          p.subqueries.foreach(collectDeferred)
        }
        collectDeferred(rawPlan)
        if (deferredKeys.nonEmpty) demote(rawPlan, deferredKeys.toSet) else rawPlan
      } else {
        rawPlan
      }
      if (!plan.exists { case g: GpuShuffleExchangeExec => g.pipelined; case _ => false }) {
        return plan
      }
      val muxCounts = multiplexedExchangeTaskCounts(plan)
      def immediatePipeKeys(node: SparkPlan): Seq[Int] = node match {
        case _: QueryStageExec | _: BroadcastExchangeLike => Nil
        case g: GpuShuffleExchangeExec => if (g.pipelined) Seq(g.pipelinedReuseKey) else Nil
        case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) =>
          if (g.pipelined) Seq(g.pipelinedReuseKey) else Nil
        case _: Exchange => Nil
        case other => other.children.flatMap(immediatePipeKeys)
      }
      def subtreePipeKeys(node: SparkPlan): Set[Int] = {
        val acc = mutable.HashSet.empty[Int]
        def walkSub(n: SparkPlan): Unit = n match {
          case _: QueryStageExec | _: BroadcastExchangeLike =>
          case g: GpuShuffleExchangeExec if g.pipelined =>
            acc += g.pipelinedReuseKey
            walkSub(g.child)
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
            acc += g.pipelinedReuseKey
          case _: Exchange =>
          case other => other.children.foreach(walkSub)
        }
        walkSub(node)
        acc.toSet
      }
      def component(root: SparkPlan): Unit = {
        val members = mutable.ArrayBuffer.empty[(GpuShuffleExchangeExec, Int, Int)]
        val leaves = mutable.HashSet.empty[Int]
        val joins = mutable.ArrayBuffer.empty[SparkPlan]
        def visit(node: SparkPlan, depth: Int, reader: Int): Unit = node match {
          case _: QueryStageExec =>
          case j: GpuDriverlessBroadcastHashJoinExec =>
            val (build, probe) = j.buildSide match {
              case GpuBuildLeft => (j.left, j.right)
              case GpuBuildRight => (j.right, j.left)
            }
            // AQE reuse wraps the admitted, already materialized shuffle. A direct
            // non-AQE build is blocking and starts its own component at depth zero.
            build match {
              case ReusedExchangeExec(_, _: GpuShuffleExchangeExec) =>
              case other => component(other)
            }
            visit(probe, depth, reader)
          case g: GpuShuffleExchangeExec if g.pipelined =>
            members += ((g, depth + 1, reader))
            val before = members.size
            visit(g.child, depth + 1, g.id)
            if (members.size == before) leaves += g.pipelinedReuseKey
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
            members += ((g, depth + 1, reader))
          case e: Exchange => component(e.child)
          // Only a zipped join guarantees that the same task opens all its inputs.
          case j @ (_: GpuShuffledHashJoinExec | _: GpuShuffledSizedHashJoinExec[_]) =>
            joins += j
            j.children.foreach(visit(_, depth, reader))
          case other if other.children.size == 1 => visit(other.children.head, depth, reader)
          case other => other.children.foreach(c => visit(c, depth, c.id))
        }
        visit(root, 0, -1)
        val keys = members.iterator.map(_._1.pipelinedReuseKey).toSet
        val upstreamByKey = members.groupBy(_._1.pipelinedReuseKey).map { case (k, occs) =>
          k -> subtreePipeKeys(occs.head._1.child)
        }
        val precedes = mutable.HashMap.empty[Int, mutable.HashSet[Int]]
        upstreamByKey.foreach { case (k, ups) =>
          ups.foreach(u => precedes.getOrElseUpdate(u, mutable.HashSet.empty) += k)
        }
        def reaches(src: Int, dst: Int): Boolean = {
          if (src == dst) true
          else {
            val seen = mutable.HashSet[Int](src)
            val q = mutable.Queue[Int](src)
            var hit = false
            while (q.nonEmpty && !hit) {
              val cur = q.dequeue()
              precedes.get(cur).foreach(_.foreach { nxt =>
                if (nxt == dst) hit = true
                else if (seen.add(nxt)) q.enqueue(nxt)
              })
            }
            hit
          }
        }
        val joinSides = mutable.HashMap.empty[Int, (SparkPlan, SparkPlan)]
        joins.foreach {
          case shj: GpuShuffledHashJoinExec =>
            val (bPlan, sPlan) =
              if (shj.buildSide == GpuBuildRight) (shj.right, shj.left) else (shj.left, shj.right)
            if (immediatePipeKeys(bPlan).nonEmpty && immediatePipeKeys(sPlan).nonEmpty) {
              joinSides(shj.id) = (bPlan, sPlan)
            }
          case sym: GpuShuffledSizedHashJoinExec[_] =>
            val preferRight = sym.joinType match {
              case org.apache.spark.sql.catalyst.plans.LeftOuter |
                   org.apache.spark.sql.catalyst.plans.LeftExistence(_) => true
              case org.apache.spark.sql.catalyst.plans.RightOuter => false
              case _ =>
                RapidsPipelinedExchangeUtils.estimatedSubtreeBytes(sym.right) <=
                  RapidsPipelinedExchangeUtils.estimatedSubtreeBytes(sym.left)
            }
            val side = if (preferRight) GpuBuildRight else GpuBuildLeft
            val (bPlan, sPlan) = if (preferRight) (sym.right, sym.left) else (sym.left, sym.right)
            if (immediatePipeKeys(bPlan).nonEmpty && immediatePipeKeys(sPlan).nonEmpty) {
              sym.setPreferredStreamBuildSide(side)
              joinSides(sym.id) = (bPlan, sPlan)
            }
          case _ =>
        }
        val occByKey = members.groupBy(_._1.pipelinedReuseKey).map { case (k, occs) =>
          k -> occs.head._1
        }
        def probeSpineLeaves(node: SparkPlan, visitedKeys: Set[Int] = Set.empty): Set[Int] =
          node match {
            case _: QueryStageExec | _: BroadcastExchangeLike => Set.empty
            case g: GpuShuffleExchangeExec if g.pipelined =>
              val k = g.pipelinedReuseKey
              if (leaves.contains(k)) Set(k)
              else if (visitedKeys.contains(k)) Set.empty
              else probeSpineLeaves(g.child, visitedKeys + k)
            case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
              val k = g.pipelinedReuseKey
              if (leaves.contains(k)) Set(k)
              else if (visitedKeys.contains(k)) Set.empty
              else occByKey.get(k).map(ex => probeSpineLeaves(ex.child, visitedKeys + k))
                .getOrElse(Set.empty)
            case _: Exchange => Set.empty
            case j @ (_: GpuShuffledHashJoinExec | _: GpuShuffledSizedHashJoinExec[_]) =>
              joinSides.get(j.id) match {
                case Some((_, subStream)) => probeSpineLeaves(subStream, visitedKeys)
                case None => j.children.flatMap(probeSpineLeaves(_, visitedKeys)).toSet
              }
            case other => other.children.flatMap(probeSpineLeaves(_, visitedKeys)).toSet
          }
        val buildBlockersByKey = mutable.HashMap.empty[Int, mutable.HashSet[Int]]
        joins.foreach { j =>
          joinSides.get(j.id).foreach { case (bPlan, sPlan) =>
            val bKeys = immediatePipeKeys(bPlan).distinct
            val bSub = subtreePipeKeys(bPlan)
            val pLeaves = probeSpineLeaves(sPlan).filterNot(bSub.contains).toSeq
            pLeaves.foreach { pk =>
              bKeys.filter(bk => bk != pk && !reaches(pk, bk)).foreach { bk =>
                precedes.getOrElseUpdate(bk, mutable.HashSet.empty) += pk
                buildBlockersByKey.getOrElseUpdate(pk, mutable.HashSet.empty) += bk
              }
            }
          }
        }
        val waves = readerWaves(plan)
        members.groupBy(_._1.pipelinedReuseKey).values.foreach { occurrences =>
          val key = occurrences.head._1.pipelinedReuseKey
          val depth = occurrences.map(_._2).max
          val leafBatch = if (leaves.contains(key)) {
            limits.batch
          } else 0L
          val localReaders = if (occurrences.forall(_._3 == occurrences.head._3)) {
            occurrences.size
          } else 1
          val blockers = buildBlockersByKey.get(key).map(_.toSet).getOrElse(Set.empty)
          val effConsumers = muxCounts.getOrElse(
            key, occurrences.head._1.outputPartitioning.numPartitions)
          val groupWaves = waves && effConsumers > maxLiveConsumerSlots
          val group = StreamingStageGroup(keys, depth, limits.host / 2 / keys.size, leafBatch,
            localReaders, occurrences.size > 1 || occurrences.head._1.replayOwner.nonEmpty,
            RapidsPipelinedShuffleInternalManager.groupCapacity.limit, groupWaves, blockers)
          occurrences.foreach { case (g, _, _) => g.streamingStageGroup = Some(group) }
        }
      }
      component(plan)
      plan
    } else {
      rawPlan
    }
  }
}

/** Retry once at a driver action boundary, never after exposing any rows to the caller. */
object StreamingStageGroupRecovery extends Logging {
  def containsGroup(plan: SparkPlan): Boolean = plan.exists {
    case g: GpuShuffleExchangeExec => g.pipelined && g.streamingStageGroup.isDefined
    case _ => false
  }

  private val lostShufflePattern =
    "PipelinedGroupLostException: Streaming stage group lost shuffle (\\d+)".r

  private def extractLostShuffleId(failure: Throwable): Option[Int] = {
    val chain = Iterator.iterate(failure)(_.getCause).takeWhile(_ != null).toSeq
    chain.collectFirst {
      case e: PipelinedGroupLostException => e.shuffleId
    }.orElse {
      chain.iterator.flatMap(t => Option(t.getMessage)).flatMap { msg =>
        lostShufflePattern.findFirstMatchIn(msg).map(_.group(1).toInt)
      }.nextOption()
    }
  }

  private def collectAllPipelinedExchanges(root: SparkPlan): Seq[GpuShuffleExchangeExec] = {
    val found = mutable.ArrayBuffer.empty[GpuShuffleExchangeExec]
    val seen = new java.util.IdentityHashMap[SparkPlan, java.lang.Boolean]()
    def visit(node: SparkPlan): Unit = {
      if (seen.put(node, java.lang.Boolean.TRUE) == null) {
        node match {
          case g: GpuShuffleExchangeExec if g.pipelined =>
            found += g
            visit(g.child)
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
            found += g
            visit(g.child)
          case q: QueryStageExec =>
            visit(q.plan)
          case other =>
            other.children.foreach(visit)
        }
        node.subqueries.foreach(visit)
      }
    }
    visit(root)
    found.toSeq
  }

  private[sql] def recover(plan: SparkPlan, failure: Throwable): SparkPlan = {
    val lostShuffleId = extractLostShuffleId(failure).getOrElse(throw failure)
    val exchanges = collectAllPipelinedExchanges(plan)
    val matched = exchanges.find(_.initializedShuffleId.contains(lostShuffleId))
      .getOrElse(throw failure)
    val keys = matched.streamingStageGroup.map(_.keys).getOrElse {
      if (StreamingStageGroup.enabled(plan.conf)) {
        Set(matched.pipelinedReuseKey)
      } else {
        throw failure
      }
    }
    val members = exchanges.filter(g => keys.contains(g.pipelinedReuseKey))
    val ids = (members.flatMap(_.initializedShuffleId) :+ lostShuffleId).distinct
    logWarning(s"Retrying streaming stage group $ids with blocking shuffle", failure)
    // Only touch the incremental manager. A fresh regular dependency allocates a new
    // shuffle ID; no cached task, handle or map status may be reused for this group.
    ids.foreach(SparkEnv.get.pipelinedShuffleManager.unregisterShuffle)
    StreamingStageGroupPlanning.demote(plan, keys)
  }

  def run[T](plan: SparkPlan)(action: SparkPlan => T): T = {
    val (selected, release) = StreamingStageGroupPlanning.admit(plan)
    try {
      action(selected)
    } catch {
      case NonFatal(e) => action(recover(selected, e))
    } finally {
      release()
    }
  }

  // A durable AQE map stage can itself consume a streaming stage group. Preserve
  // cancellation and the job's local properties when submitting the replacement.
  def submit(exchange: GpuShuffleExchangeExec,
      install: GpuShuffleExchangeExec => Unit): Future[MapOutputStatistics] = {
    val (selected, release) = StreamingStageGroupPlanning.admit(exchange)
    try {
      val result = if (selected eq exchange) {
        submitAdmitted(exchange, install)
      } else {
        val regular = selected.asInstanceOf[GpuShuffleExchangeExec]
        install(regular)
        val job = exchange.session.sparkContext.submitMapStage(regular.shuffleDependencyColumnar)
        exchange.futureAction.set(Some(job))
        job
      }
      result.andThen { case _ => release() }(ExecutionContext.parasitic)
    } catch {
      case t: Throwable =>
        release()
        throw t
    }
  }

  private def submitAdmitted(exchange: GpuShuffleExchangeExec,
      install: GpuShuffleExchangeExec => Unit): Future[MapOutputStatistics] = {
    val session = exchange.session
    val sc = session.sparkContext
    val properties = Utils.cloneProperties(sc.getLocalProperties)
    var firstOpt: Option[org.apache.spark.FutureAction[MapOutputStatistics]] = None
    val first: Future[MapOutputStatistics] = try {
      val f = sc.submitMapStage(exchange.shuffleDependencyColumnar)
      firstOpt = Some(f)
      exchange.futureAction.set(Some(f))
      f
    } catch {
      case NonFatal(e) => Future.failed(e)
    }
    first.recoverWith { case NonFatal(e) if !firstOpt.exists(_.isCancelled) =>
      val previous = sc.getLocalProperties
      sc.setLocalProperties(properties)
      try {
        session.withActive {
          val fresh = recover(exchange, e).asInstanceOf[GpuShuffleExchangeExec]
          val dependency = fresh.shuffleDependencyColumnar
          exchange.synchronized {
            if (firstOpt.exists(_.isCancelled)) throw e
            val retry = sc.submitMapStage(dependency)
            exchange.futureAction.set(Some(retry))
            install(fresh)
            retry
          }
        }
      } finally {
        sc.setLocalProperties(previous)
      }
    }(ShuffleExchangeExec.executionContext)
  }
}
