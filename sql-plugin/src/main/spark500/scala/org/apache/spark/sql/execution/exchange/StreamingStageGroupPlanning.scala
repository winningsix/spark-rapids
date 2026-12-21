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
import scala.concurrent.Future
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.{GpuBuildLeft, GpuBuildRight, GpuDeviceManager, RapidsConf}
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsUcxExchangeQueue, RapidsUcxOutputQueueManager}

import org.apache.spark.{MapOutputStatistics, SparkEnv}
import org.apache.spark.internal.Logging
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.QueryStageExec
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike
import org.apache.spark.sql.rapids.execution.GpuDriverlessBroadcastHashJoinExec
import org.apache.spark.sql.rapids.shims.{RapidsPipelinedShuffleInternalManager, StreamingStageGroup}
import org.apache.spark.util.Utils

private[sql] case class StreamingStageGroupBudget(
    device: Long, host: Long, batch: Long, executors: Int) {
  private val MaxChainedBuilds = 2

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
    !overlapping && scratch + BigInt(batch) * builds + channels.min(bytes) <= device &&
      staging + staging.min(bytes) <= host
  }
}

private[sql] object StreamingStageGroupPlanning {
  def budget(plan: SparkPlan): StreamingStageGroupBudget = {
    val conf = new RapidsConf(plan.conf)
    val batch = conf.gpuTargetBatchSizeBytes
    val capacity = RapidsPipelinedShuffleInternalManager.streamingStageGroupCapacity
    // Before registration use explicit limits, or the same four-batch working set
    // per concurrent task used to size cold GPU admission.
    val device = conf.rmmExactAlloc.orElse(capacity.map(_._1))
      .orElse(Option(GpuDeviceManager.getMemorySize).filter(_ > 0))
      .getOrElse(batch * 4 * conf.concurrentGpuTasks.fold(2)(_.intValue()))
    val host = (capacity.map(_._2).toSeq ++ Seq(conf.multiThreadReadMemoryLimit,
      conf.asyncReadMaxInFlightHostMemoryBytes) ++ conf.offHeapLimit)
      .filter(_ > 0).minOption.getOrElse(math.max(conf.pinnedPoolSize, device))
    StreamingStageGroupBudget(device, host, batch,
      math.max(1, SparkEnv.get.conf.getInt("spark.executor.instances", 1)))
  }

  // Count shuffle hops on the final graph, after cuts and reuse rewiring. A join,
  // union or project within a narrow stage does not add a hop.
  def annotate(plan: SparkPlan): SparkPlan = {
    if (StreamingStageGroup.enabled(plan.conf) &&
        Option(SparkEnv.get).exists(_.pipelinedShuffleManager
        .isInstanceOf[RapidsPipelinedShuffleManagerLike]) &&
        plan.exists { case g: GpuShuffleExchangeExec => g.pipelined; case _ => false }) {
      val limits = budget(plan)
      def component(root: SparkPlan): Unit = {
        val members = mutable.ArrayBuffer.empty[(GpuShuffleExchangeExec, Int)]
        val leaves = mutable.HashSet.empty[Int]
        def visit(node: SparkPlan, depth: Int): Unit = node match {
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
            visit(probe, depth)
          case g: GpuShuffleExchangeExec if g.pipelined =>
            members += ((g, depth + 1))
            val before = members.size
            visit(g.child, depth + 1)
            if (members.size == before) leaves += g.pipelinedReuseKey
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined =>
            members += ((g, depth + 1))
          case e: Exchange => component(e.child)
          case other => other.children.foreach(visit(_, depth))
        }
        visit(root, 0)
        val keys = members.iterator.map(_._1.pipelinedReuseKey).toSet
        members.groupBy(_._1.pipelinedReuseKey).values.foreach { occurrences =>
          val depth = occurrences.map(_._2).max
          val leafBatch = if (leaves.contains(occurrences.head._1.pipelinedReuseKey)) {
            limits.batch
          } else 0L
          val group = StreamingStageGroup(keys, depth, limits.host / 2 / keys.size, leafBatch)
          occurrences.foreach { case (g, _) => g.streamingStageGroup = Some(group) }
        }
      }
      component(plan)
    }
    plan
  }
}

/** Retry once at a driver action boundary, never after exposing any rows to the caller. */
private[spark] object StreamingStageGroupRecovery extends Logging {
  def containsGroup(plan: SparkPlan): Boolean = plan.exists {
    case g: GpuShuffleExchangeExec => g.pipelined && g.streamingStageGroup.isDefined
    case _ => false
  }

  private[sql] def recover(plan: SparkPlan, failure: Throwable): SparkPlan = {
    val lost = Iterator.iterate(failure)(_.getCause).takeWhile(_ != null).collectFirst {
      case e: PipelinedGroupLostException => e
    }.getOrElse(throw failure)
    val exchanges = plan.collect { case g: GpuShuffleExchangeExec if g.pipelined => g }
    val group = exchanges.find(_.initializedShuffleId.contains(lost.shuffleId))
      .flatMap(_.streamingStageGroup).getOrElse(throw failure)
    val members = exchanges.filter(g => group.keys.contains(g.pipelinedReuseKey))
    val ids = members.flatMap(_.initializedShuffleId).distinct
    logWarning(s"Retrying streaming stage group $ids with blocking shuffle", lost)
    // Only touch the incremental manager. A fresh regular dependency allocates a new
    // shuffle ID; no cached task, handle or map status may be reused for this group.
    ids.foreach(SparkEnv.get.pipelinedShuffleManager.unregisterShuffle)
    val regular = mutable.HashMap.empty[Int, GpuShuffleExchangeExec]
    val direct = plan.transformUp {
      case g: GpuShuffleExchangeExec if g.pipelined && group.keys(g.pipelinedReuseKey) =>
        regular.getOrElseUpdate(g.pipelinedReuseKey, {
          val fresh = g.copy(pipelined = false)(g.outputPartitioning)
          fresh.copyTagsFrom(g)
          fresh
        })
    }
    direct.transformUp {
      case ReusedExchangeExec(output, g: GpuShuffleExchangeExec)
          if g.pipelined && regular.contains(g.pipelinedReuseKey) =>
        ReusedExchangeExec(output, regular(g.pipelinedReuseKey))
    }
  }

  def run[T](plan: SparkPlan)(action: SparkPlan => T): T = {
    try {
      action(plan)
    } catch {
      case NonFatal(e) => action(recover(plan, e))
    }
  }

  // A durable AQE map stage can itself consume a streaming stage group. Preserve
  // cancellation and the job's local properties when submitting the replacement.
  def submit(exchange: GpuShuffleExchangeExec,
      install: GpuShuffleExchangeExec => Unit): Future[MapOutputStatistics] = {
    val session = exchange.session
    val sc = session.sparkContext
    val properties = Utils.cloneProperties(sc.getLocalProperties)
    val first = sc.submitMapStage(exchange.shuffleDependencyColumnar)
    exchange.futureAction.set(Some(first))
    first.recoverWith { case NonFatal(e) if !first.isCancelled =>
      val previous = sc.getLocalProperties
      sc.setLocalProperties(properties)
      try {
        session.withActive {
          val fresh = recover(exchange, e).asInstanceOf[GpuShuffleExchangeExec]
          val dependency = fresh.shuffleDependencyColumnar
          exchange.synchronized {
            if (first.isCancelled) throw e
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
