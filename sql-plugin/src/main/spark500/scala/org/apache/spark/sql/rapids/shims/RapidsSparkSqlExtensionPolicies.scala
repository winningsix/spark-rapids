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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import java.util.IdentityHashMap

import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuBringBackToHost, GpuBuildLeft, GpuColumnarToRowExec, GpuExec, GpuRowToColumnarExec, HostColumnarToGpu, RapidsConf, RapidsMeta}

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.SparkSessionExtensions
import org.apache.spark.sql.catalyst.optimizer.BuildLeft
import org.apache.spark.sql.execution.{FileSourceScanExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{QueryStageSchedulingPolicy, ReadyExchangeRef, StageDeferral, StageWaveContext, WaveRef}
import org.apache.spark.sql.execution.exchange.{Exchange, PipelinedExchangePlacementPolicy, ReusedExchangeExec, ShuffleExchangeExec, ShuffleExchangeLike, StreamingExchangeReuse, StreamingStageGroupBudget, StreamingStageGroupPlanning}
import org.apache.spark.sql.execution.joins.HashJoin
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.GpuHashJoin

/** Opt in alongside SQLExecPlugin on Spark builds providing both policy interfaces. */
class RapidsSparkSqlExtensionPolicies extends (SparkSessionExtensions => Unit) {
  override def apply(extensions: SparkSessionExtensions): Unit = {
    extensions.injectQueryStageSchedulingPolicy(_ => new GpuStageSchedulingAndPlacementPolicy)
    extensions.injectPipelinedExchangePlacementPolicy(_ => new GpuStageSchedulingAndPlacementPolicy)
  }
}

class GpuStageSchedulingAndPlacementPolicy extends QueryStageSchedulingPolicy
    with PipelinedExchangePlacementPolicy {

  private def enabled(conf: SQLConf): Boolean = {
    val rapids = new RapidsConf(conf)
    rapids.isSqlEnabled && rapids.isSqlExecuteOnGPU
  }

  private def fullPlanUcx(conf: SQLConf): Boolean =
    conf.getConf(SQLConf.DISTRIBUTED_PIPELINED_SHUFFLE_ENABLED) &&
      conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(conf) &&
      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))

  // Placement runs before the RAPIDS prep rule; AQE can still have native join nodes even
  // after prep because conversion normally happens during each stage's columnar transitions.
  private def buildAndProbe(plan: SparkPlan): Seq[(SparkPlan, SparkPlan)] = plan.collect {
    case j: GpuHashJoin =>
      if (j.buildSide == GpuBuildLeft) (j.left, j.right) else (j.right, j.left)
    case j: HashJoin if !fallback(j) =>
      if (j.buildSide == BuildLeft) (j.left, j.right) else (j.right, j.left)
  }

  private def fallback(p: SparkPlan): Boolean =
    p.getTagValue(RapidsMeta.gpuSupportedTag).exists(_.nonEmpty)

  private def crossesBoundary(p: SparkPlan, gpu: Boolean): Boolean = p match {
    case _: GpuBringBackToHost | _: GpuColumnarToRowExec | _: GpuRowToColumnarExec |
         _: HostColumnarToGpu => true
    case _ => fallback(p) || p.isInstanceOf[GpuExec] != gpu
  }

  override def deferStages(context: StageWaveContext): Seq[StageDeferral] = {
    if (!enabled(context.conf) || context.readyExchanges.isEmpty) {
      Nil
    } else {
      // QueryStageExec.id is local to its AQE plan and can collide with a SparkPlan.id.
      val live = new IdentityHashMap[SparkPlan, WaveRef]()
      val ucx = fullPlanUcx(context.conf)
      // Independent durable map jobs do not open a probe reader. Holding them behind
      // the entire build subtree serializes sibling scans in multi-join plans.
      def needsBuild(r: ReadyExchangeRef): Boolean = !ucx || r.exchange.exists {
        case s: ShuffleExchangeExec => s.pipelined
        case g: GpuShuffleExchangeExec => g.pipelined
        case _ => false
      }
      (context.inFlight ++ context.mandatoryLaunches ++ context.readyExchanges)
        .foreach(r => live.put(r.plan, r))
      buildAndProbe(context.plan).flatMap { case (build, probe) =>
        // Recompute from the current frontier, including pending reuse aliases. Materialized
        // stages are leaves and never contribute a gate, even after an unrelated completion.
        val gates = build.collect { case p if live.containsKey(p) => live.get(p) }.toSet
        if (gates.isEmpty) Nil else probe.collect {
          case p if live.containsKey(p) => live.get(p)
        }.collect { case r: ReadyExchangeRef if needsBuild(r) => StageDeferral(r, gates) }
      }
    }
  }

  override def canPipelineExchange(exchange: ShuffleExchangeLike, plan: SparkPlan,
      isAdaptive: Boolean, conf: SQLConf): Boolean = {
    !enabled(conf) || (!fallback(exchange) &&
      !crossesBoundary(exchange.child, exchange.isInstanceOf[GpuExec]))
  }

  override def selectSubgroupBarrierIds(candidateIds: Set[Int], plan: SparkPlan,
      isAdaptive: Boolean, conf: SQLConf): Set[Int] = {
    if (!enabled(conf) || candidateIds.isEmpty) {
      Set.empty
    } else if (isAdaptive && fullPlanUcx(conf)) {
      // The pre-conversion tree has neither the final join sides nor coalesced widths.
      // Keep Spark's build frontiers and canPipelineExchange checks, but let
      // capConnectedPipelinedGroups budget each UCX wave after GPU conversion. A cut
      // here would also discard every nested probe below a materialized build.
      if (conf.coalesceShufflePartitionsEnabled) {
        StreamingExchangeReuse.windowReuseBarriers(plan).intersect(candidateIds)
      } else {
        Set.empty
      }
    } else {
      val sc = plan.session.sparkContext
      val slots = sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      val busy = sc.statusTracker.getExecutorInfos.iterator.map(_.numRunningTasks().toLong).sum
      barriers(candidateIds, plan, isAdaptive, StreamingStageGroupPlanning.budget(plan),
        slots - busy)
    }
  }

  private[shims] def barriers(candidateIds: Set[Int], plan: SparkPlan, isAdaptive: Boolean,
      budget: StreamingStageGroupBudget, availableSlots: Long): Set[Int] = {
    val protectedBuilds = mutable.Set.empty[Int]
    if (isAdaptive) {
      buildAndProbe(plan).foreach { case (build, _) =>
        build.foreach {
          case s: ShuffleExchangeLike if candidateIds(s.id) => protectedBuilds += s.id
          case _ =>
        }
      }
    }

    // Grow the result group towards its producers. A rejected edge ends that path, so
    // a large prefix cannot consume the budget of an otherwise feasible suffix.
    // Count only builds in this narrow stage, not those behind another exchange.
    def stageBuilds(p: SparkPlan): Int = p match {
      case _: ShuffleExchangeLike => 0
      case _: GpuHashJoin | _: HashJoin => 1 + p.children.map(stageBuilds).sum
      case _ => p.children.map(stageBuilds).sum
    }
    val accepted = mutable.Set.empty[Int]
    var demand = plan.outputPartitioning.numPartitions.toLong
    var consumers = 0L
    var bytes = BigInt(0)
    var builds = List(stageBuilds(plan))
    val gpu = plan.isInstanceOf[GpuExec]
    // A file scan reports UnknownPartitioning(0) before its splits are planned. UCX
    // can run the scan in waves, so reserve one producer as in stage-group demand.
    // Never infer progress across a join, an exchange or a CPU fallback boundary.
    lazy val scanWaves = StreamingStageGroup.enabled(plan.conf) &&
      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(plan.conf))
    def scanLeaf(p: SparkPlan): Boolean = p match {
      case _ if crossesBoundary(p, gpu) => false
      case _: FileSourceScanExec | _: GpuFileSourceScanExec => true
      case _: Exchange => false
      case _ => p.children.size == 1 && scanLeaf(p.children.head)
    }
    def visit(p: SparkPlan): Unit = p match {
      case s: ShuffleExchangeLike if candidateIds(s.id) && !protectedBuilds(s.id) =>
        val partitions = s.child.outputPartitioning.numPartitions
        val width = if (partitions == 0 && scanWaves && scanLeaf(s.child)) 1 else partitions
        val readers = s.outputPartitioning.numPartitions
        val nextBytes = bytes + s.child.logicalLink.map(_.stats.sizeInBytes)
          .getOrElse(BigInt(Long.MaxValue))
        val nextBuilds = stageBuilds(s.child) :: builds
        if (!crossesBoundary(s, gpu) && !crossesBoundary(s.child, gpu) &&
            demand > 0 && width > 0 && readers > 0 && demand + width <= availableSlots &&
            consumers + readers <= Int.MaxValue &&
            budget.fits(builds.size, (consumers + readers).toInt, nextBuilds, nextBytes)) {
          accepted += s.id
          demand += width
          consumers += readers
          bytes = nextBytes
          builds = nextBuilds
          visit(s.child)
        }
      case _: ShuffleExchangeLike =>
      case other if !crossesBoundary(other, gpu) => other.children.foreach(visit)
      case _ =>
    }
    visit(plan)
    // A reuse alias has no children; reject its producer even if a direct reader was accepted.
    plan.collect {
      case ReusedExchangeExec(_, s: ShuffleExchangeLike) if candidateIds(s.id) => s.id
      case s: ShuffleExchangeLike if candidateIds(s.id) && !accepted(s.id) => s.id
    }.toSet
  }
}
