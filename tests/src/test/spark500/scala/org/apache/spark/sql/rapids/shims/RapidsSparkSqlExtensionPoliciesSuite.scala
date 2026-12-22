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

import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}

import scala.concurrent.{Await, ExecutionContext, Future}
import scala.concurrent.duration._

import com.nvidia.spark.rapids.{CoalesceReadOption, GpuBuildLeft, GpuJoinUtils, GpuRangeExec, GpuShuffledHashJoinExec, GpuSinglePartitioning, RapidsMeta}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.{Row, SparkSession, SparkSessionExtensions}
import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.execution.{ProjectExec, SparkPlan, UnionExec}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanHelper, ShuffleQueryStageExec, StageDeferral, StageWaveContext}
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ShuffleExchangeExec, StreamingStageGroupBudget, StreamingStageGroupPlanning}
import org.apache.spark.sql.execution.joins.ShuffledHashJoinExec

private object CompetingJob {
  // local[6] runs the competing tasks in the same JVM as the planning thread.
  val release = new CountDownLatch(1)
}

class RapidsSparkSqlExtensionPoliciesSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {
  private def withSession(ext: SparkSessionExtensions => Unit)(body: SparkSession => Unit): Unit = {
    val spark = SparkSession.builder().master("local[6]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.shuffle.manager.incremental",
        "org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager")
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .config("spark.sql.autoBroadcastJoinThreshold", "-1")
      .config("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
      .config("spark.sql.shuffle.partitions", "2")
      .config("spark.sql.shuffle.localPipelined.enabled", "false")
      .config("spark.cudf.sql.enabled", "true")
      .config("spark.cudf.sql.batchSizeBytes", "1m")
      .config("spark.cudf.memory.gpu.allocSize", "1g")
      .withExtensions(new RapidsSparkSqlExtensionPolicies)
      .withExtensions(ext).getOrCreate()
    try {
      body(spark)
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
    }
  }

  private def join(build: String): String =
    s"SELECT /*+ SHUFFLE_HASH($build) */ a.id FROM range(0, 20, 1, 2) a " +
      "JOIN range(0, 4, 1, 2) b ON a.id = b.id"

  test("AQE schedules real GPU hash join plans in both directions before CPU execution") {
    val waves = new ConcurrentLinkedQueue[StageWaveContext]()
    withSession { ext =>
      // Exercise the GPU plan at the actual AQE hook without a CUDA context. Only the final
      // result operator is lowered back to Spark; Spark runs both exchange jobs unmodified.
      ext.injectQueryStagePrepRule(_ => _.transformUp {
        case j: ShuffledHashJoinExec =>
          GpuShuffledHashJoinExec(j.leftKeys, j.rightKeys, j.joinType,
            GpuJoinUtils.getGpuBuildSide(j.buildSide), j.condition, j.left, j.right,
            CoalesceReadOption(j.conf), j.isSkewJoin)(j.leftKeys, j.rightKeys)
      })
      ext.injectResultStageOptimizerRule(_ => _.transformUp {
        case j: GpuShuffledHashJoinExec =>
          ShuffledHashJoinExec(j.leftKeys, j.rightKeys, j.joinType,
            if (j.buildSide == GpuBuildLeft) BuildLeft else BuildRight,
            j.condition, j.left, j.right, j.isSkewJoin)
      })
      ext.injectQueryStageSchedulingPolicy(_ => w => { waves.add(w); Nil })
    } { spark =>
      for (side <- Seq("a", "b")) {
        val df = spark.sql(join(side))
        assert(df.collect().map(_.getLong(0)).sorted.toSeq == (0L until 4L))
        val first = waves.remove()
        assert(first.plan.exists(_.isInstanceOf[GpuShuffledHashJoinExec]))
        val Seq(left, right) = first.readyExchanges
        val (build, probe) = if (side == "a") (left, right) else (right, left)
        val next = waves.remove()
        assert(next.lastWaveResolution.deferred == Seq(StageDeferral(probe, Set(build))))
        assert(next.lastWaveResolution.completedGates == Set(build))
        assert(next.materializedStages.size == 1 && next.readyExchanges.size == 1)
        assert(waves.isEmpty)
      }
    }
  }

  test("native AQE placement protects the build and pipelines only the aggregate suffix") {
    val waves = new ConcurrentLinkedQueue[StageWaveContext]()
    withSession(_.injectQueryStageSchedulingPolicy(_ => w => { waves.add(w); Nil })) { spark =>
      spark.conf.set("spark.sql.shuffle.localPipelined.enabled", "true")
      val df = spark.sql(s"SELECT sum(id) FROM (${join("b")})")
      assert(df.collect().toSeq == Seq(Row(6L)))
      val Seq(probe, build) = waves.remove().readyExchanges
      val next = waves.remove()
      assert(next.lastWaveResolution.deferred == Seq(StageDeferral(probe, Set(build))))
      assert(next.lastWaveResolution.completedGates == Set(build))
      assert(next.materializedStages.head.isInstanceOf[ShuffleQueryStageExec])
      assert(collect(df.queryExecution.executedPlan) {
        case e: ShuffleExchangeExec => e.pipelined
      } == Seq(true, false, false))
    }
  }

  test("a competing job sheds the pipeline without changing the query result") {
    withSession(_ => ()) { spark =>
      val sc = spark.sparkContext
      spark.conf.set("spark.sql.shuffle.localPipelined.enabled", "true")
      def check(pipelined: Boolean): Unit = {
        val df = spark.sql("SELECT sum(id) FROM range(0, 4, 1, 2)")
        assert(df.collect().toSeq == Seq(Row(6L)))
        assert(collect(df.queryExecution.executedPlan) {
          case e: ShuffleExchangeExec => e.pipelined
        } == Seq(pipelined))
      }
      check(pipelined = true)
      val job = Future {
        sc.range(0, 4, 1, 4).foreach(_ => CompetingJob.release.await(60, TimeUnit.SECONDS))
      }(ExecutionContext.global)
      try {
        val deadline = 30.seconds.fromNow
        def busy: Int = sc.statusTracker.getExecutorInfos.iterator.map(_.numRunningTasks()).sum
        while (busy < 4 && deadline.hasTimeLeft()) Thread.sleep(10)
        assert(busy == 4)
        check(pipelined = false)
      } finally {
        CompetingJob.release.countDown()
        Await.result(job, 30.seconds)
      }
    }
  }

  test("UCX leases reuse slots across durable cuts but not across concurrent siblings") {
    withSession(_ => ()) { spark =>
      val gpu = GpuRangeExec(0, 16, 1, 16, spark.range(16).queryExecution.sparkPlan.output, 1024)
      def durable(child: SparkPlan): GpuShuffleExchangeExec =
        GpuShuffleExchangeExec(GpuSinglePartitioning, child, ENSURE_REQUIREMENTS)(SinglePartition)
      def pipe(child: SparkPlan, keys: Set[Int], leaf: Boolean): GpuShuffleExchangeExec = {
        val exchange = durable(child).withPipelinedShuffle
        exchange.streamingStageGroup = Some(StreamingStageGroup(keys, 1, 1024,
          if (leaf) 1024 else 0))
        exchange
      }
      val first = pipe(gpu, Set(1, 2), leaf = true)
      val chain = pipe(first, Set(1, 2), leaf = false)
      val second = pipe(durable(chain), Set(3), leaf = true)
      val sibling = pipe(gpu, Set(4), leaf = true)
      assert(StreamingStageGroupPlanning.demand(chain) == (1, 3L))
      assert(StreamingStageGroupPlanning.demand(second) == (2, 3L))
      val branches = UnionExec(Seq(durable(chain), durable(sibling)))
      assert(StreamingStageGroupPlanning.demand(branches) == (2, 5L))
    }
  }

  test("GPU group cuts honor device, host, live slots and fallback on either side") {
    withSession(_ => ()) { spark =>
      val leaf = spark.range(2).queryExecution.sparkPlan
      val gpu = GpuRangeExec(0, 2, 1, 2, leaf.output, 1024)
      val inner = GpuShuffleExchangeExec(GpuSinglePartitioning, gpu,
        ENSURE_REQUIREMENTS)(SinglePartition)
      val outer = GpuShuffleExchangeExec(GpuSinglePartitioning, inner,
        ENSURE_REQUIREMENTS)(SinglePartition)
      val ids = Set(inner.id, outer.id)
      val policy = new GpuStageSchedulingAndPlacementPolicy
      val budget = StreamingStageGroupBudget(1L << 32, 1L << 32, 1024, 1)
      def cuts(b: StreamingStageGroupBudget, slots: Long): Set[Int] =
        policy.barriers(ids, outer, isAdaptive = true, b, slots)
      assert(cuts(budget, 4) == Set.empty)
      assert(cuts(budget.copy(device = 1), 4).contains(outer.id))
      assert(cuts(budget.copy(host = 2048), 4) == Set(inner.id))
      assert(cuts(budget, 3) == Set(inner.id))
      assert(cuts(budget, 1).contains(outer.id))
      val cpu = ProjectExec(inner.output, inner)
      assert(policy.barriers(ids, cpu, isAdaptive = true, budget, 4) == Set(inner.id))
      val mixed = ShuffleExchangeExec(SinglePartition, gpu)
      assert(!policy.canPipelineExchange(mixed, mixed, isAdaptive = true, mixed.conf))
      gpu.setTagValue(RapidsMeta.gpuSupportedTag, Set("CPU fallback"))
      assert(!policy.canPipelineExchange(inner, outer, isAdaptive = true, outer.conf))
    }
  }
}
