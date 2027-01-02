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

package org.apache.spark.sql.rapids.shims

import java.nio.file.Files
import java.util.concurrent.{CyclicBarrier, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.concurrent.{Await, ExecutionContext, Future}
import scala.concurrent.duration._

import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuShuffleCoalesceExec,
  GpuShuffledSymmetricHashJoinExec, GpuSortExec, RapidsConf, RequireSingleBatch}
import com.nvidia.spark.rapids.shuffle.{RapidsUcxOutputQueue, RapidsUcxOutputQueueManager}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.scheduler.{SparkListener, SparkListenerStageSubmitted}
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.execution.exchange.{ReusedExchangeExec, StreamingStageGroupPlanning}
import org.apache.spark.sql.functions.expr
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.util.Utils

class SelectiveRtmPlannerAndDemoteSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {

  private def baseGpuConf(master: String, shuffleMode: String): SparkConf = {
    new SparkConf()
      .setMaster(master)
      .setAppName("SelectiveRtmPlannerAndDemoteSuite")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.cudf.shuffle.mode", shuffleMode)
      .set("spark.cudf.sql.enabled", "true")
      .set("spark.cudf.sql.test.enabled", "true")
      .set("spark.cudf.memory.gpu.allocFraction", "0.3")
      .set("spark.cudf.memory.gpu.maxAllocFraction", "0.5")
      .set("spark.cudf.sql.concurrentGpuTasks", "4")
      .set("spark.cudf.sql.batchSizeBytes", "65536")
      .set("spark.sql.shuffle.partitions", "2")
      .set("spark.speculation", "false")
      .set("spark.ui.enabled", "false")
  }

  private def withCustomSession(conf: SparkConf)(body: SparkSession => Unit): Unit = {
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
    val spark = SparkSession.builder().config(conf).getOrCreate()
    try {
      body(spark)
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
    }
  }

  private def collectPipelinedExchanges(plan: SparkPlan): Seq[GpuShuffleExchangeExec] =
    collect(plan) { case g: GpuShuffleExchangeExec if g.pipelined => g }

  private def sortedRows(rows: Array[Row]): Seq[Row] =
    rows.toSeq.sortBy(r => (r.getLong(0), if (r.length > 1) r.getLong(1) else 0L))

  test("A1: MULTITHREADED demote restores GpuShuffleCoalesceExec and survives 4-stream FAIR load") {
    val dir = Files.createTempDirectory("rtm-a1-mt")
    val conf = baseGpuConf("local[8]", "MULTITHREADED")
      .set("spark.scheduler.mode", "FAIR")
      .set("spark.cudf.sql.streamingStageGroup.maxConcurrentStreamingGroups", "1")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(conf) { spark =>
        val leftPath = dir.resolve("left").toString
        val rightPath = dir.resolve("right").toString
        spark.range(0, 12000, 1, 4)
          .selectExpr("id as k", "id % 97 as grp", "id * 3 as v")
          .write.mode("overwrite").parquet(leftPath)
        spark.range(0, 6000, 2, 2)
          .selectExpr("id as rk", "id % 13 as w")
          .write.mode("overwrite").parquet(rightPath)

        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
        val cpuAgg = sortedRows(
          spark.read.parquet(leftPath).groupBy("grp").sum("v").collect())
        val cpuJoin = sortedRows(
          spark.read.parquet(leftPath).join(spark.read.parquet(rightPath), expr("k = rk"))
            .groupBy("grp").sum("v").collect())
        spark.conf.set("spark.cudf.sql.enabled", "true")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")

        // 1. Direct plan shape + execution verification on demote() under MULTITHREADED
        val aggDf = spark.read.parquet(leftPath).groupBy("grp").sum("v")
        assert(sortedRows(aggDf.collect()) == cpuAgg)
        val admittedPlan = aggDf.queryExecution.executedPlan
        val pipeKeys = collectPipelinedExchanges(admittedPlan).map(_.pipelinedReuseKey).toSet
        assert(pipeKeys.nonEmpty, s"Expected pipelined exchange before demote:\n$admittedPlan")

        val demotedPlan = StreamingStageGroupPlanning.demote(admittedPlan, pipeKeys)
        assert(collectPipelinedExchanges(demotedPlan).isEmpty)
        val shuffleCoalesces = collect(demotedPlan) { case sc: GpuShuffleCoalesceExec => sc }
        assert(shuffleCoalesces.nonEmpty,
          s"MULTITHREADED demote must restore GpuShuffleCoalesceExec:\n$demotedPlan")
        val danglingCoalesceBatches = collect(demotedPlan) {
          case cb @ GpuCoalesceBatches(_: GpuShuffleExchangeExec, _) => cb
        }
        assert(danglingCoalesceBatches.isEmpty,
          s"Demoted MULTITHREADED exchange must not feed GpuCoalesceBatches:\n$demotedPlan")
        val demotedRows = demotedPlan.executeCollect().length
        assert(demotedRows == cpuAgg.length)

        // Preserve RequireSingleBatch above GpuShuffleCoalesceExec when required by parent
        val singleEx = collect(admittedPlan) { case g: GpuShuffleExchangeExec => g }.head
        val singleBatchWrapped = GpuCoalesceBatches(singleEx, RequireSingleBatch)
        val demotedSingle = StreamingStageGroupPlanning.demote(
          singleBatchWrapped, Set(singleEx.pipelinedReuseKey))
        demotedSingle match {
          case GpuCoalesceBatches(_: GpuShuffleCoalesceExec, RequireSingleBatch) =>
          case other =>
            fail(s"Expected GpuCoalesceBatches(GpuShuffleCoalesceExec, RequireSingleBatch): $other")
        }

        // Unwrap GpuShuffleCoalesceExec directly under GpuShuffledSymmetricHashJoinExec
        val joinDf = spark.read.parquet(leftPath)
          .join(spark.read.parquet(rightPath), expr("k = rk"))
          .groupBy("grp").sum("v")
        assert(sortedRows(joinDf.collect()) == cpuJoin)
        val joinPlan = joinDf.queryExecution.executedPlan
        val joinKeys = collectPipelinedExchanges(joinPlan).map(_.pipelinedReuseKey).toSet
        val demotedJoinPlan = StreamingStageGroupPlanning.demote(joinPlan, joinKeys)
        collect(demotedJoinPlan) { case j: GpuShuffledSymmetricHashJoinExec => j }.foreach { j =>
          assert(!j.left.isInstanceOf[GpuShuffleCoalesceExec])
          assert(!j.right.isInstanceOf[GpuShuffleCoalesceExec])
        }
        assert(demotedJoinPlan.executeCollect().length == cpuJoin.length)

        // 2. Live 4-stream FAIR contention forcing StreamingStageGroupPlanning.admit -> demote()
        val regularShuffleStages = new AtomicInteger(0)
        val streamingShuffleStages = new AtomicInteger(0)
        val stageListener = new SparkListener {
          override def onStageSubmitted(event: SparkListenerStageSubmitted): Unit = {
            if (event.stageInfo.name.contains("parquet") ||
                event.stageInfo.rddInfos.exists(_.name.contains("MapPartitionsRDD"))) {
              if (event.stageInfo.rddInfos.exists(_.name.contains("StreamingStageGroupRDD"))) {
                streamingShuffleStages.incrementAndGet()
              } else if (event.stageInfo.parentIds.isEmpty) {
                regularShuffleStages.incrementAndGet()
              }
            }
          }
        }
        spark.sparkContext.addSparkListener(stageListener)
        val pool = Executors.newFixedThreadPool(4)
        implicit val ec: ExecutionContext = ExecutionContext.fromExecutor(pool)
        val gate = new CyclicBarrier(4)
        try {
          // Hold the single groupCapacity lease while testing admit() directly, then release
          // and run 4 concurrent FAIR SQL streams end-to-end.
          val innerPlan = collect(admittedPlan) {
            case r: org.apache.spark.sql.execution.exchange.GpuPipelinedShuffleResultExec => r.child
          }.headOption.getOrElse(stripAQEPlan(admittedPlan))
          val held = RapidsPipelinedShuffleInternalManager.groupCapacity
            .acquire(1, 1, 8, Some("holder")).get
          val (shedPlan, shedRelease) = try {
            StreamingStageGroupPlanning.admit(innerPlan)
          } finally {
            held()
          }
          shedRelease()
          assert(collectPipelinedExchanges(shedPlan).isEmpty)
          assert(collect(shedPlan) { case sc: GpuShuffleCoalesceExec => sc }.nonEmpty)
          assert(shedPlan.executeCollect().length == cpuAgg.length)

          regularShuffleStages.set(0)
          streamingShuffleStages.set(0)
          val futures = (0 until 4).map { idx =>
            Future {
              val s = spark.newSession()
              s.sparkContext.setLocalProperty("spark.scheduler.pool", s"fair-mt-$idx")
              try {
                gate.await(30, TimeUnit.SECONDS)
                val df = s.read.parquet(leftPath)
                  .where(s"k >= ${idx * 10}")
                  .groupBy("grp").sum("v")
                val rows = df.collect()
                assert(rows.nonEmpty)
                rows.length
              } finally {
                s.sparkContext.setLocalProperty("spark.scheduler.pool", null)
              }
            }
          }
          val counts = Await.result(Future.sequence(futures), 90.seconds)
          spark.sparkContext.listenerBus.waitUntilEmpty(10000)
          assert(counts.forall(_ > 0))
          assert(regularShuffleStages.get() >= 1,
            s"Expected >= 1 FAIR stream shed to regular MULTITHREADED shuffle, " +
              s"regular=${regularShuffleStages.get()}, streaming=${streamingShuffleStages.get()}")
        } finally {
          spark.sparkContext.removeSparkListener(stageListener)
          pool.shutdownNow()
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A1 negative control: UCX mode demote keeps GpuCoalesceBatches without host coalesce") {
    val dir = Files.createTempDirectory("rtm-a1-ucx")
    val conf = baseGpuConf("local[4]", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.range(0, 4000, 1, 2).selectExpr("id % 31 as k", "id as v").write.parquet(path)
        val df = spark.read.parquet(path).groupBy("k").sum("v")
        assert(df.collect().length == 31)
        val plan = df.queryExecution.executedPlan
        val keys = collectPipelinedExchanges(plan).map(_.pipelinedReuseKey).toSet
        assert(keys.nonEmpty)
        val demoted = StreamingStageGroupPlanning.demote(plan, keys)
        assert(collectPipelinedExchanges(demoted).isEmpty)
        assert(collect(demoted) { case sc: GpuShuffleCoalesceExec => sc }.isEmpty,
          s"UCX GPU shuffle demote must not insert GpuShuffleCoalesceExec:\n$demoted")
        assert(demoted.executeCollect().length == 31)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A2: shared exchanges stay materialized by default so ReusedExchange scans once") {
    val dir = Files.createTempDirectory("rtm-a2-reuse")
    val conf = baseGpuConf("local[8]", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.exchange.reuse", "true")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(conf) { spark =>
        val factPath = dir.resolve("fact").toString
        val otherPath = dir.resolve("other").toString
        spark.range(0, 8000, 1, 4)
          .selectExpr("id % 53 as k", "id % 11 as c1", "id * 2 as v")
          .write.parquet(factPath)
        spark.range(0, 4000, 1, 2)
          .selectExpr("id % 53 as ok", "id as ov")
          .write.parquet(otherPath)

        spark.read.parquet(factPath).createOrReplaceTempView("fact_t")
        spark.read.parquet(otherPath).createOrReplaceTempView("other_t")

        val multiBranchSql =
          """WITH shared_agg AS (
            |  SELECT k, sum(v) AS sv FROM fact_t WHERE k IS NOT NULL GROUP BY k
            |)
            |SELECT a.k, a.sv + b.sv AS total
            |FROM shared_agg a
            |JOIN shared_agg b ON a.k = b.k
            |UNION ALL
            |SELECT c.k, c.sv * 2 AS total
            |FROM shared_agg c
            |WHERE c.sv > 10""".stripMargin

        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
        val expected = sortedRows(spark.sql(multiBranchSql).collect())

        spark.conf.set("spark.cudf.sql.enabled", "true")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")

        for (aqe <- Seq(true, false)) {
          spark.conf.set("spark.sql.adaptive.enabled", aqe.toString)
          val df = spark.sql(multiBranchSql)
          val actual = sortedRows(df.collect())
          assert(actual == expected, s"Parity mismatch for aqe=$aqe")

          val plan = df.queryExecution.executedPlan
          val reusedNodes = collect(plan) { case r: ReusedExchangeExec => r }
          assert(reusedNodes.size >= 2,
            s"Expected >= 2 ReusedExchangeExec nodes for 3-branch CTE (aqe=$aqe):\n$plan")
          val factScans = collect(plan) {
            case s: GpuFileSourceScanExec
                if s.relation.location.rootPaths.exists(_.toString.contains("fact")) => s
          }
          assert(factScans.size == 1,
            s"Shared CTE must scan fact_t only once (aqe=$aqe), found ${factScans.size}:\n$plan")
          val directExchanges = collect(plan) { case g: GpuShuffleExchangeExec => g }
          reusedNodes.foreach { r =>
            r.child match {
              case g: GpuShuffleExchangeExec =>
                assert(!g.pipelined)
                assert(directExchanges.exists(_ eq g),
                  s"ReusedExchangeExec must reference the exact direct GpuShuffleExchangeExec " +
                    s"instance after transition overrides (aqe=$aqe):\n$plan")
              case _ =>
            }
          }
        }

        // Negative control 1: unshared distinct-table join still pipelines with default config
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        val distinctJoin = spark.sql(
          "SELECT k, sum(v + ov) FROM fact_t JOIN other_t ON k = ok GROUP BY k")
        assert(distinctJoin.collect().nonEmpty)
        assert(collectPipelinedExchanges(distinctJoin.queryExecution.executedPlan).nonEmpty,
          "Unshared distinct-table join must still pipeline")

        // Negative control 2: explicit multicastReuse.enabled=true pipelines same-stage diamond
        spark.conf.set(RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.key, "true")
        try {
          val diamondDf = spark.sql(
            """WITH g AS (SELECT k, sum(v) AS sv FROM fact_t GROUP BY k)
              |SELECT /*+ SHUFFLE_HASH(b) */ a.k, a.sv + b.sv
              |FROM g a JOIN g b ON a.k = b.k""".stripMargin)
          assert(diamondDf.collect().length == 53)
          assert(collectPipelinedExchanges(diamondDf.queryExecution.executedPlan).nonEmpty,
            "Explicit multicastReuse.enabled=true must allow same-stage diamond pipelining")
        } finally {
          spark.conf.set(RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.key, "false")
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A3: pure write sink and immediate blocking GpuSortExec skip pipelining by default") {
    val dir = Files.createTempDirectory("rtm-a3-sink-sort")
    val conf = baseGpuConf("local[4]", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._
        val inPath = dir.resolve("in").toString
        val dimPath = dir.resolve("dim").toString
        spark.range(0, 6000, 1, 2)
          .selectExpr("id % 29 as k", "id as v", "cast(id % 7 as string) as tag")
          .write.parquet(inPath)
        spark.range(0, 29, 1, 2)
          .selectExpr("id as dk", "id * 10 as w")
          .write.parquet(dimPath)

        var lastWritePlan: SparkPlan = null
        val qeListener = new org.apache.spark.sql.util.QueryExecutionListener {
          override def onSuccess(funcName: String,
              qe: org.apache.spark.sql.execution.QueryExecution, durationNs: Long): Unit = {
            lastWritePlan = qe.executedPlan
          }
          override def onFailure(funcName: String,
              qe: org.apache.spark.sql.execution.QueryExecution, error: Exception): Unit = {}
        }
        spark.listenerManager.register(qeListener)

        // 1. Pure sink: Scan -> Repartition -> Project -> Parquet Write stays non-pipelined
        val pureOut = dir.resolve("pure_out").toString
        spark.read.parquet(inPath)
          .repartition(2, $"k")
          .selectExpr("k", "v + 1 as v2", "tag")
          .write.mode("overwrite").parquet(pureOut)
        spark.sparkContext.listenerBus.waitUntilEmpty(10000)
        assert(lastWritePlan != null)
        assert(collectPipelinedExchanges(lastWritePlan).isEmpty,
          s"Pure file-write sink must not pipeline:\n$lastWritePlan")
        assert(spark.read.parquet(pureOut).count() == 6000L)

        // 2. Immediate blocking sort: Scan -> Repartition -> SortWithinPartitions -> Write/Collect
        val sortDf = spark.read.parquet(inPath)
          .repartition(2, $"k")
          .sortWithinPartitions($"v".desc)
        assert(sortDf.collect().length == 6000)
        val sortPlan = sortDf.queryExecution.executedPlan
        assert(collect(sortPlan) { case s: GpuSortExec => s }.nonEmpty)
        assert(collectPipelinedExchanges(sortPlan).isEmpty,
          s"Immediate blocking GpuSortExec must keep input shuffle non-pipelined:\n$sortPlan")

        val sortWriteOut = dir.resolve("sort_out").toString
        lastWritePlan = null
        spark.read.parquet(inPath)
          .repartition(2, $"k")
          .sortWithinPartitions($"v".desc)
          .write.mode("overwrite").parquet(sortWriteOut)
        spark.sparkContext.listenerBus.waitUntilEmpty(10000)
        assert(lastWritePlan != null)
        assert(collectPipelinedExchanges(lastWritePlan).isEmpty,
          s"Repartition -> Sort -> Write must not pipeline:\n$lastWritePlan")
        assert(spark.read.parquet(sortWriteOut).count() == 6000L)

        // 3. Negative control A: Compute-heavy Join + Aggregate before Write STILL pipelines!
        val joinWriteOut = dir.resolve("join_out").toString
        lastWritePlan = null
        spark.read.parquet(inPath)
          .join(spark.read.parquet(dimPath), $"k" === $"dk")
          .groupBy($"tag")
          .agg(org.apache.spark.sql.functions.sum($"v" + $"w").as("total"))
          .write.mode("overwrite").parquet(joinWriteOut)
        spark.sparkContext.listenerBus.waitUntilEmpty(10000)
        assert(lastWritePlan != null)
        assert(collectPipelinedExchanges(lastWritePlan).nonEmpty,
          s"Compute-heavy Join + Agg before Write must remain pipelined:\n$lastWritePlan")

        // 4. Negative control B: Disabling skipPureSinkAndBlockingSort allows pipelining sort/sink
        spark.conf.set(
          RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.key, "false")
        try {
          val unskippedSort = spark.read.parquet(inPath)
            .repartition(2, $"k")
            .sortWithinPartitions($"v".desc)
          assert(unskippedSort.collect().length == 6000)
          assert(collectPipelinedExchanges(unskippedSort.queryExecution.executedPlan).nonEmpty,
            "Disabling skipPureSinkAndBlockingSort.enabled must allow pipelining")
        } finally {
          spark.conf.set(
            RapidsConf.PIPELINED_SHUFFLE_SKIP_PURE_SINK_AND_BLOCKING_SORT_ENABLED.key, "true")
          spark.listenerManager.unregister(qeListener)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A4: low-permit single-GPU guard caps multi-hop at <= 2 permits and scales producer cap") {
    // Part (b): Unit & runtime verification of proportional maxPureProducersPerExecutor scaling
    val conf8 = new SparkConf().set("spark.executor.cores", "16").set("spark.task.cpus", "2")
    assert(RapidsUcxOutputQueueManager.executorTaskSlotCapacity(conf8) == 8)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf8), 0) == 8)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf8), 1) == 8)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf8), 2) == 4)

    val conf32 = new SparkConf().set("spark.executor.cores", "32").set("spark.task.cpus", "1")
    assert(RapidsUcxOutputQueueManager.executorTaskSlotCapacity(conf32) == 32)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf32), 1) == 32)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf32), 2) == 16)

    val conf64 = new SparkConf().set("spark.executor.cores", "64").set("spark.task.cpus", "1")
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf64), 1) == 64)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(conf64), 2) == 32)

    val confOverride = new SparkConf()
      .set("spark.executor.cores", "64")
      .set(RapidsConf.PIPELINED_SHUFFLE_MAX_PURE_PRODUCERS_PER_EXECUTOR.key, "14")
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(confOverride), 1) == 14)
    assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(Some(confOverride), 2) == 7)

    // Verify RapidsUcxOutputQueue admits > 8 concurrent pure producers on a high-core executor
    val dir = Files.createTempDirectory("rtm-a4-permits")
    val sessionConf = baseGpuConf("local[16]", "UCX")
      .set("spark.executor.cores", "32")
      .set("spark.task.cpus", "1")
      .set("spark.cudf.sql.concurrentGpuTasks", "2")
      .set("spark.sql.shuffle.partitions", "2")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(sessionConf) { spark =>
        import spark.implicits._
        assert(RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(
          Some(SparkEnv.get.conf), 1) == 32)
        val q = new RapidsUcxOutputQueue(77001, 16, 1024L * 1024L)
        try {
          var waited = 0
          for (i <- 1 to 16) {
            assert(q.acquirePureProducerPermit(
              new MockTaskContext(88000L + i, 0), () => waited += 1))
          }
          assert(waited == 0, "16 concurrent pure producers must fit within the 24-slot limit")
          for (_ <- 1 to 16) {
            q.releasePureProducerPermit()
          }
        } finally {
          q.closeAndRelease()
        }

        // Part (a): Low-permit single-GPU guard (concurrentGpuTasks <= 2 vs >= 3)
        val factPath = dir.resolve("fact").toString
        val dim1Path = dir.resolve("dim1").toString
        val dim2Path = dir.resolve("dim2").toString
        spark.range(0, 8000, 1, 4)
          .selectExpr("id as fk1", "(id * 7) % 2000 as fk2", "id % 19 as grp", "id * 3 as amt")
          .write.parquet(factPath)
        spark.range(0, 8000, 2, 2)
          .selectExpr("id as pk1", "id % 11 as w1")
          .write.parquet(dim1Path)
        spark.range(0, 2000, 1, 2)
          .selectExpr("id as pk2", "id % 13 as w2")
          .write.parquet(dim2Path)

        def multiHopQuery: DataFrame = {
          val f = spark.read.parquet(factPath)
          val d1 = spark.read.parquet(dim1Path)
          val d2 = spark.read.parquet(dim2Path)
          f.join(d1, $"fk1" === $"pk1")
            .join(d2, $"fk2" === $"pk2")
            .groupBy($"grp")
            .agg(org.apache.spark.sql.functions.sum($"amt" + $"w1" + $"w2").as("total"))
        }

        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
        val expected = sortedRows(multiHopQuery.collect())
        spark.conf.set("spark.cudf.sql.enabled", "true")
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")

        // At concurrentGpuTasks = 2 (exact <= 2 boundary): multi-hop is gated to <= 1 hop/group
        spark.conf.set("spark.cudf.sql.concurrentGpuTasks", "2")
        val df2 = multiHopQuery
        assert(sortedRows(df2.collect()) == expected)
        val pipe2 = collectPipelinedExchanges(df2.queryExecution.executedPlan)
        assert(pipe2.nonEmpty, "Single-hop pipelining must still remain active at 2 permits")
        val maxDepth2 =
          pipe2.flatMap(_.streamingStageGroup.map(_.upstreamDepth)).foldLeft(0)(math.max)
        assert(maxDepth2 <= 1,
          s"concurrentGpuTasks=2 on single GPU must gate multi-hop to <= 1, got $maxDepth2")

        // Negative control 1: exact boundary concurrentGpuTasks = 3 (> 2) admits multi-hop (>= 2)
        spark.conf.set("spark.cudf.sql.concurrentGpuTasks", "3")
        val df3 = multiHopQuery
        assert(sortedRows(df3.collect()) == expected)
        val pipe3 = collectPipelinedExchanges(df3.queryExecution.executedPlan)
        val maxDepth3 =
          pipe3.flatMap(_.streamingStageGroup.map(_.upstreamDepth)).foldLeft(0)(math.max)
        assert(maxDepth3 >= 2,
          s"concurrentGpuTasks=3 must admit multi-hop groups (depth >= 2), got $maxDepth3")

        // Negative control 2: disabling lowPermitSingleGpuGuard at concurrentGpuTasks=2 admits >= 2
        spark.conf.set("spark.cudf.sql.concurrentGpuTasks", "2")
        spark.conf.set(
          RapidsConf.PIPELINED_SHUFFLE_LOW_PERMIT_SINGLE_GPU_GUARD_ENABLED.key, "false")
        try {
          val dfUnguarded = multiHopQuery
          assert(sortedRows(dfUnguarded.collect()) == expected)
          val pipeUnguarded = collectPipelinedExchanges(dfUnguarded.queryExecution.executedPlan)
          val maxDepthUnguarded =
            pipeUnguarded.flatMap(_.streamingStageGroup.map(_.upstreamDepth)).foldLeft(0)(math.max)
          assert(maxDepthUnguarded >= 2)
        } finally {
          spark.conf.set(
            RapidsConf.PIPELINED_SHUFFLE_LOW_PERMIT_SINGLE_GPU_GUARD_ENABLED.key, "true")
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("V2 scan statistics and heavy local WindowExec sorts are gated while SMJ sorts stay free") {
    withCustomSession(baseGpuConf("local[4]", "MULTITHREADED")) { spark =>
      import java.util.OptionalLong
      import org.apache.spark.sql.catalyst.expressions.{Alias, Ascending, AttributeReference,
        CurrentRow, RowNumber, SpecifiedWindowFrame, UnboundedPreceding, WindowExpression,
        WindowSpecDefinition}
      import org.apache.spark.sql.catalyst.plans.Inner
      import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
      import org.apache.spark.sql.connector.catalog.{Table, TableCapability}
      import org.apache.spark.sql.connector.read.{Batch, Scan, Statistics,
        SupportsReportStatistics}
      import org.apache.spark.sql.execution.SortExec
      import org.apache.spark.sql.execution.datasources.v2.BatchScanExec
      import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS,
        RapidsPipelinedExchangeUtils, ShuffleExchangeExec}
      import org.apache.spark.sql.execution.joins.SortMergeJoinExec
      import org.apache.spark.sql.execution.window.WindowExec
      import org.apache.spark.sql.types.{LongType, StructField, StructType}

      val tblSchema = StructType(Seq(StructField("k", LongType), StructField("v", LongType)))
      val attrs = Seq(
        AttributeReference("k", LongType)(),
        AttributeReference("v", LongType)())

      def makeV2Scan(bytes: Long): BatchScanExec = {
        val dummyTable = new Table {
          override def name(): String = "v2_tbl"
          override def schema(): StructType = tblSchema
          override def capabilities(): java.util.Set[TableCapability] =
            java.util.Collections.emptySet()
        }
        val dummyScan = new Scan with SupportsReportStatistics {
          override def readSchema(): StructType = tblSchema
          override def toBatch: Batch = null
          override def estimateStatistics(): Statistics = new Statistics {
            override def sizeInBytes(): OptionalLong = OptionalLong.of(bytes)
            override def numRows(): OptionalLong = OptionalLong.empty()
          }
        }
        BatchScanExec(attrs, dummyScan, Seq.empty, None, dummyTable, None)
      }

      val smallScan = makeV2Scan(64L * 1024L * 1024L)
      val heavyScan = makeV2Scan(8L * 1024L * 1024L * 1024L)
      assert(RapidsPipelinedExchangeUtils.estimatedSubtreeBytes(heavyScan) ==
        BigInt(8L * 1024L * 1024L * 1024L))

      val order = Seq(org.apache.spark.sql.catalyst.expressions.SortOrder(attrs.head, Ascending))
      val frame = SpecifiedWindowFrame(
        org.apache.spark.sql.catalyst.expressions.RowFrame, UnboundedPreceding, CurrentRow)
      val winSpec = WindowSpecDefinition(Seq(attrs.head), order, frame)
      val rnExpr = Alias(WindowExpression(RowNumber(), winSpec), "rn")()

      // Small (< 2 GiB) WindowExec local sort: NOT blocked
      val smallEx = ShuffleExchangeExec(HashPartitioning(Seq(attrs.head), 16), smallScan,
        ENSURE_REQUIREMENTS)
      val smallWin = WindowExec(Seq(rnExpr), Seq(attrs.head), order,
        SortExec(order, global = false, child = smallEx))
      assert(!RapidsPipelinedExchangeUtils.isBlockedByPureSinkOrImmediateSort(
        smallEx, smallWin, spark.sessionState.conf))

      // Heavy (>= 2 GiB) WindowExec local sort: BLOCKED so AQE materializes ShuffleQueryStageExec
      val heavyEx = ShuffleExchangeExec(HashPartitioning(Seq(attrs.head), 16), heavyScan,
        ENSURE_REQUIREMENTS)
      val heavyWin = WindowExec(Seq(rnExpr), Seq(attrs.head), order,
        SortExec(order, global = false, child = heavyEx))
      assert(RapidsPipelinedExchangeUtils.isBlockedByPureSinkOrImmediateSort(
        heavyEx, heavyWin, spark.sessionState.conf))

      // Heavy (>= 2 GiB) SortMergeJoinExec (which GpuOverrides replaces with HashJoin): NOT blocked
      val heavyExL = ShuffleExchangeExec(HashPartitioning(Seq(attrs.head), 16), heavyScan,
        ENSURE_REQUIREMENTS)
      val heavyExR = ShuffleExchangeExec(HashPartitioning(Seq(attrs(1)), 16), heavyScan,
        ENSURE_REQUIREMENTS)
      val smj = SortMergeJoinExec(
        Seq(attrs.head), Seq(attrs(1)), Inner, None,
        SortExec(order, global = false, child = heavyExL),
        SortExec(Seq(org.apache.spark.sql.catalyst.expressions.SortOrder(attrs(1), Ascending)),
          global = false, child = heavyExR))
      assert(!RapidsPipelinedExchangeUtils.isBlockedByPureSinkOrImmediateSort(
        heavyExL, smj, spark.sessionState.conf))
    }
  }

  test("write-sink pipelined shuffles right-size tiny inputs while preserving 12x wave width") {
    val dir = Files.createTempDirectory("rtm-writesink-parts")
    val conf = baseGpuConf("local[16]", "UCX")
      .set("spark.executor.cores", "16")
      .set("spark.task.cpus", "1")
      .set("spark.sql.shuffle.partitions", "192")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "268435456")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.shuffle.pipelined.nestedProbe.enabled", "true")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.shuffle.streaming.maxActiveProducers", "16")
      .set("spark.cudf.shuffle.pipelined.reader.taskCpus", "1")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set(StreamingStageGroup.Enabled, "true")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._
        val srcA = dir.resolve("src_a").toString
        val srcB = dir.resolve("src_b").toString
        val outTbl = dir.resolve("out_tbl").toString
        spark.range(0, 300000, 1, 4)
          .selectExpr("id as k", "id % 17 as g", "id * 2 as v",
            "concat('payload_', cast(id as string)) as s1")
          .write.option("compression", "none").parquet(srcA)
        spark.range(0, 100000, 1, 4)
          .selectExpr("id as k", "id * 3 as w")
          .write.option("compression", "none").parquet(srcB)

        // 1. Non-write .collect() query pipelines all 192 partitions (12x slot ratio!)
        val dfCollect = spark.read.parquet(srcA).as("a")
          .join(spark.read.parquet(srcB).as("b"), $"a.k" === $"b.k")
          .groupBy($"a.g")
          .agg(org.apache.spark.sql.functions.sum($"a.v" + $"b.w").as("s"))
        val expected = sortedRows(dfCollect.collect())
        val collectPipe = collectPipelinedExchanges(dfCollect.queryExecution.executedPlan)
        assert(collectPipe.nonEmpty)
        assert(collectPipe.forall(_.outputPartitioning.numPartitions == 192))

        // 2. Tiny write-sink query right-sizes pipelined partitions (<= 8) and matches output
        var writePlans = Seq.empty[SparkPlan]
        val qeListener = new org.apache.spark.sql.util.QueryExecutionListener {
          override def onSuccess(funcName: String,
              qe: org.apache.spark.sql.execution.QueryExecution, durationNs: Long): Unit = {
            writePlans :+= qe.executedPlan
          }
          override def onFailure(funcName: String,
              qe: org.apache.spark.sql.execution.QueryExecution, exception: Exception): Unit = {}
        }
        spark.listenerManager.register(qeListener)
        try {
          spark.read.parquet(srcA).as("a")
            .join(spark.read.parquet(srcB).as("b"), $"a.k" === $"b.k")
            .groupBy($"a.g")
            .agg(org.apache.spark.sql.functions.sum($"a.v" + $"b.w").as("s"))
            .write.mode("overwrite").parquet(outTbl)
          spark.sparkContext.listenerBus.waitUntilEmpty(5000)
        } finally {
          spark.listenerManager.unregister(qeListener)
        }
        assert(sortedRows(spark.read.parquet(outTbl).collect()) == expected)
        val writePipe = writePlans.flatMap(collectPipelinedExchanges)
        assert(writePipe.nonEmpty)
        assert(writePipe.forall(_.outputPartitioning.numPartitions <= 8),
          s"Expected right-sized <= 8 partitions on tiny write-sink query, got: " +
            writePipe.map(_.outputPartitioning.numPartitions))

        // 3. Larger (> advisory / 8) write-sink query preserves full 192 pipelined partitions
        writePlans = Seq.empty[SparkPlan]
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1048576")
        spark.listenerManager.register(qeListener)
        try {
          spark.read.parquet(srcA).as("a")
            .join(spark.read.parquet(srcB).as("b"), $"a.k" === $"b.k")
            .groupBy($"a.g")
            .agg(org.apache.spark.sql.functions.sum($"a.v" + $"b.w").as("s"))
            .write.mode("overwrite").parquet(outTbl)
          spark.sparkContext.listenerBus.waitUntilEmpty(5000)
        } finally {
          spark.listenerManager.unregister(qeListener)
        }
        val largeWritePipe = writePlans.flatMap(collectPipelinedExchanges)
        assert(largeWritePipe.nonEmpty)
        assert(largeWritePipe.exists(_.outputPartitioning.numPartitions == 192),
          s"Expected join exchanges to preserve 192 partitions, got: " +
            largeWritePipe.map(_.outputPartitioning.numPartitions))

        // 4. Sub-advisory multi-wave write-sink shuffle (advisory = 16 MiB, input > advisory / 8
        //    yet * 8 < 192 * advisory) materializes for AQE coalescing (< 192 partitions)
        writePlans = Seq.empty[SparkPlan]
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "16777216")
        spark.listenerManager.register(qeListener)
        try {
          spark.read.parquet(srcA).as("a")
            .join(spark.read.parquet(srcB).as("b"), $"a.k" === $"b.k")
            .groupBy($"a.g")
            .agg(org.apache.spark.sql.functions.sum($"a.v" + $"b.w").as("s"))
            .write.mode("overwrite").parquet(outTbl)
          spark.sparkContext.listenerBus.waitUntilEmpty(5000)
        } finally {
          spark.listenerManager.unregister(qeListener)
        }
        assert(sortedRows(spark.read.parquet(outTbl).collect()) == expected)
        val subAdvisoryExchanges = writePlans.flatMap { p =>
          collect(p) { case g: GpuShuffleExchangeExec => g }
        }
        assert(subAdvisoryExchanges.nonEmpty)
        assert(!subAdvisoryExchanges.exists(g =>
          g.pipelined && g.outputPartitioning.numPartitions == 192),
          s"Sub-advisory 192-part write-sink shuffles must materialize for AQE coalescing:\n" +
            writePlans.mkString("\n"))

        // 5. Range-partitioned write sink materializes immediate shuffle frontier below range
        //    sketch while keeping deeper join exchanges pipelined
        writePlans = Seq.empty[SparkPlan]
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1048576")
        spark.listenerManager.register(qeListener)
        try {
          spark.read.parquet(srcA).as("a")
            .join(spark.read.parquet(srcB).as("b"), $"a.k" === $"b.k")
            .groupBy($"a.g")
            .agg(org.apache.spark.sql.functions.sum($"a.v" + $"b.w").as("s"))
            .repartitionByRange(4, $"s".desc)
            .write.mode("overwrite").parquet(outTbl)
          spark.sparkContext.listenerBus.waitUntilEmpty(5000)
        } finally {
          spark.listenerManager.unregister(qeListener)
        }
        assert(sortedRows(spark.read.parquet(outTbl).collect()) == expected)
        val rangeWritePlan = writePlans.last
        val rangeExchanges = collect(rangeWritePlan) {
          case g: GpuShuffleExchangeExec
              if g.gpuOutputPartitioning
                .isInstanceOf[com.nvidia.spark.rapids.shims.GpuRangePartitioning] =>
            g
        }
        assert(rangeExchanges.nonEmpty, s"Expected GpuRangePartitioning in:\n$rangeWritePlan")
        def immediateGpuShuffleFrontier(node: SparkPlan): Seq[GpuShuffleExchangeExec] =
          node match {
            case q: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
              q.plan match {
                case g: GpuShuffleExchangeExec => Seq(g)
                case _ => Nil
              }
            case g: GpuShuffleExchangeExec => Seq(g)
            case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) => Seq(g)
            case _: org.apache.spark.sql.execution.exchange.Exchange => Nil
            case other => other.children.flatMap(immediateGpuShuffleFrontier)
          }
        rangeExchanges.foreach { rEx =>
          assert(!rEx.pipelined)
          val immediateChildFrontier = immediateGpuShuffleFrontier(rEx.child)
          assert(immediateChildFrontier.nonEmpty)
          assert(immediateChildFrontier.forall(!_.pipelined),
            s"Immediate frontier below GpuRangePartitioning must materialize:\n$rangeWritePlan")
        }
        assert(collectPipelinedExchanges(rangeWritePlan).nonEmpty,
          s"Deeper join exchanges below materialized range frontier must still pipeline:\n" +
            rangeWritePlan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("blocking() demotes unannotated and ReusedExchangeExec pipelined shuffles") {
    withCustomSession(baseGpuConf("local[4]", "UCX")
        .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
        .set("spark.sql.adaptive.enabled", "false")
        .set(StreamingStageGroup.Enabled, "false")) { spark =>
      val dir = Files.createTempDirectory("rtm-blocking-reused")
      try {
        val p = dir.resolve("in").toString
        spark.range(0, 2000, 1, 2).selectExpr("id % 19 as k", "id as v").write.parquet(p)
        val df = spark.read.parquet(p).groupBy("k").sum("v")
        assert(df.collect().length == 19)
        val plan = df.queryExecution.executedPlan
        val pipeBefore = collectPipelinedExchanges(plan)
        assert(pipeBefore.nonEmpty && pipeBefore.forall(_.streamingStageGroup.isEmpty))
        val blocked = StreamingStageGroupPlanning.blocking(plan)
        assert(collectPipelinedExchanges(blocked).isEmpty,
          s"blocking() must demote pipelined exchanges even without streamingStageGroup:\n$blocked")
      } finally {
        Utils.deleteRecursively(dir.toFile)
      }
    }
  }
}
