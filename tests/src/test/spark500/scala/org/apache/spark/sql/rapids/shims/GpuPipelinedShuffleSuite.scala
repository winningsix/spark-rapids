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
import java.util.concurrent.atomic.AtomicLong

import com.nvidia.spark.rapids.{GpuColumnarBatchSerializer, GpuDeviceManager, GpuMetric, GpuShuffleCoalesceExec, NoopMetric, ParquetFooterStatsRule, PushSelectiveDimJoinBelowFactJoinRule, RapidsConf, RowBasedShuffleChecksumConf, StrategyRules, StreamingStageGroupAdmission}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsUcxExchangeQueue, RapidsUcxOutputQueueManager, RapidsUcxPacket}
import com.nvidia.spark.rapids.spill.SpillFramework
import io.netty.buffer.Unpooled
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, SparkEnv, TaskContext}
import org.apache.spark.paths.SparkPath
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.shuffle.streaming.StreamingShuffleSerializerInstance
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, EqualNullSafe, EqualTo, GreaterThan, GreaterThanOrEqual, In, InSubquery, IsNotNull, IsNull, LessThanOrEqual, ListQuery, Literal, Not}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftOuter, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Expand, Filter, HintInfo, Join, JoinHint, LocalLimit, LogicalPlan, NO_BROADCAST_HASH, Project, SHUFFLE_HASH}
import org.apache.spark.sql.execution.{PlanLater, ReusedSubqueryExec, SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanHelper, BroadcastQueryStageExec, LogicalQueryStage, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.datasources.{FilePartition, HadoopFsRelation, InMemoryFileIndex, LogicalRelation, PartitionedFile}
import org.apache.spark.sql.execution.exchange.{EnablePipelinedShuffle, EnsureRequirements, RapidsPipelinedExchangeUtils, ReusedExchangeExec, ShuffleExchangeExec, StreamingExchangeReuse, StreamingStageGroupBudget, StreamingStageGroupPlanning, StreamingStageGroupRecovery}
import org.apache.spark.sql.execution.reuse.ReuseExchangeAndSubquery
import org.apache.spark.sql.rapids.{GpuFileSourceScanExec, GpuShuffleEnv}
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExecBase, GpuDriverlessBroadcastHashJoinExec}
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase._
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{ByteType, DataType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.Utils

class GpuPipelinedShuffleSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {

  private val tmpRoot = Files.createTempDirectory("gpu-pipelined-shuffle-suite")

  test("native reader starts on demand and never prefetches a second host batch") {
    val reads = new AtomicLong()
    def input = Iterator.tabulate(2) { i =>
      reads.incrementAndGet()
      new ColumnarBatch(Array.empty, i + 1)
    }
    val unused = new MockTaskContext(1L, 0)
    val unopened = new PipelinedShuffleShims.PipelinedBatches(unused, input)
    unused.markTaskComplete()
    assert(!unopened.hasNext && reads.get() == 0)
    val task = new MockTaskContext(2L, 0)
    val reader = new PipelinedShuffleShims.PipelinedBatches(task, input)
    try {
      assert(reader.hasNext && reader.hasNext && reads.get() == 1)
      withResource(reader.next())(b => assert(b.numRows() == 1))
      withResource(reader.next())(b => assert(b.numRows() == 2))
      assert(!reader.hasNext && reads.get() == 2)
    } finally {
      task.markTaskComplete()
    }
  }

  test("plugin shutdown releases pending UCX buffers before Spark stops the managers") {
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
      .set("spark.shuffle.manager.incremental", GpuShuffleEnv.RAPIDS_PIPELINED_SHUFFLE_CLASS)
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
    withCustomSession(conf) { _ =>
      PipelinedShuffleShims.initPipelinedShuffleManagerIfNeeded()
      val queue = RapidsUcxOutputQueueManager.prepareShuffle(42, 1)
      val packet = new RapidsUcxPacket(null, Array.empty,
        ai.rapids.cudf.DeviceMemoryBuffer.allocate(32), null, 32, false)
      withResource(packet) { p =>
        queue.enqueueBatch(Array(0), Array(p), isSingleUse = true)
        assert(p.currentDevBuf != null)
        GpuShuffleEnv.shutdown()
        assert(p.currentDevBuf == null)
      }
    }
  }

  test("local multicast shares one device allocation until pressure forces a spill") {
    SpillFramework.initialize(new RapidsConf(new SparkConf))
    try {
      val source = new RapidsUcxExchangeQueue(40)
      val budget = new AtomicLong(32 + java.lang.Long.BYTES)
      withResource(new UcxPartitionFanout(40, 3, budget, source, localFanout = true)) { stream =>
        val packet = new RapidsUcxPacket(null, Array.empty,
          ai.rapids.cudf.DeviceMemoryBuffer.allocate(32), null, 32, false)
        source.enqueueBatch(Array(packet), atEnd = false, reservedBytes = 0)
        source.markNoMoreSources()
        def next() = stream.poll(stream.attach(), null, 1000L, () => ())._1.get
        val device = withResource(next())(_.currentDevBuf)
        withResource(next()) { copy =>
          assert(copy.currentDevBuf eq device)
          assert(copy.currentHostBuf == null)
        }
        assert(budget.get() == 0)
        assert(SpillFramework.stores.deviceStore.spill(1) == 32)
        withResource(next()) { last =>
          assert(last.currentDevBuf.getLength == 32)
        }
        assert(budget.get() == 32 + java.lang.Long.BYTES)
      }
    } finally {
      SpillFramework.shutdown()
    }
  }

  test("multicast drains the build before probe attachment and releases each last host ref") {
    val source = new RapidsUcxExchangeQueue(41, highWaterMark = 1)
    val packetBytes = 32 + java.lang.Long.BYTES
    val budget = new AtomicLong(3 * packetBytes)
    withResource(new UcxPartitionFanout(41, 3, budget, source)) { stream =>
      val build = stream.attach()
      val probe = stream.attach()
      def read(index: Int): Option[RapidsUcxPacket] =
        stream.poll(index, null, 1000L, () => ())._1
      for (i <- 0 until 3) {
        val packet = new RapidsUcxPacket(null, Array.empty,
          ai.rapids.cudf.DeviceMemoryBuffer.allocate(32), null, 32, false)
        source.enqueueBatch(Array(packet), atEnd = false, reservedBytes = 0)
        withResource(read(build).get) { p => assert(p.currentDevBuf != null) }
        assert(budget.get() == (2 - i) * packetBytes)
      }
      source.markNoMoreSources()
      assert(read(build).isEmpty)
      val late = stream.attach()
      assert(Seq(build, probe, late) == Seq(0, 1, 2))
      intercept[PipelinedGroupLostException](stream.attach())
      for (i <- 0 until 3) {
        withResource(read(probe).get) { first =>
          assert(first.currentDevBuf == null)
          withResource(read(late).get) { last =>
            assert(first.currentHostBuf eq last.currentHostBuf)
          }
        }
        assert(budget.get() == (i + 1) * packetBytes)
      }
      assert(read(late).isEmpty && read(probe).isEmpty)
    }
  }

  test("a range sample after the broadcast adds a reader before releasing the prefix") {
    val source = new RapidsUcxExchangeQueue(43)
    val budget = new AtomicLong(8)
    withResource(new UcxPartitionFanout(43, 2, budget, source)) { stream =>
      source.enqueueBatch(Array(new RapidsUcxPacket(null, Array.empty, null, null, 0, false)),
        atEnd = false, reservedBytes = 0)
      source.markNoMoreSources()
      def drain(index: Int): Unit = {
        withResource(stream.poll(index, null, 1000L, () => ())._1.get) { packet =>
          assert(packet.dataSize == 0)
        }
        assert(stream.poll(index, null, 1000L, () => ())._1.isEmpty)
      }
      drain(stream.attach())
      drain(stream.attach(3))
      assert(budget.get() == 0)
      drain(stream.attach(3))
      assert(budget.get() == 8)
      intercept[PipelinedGroupLostException](stream.attach(4))
    }
  }

  test("multicast host exhaustion fails the group and cancellation returns reservations") {
    val source = new RapidsUcxExchangeQueue(42)
    val packetBytes = 32 + java.lang.Long.BYTES
    val budget = new AtomicLong(packetBytes)
    withResource(new UcxPartitionFanout(42, 2, budget, source)) { stream =>
      val index = stream.attach()
      source.enqueueBatch(Array.fill(2)(new RapidsUcxPacket(null, Array.empty,
        ai.rapids.cudf.DeviceMemoryBuffer.allocate(32), null, 32, false)), false, 0)
      withResource(stream.poll(index, null, 1000L, () => ())._1.get) { _ =>
        assert(budget.get() == 0)
      }
      val lost = intercept[PipelinedGroupLostException] {
        stream.poll(index, null, 1000L, () => ())
      }
      assert(lost.shuffleId == 42 && budget.get() == 0)
    }
    assert(budget.get() == packetBytes)
  }

  test("AQE pipelines only the private final Top-N gather above materialized stages") {
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    withCustomSession(conf) { spark =>
      def query() = spark.sql(
        "SELECT id % 17 AS k, count(*) AS n FROM range(0, 100, 1, 4) " +
          "GROUP BY 1 ORDER BY k DESC LIMIT 5")
      val expected = query().collect().toList
      spark.conf.set("spark.rapids.sql.enabled", "true")
      for (enabled <- Seq(false, true)) {
        spark.conf.set(StreamingStageGroup.Enabled, enabled)
        val df = query()
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        val stages = collect(plan) { case s: ShuffleQueryStageExec => s }
        assert(stages.nonEmpty && stages.forall(_.isMaterialized), plan)
        val exchanges = collect(plan) { case g: GpuShuffleExchangeExec => g }
        val (gathers, upstream) = exchanges.partition(_.gpuOutputPartitioning.numPartitions == 1)
        assert(gathers.size == 1 && gathers.head.pipelined == enabled, plan)
        assert(upstream.nonEmpty && upstream.forall(!_.pipelined), plan)
      }
    }
  }

  test("full-plan AQE admits UCX producer waves wider than the available slots") {
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.extensions", classOf[RapidsSparkSqlExtensionPolicies].getName)
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set(StreamingStageGroup.Enabled, "true")
    withCustomSession(conf) { spark =>
      val df = spark.sql("SELECT id % 2, count(*) FROM range(0, 4000, 1, 16) GROUP BY 1")
      assert(df.collect().toSet == Set(Row(0L, 2000L), Row(1L, 2000L)))
      val plan = df.queryExecution.executedPlan
      val exchanges = collectPipelinedExchanges(plan)
      assert(exchanges.size == 1, plan)
      assert(StreamingStageGroupPlanning.demand(exchanges.head) == (1, 3L))
      // A cache probe can register a group without ever submitting a job epoch.
      val probe = exchanges.head.copy()(exchanges.head.outputPartitioning)
      StreamingStageGroupPlanning.annotate(probe)
      val before = RapidsPipelinedShuffleInternalManager.currentActiveConsumerTaskDemand
      try {
        val dep = probe.shuffleDependencyColumnar
          .asInstanceOf[GpuPipelinedShuffleDependency[_, _, _]]
        assert(dep.streamingStageGroup.isDefined && dep.rdd.partitions.nonEmpty)
        assert(SparkEnv.get.pipelinedShuffleManager.holdsShuffle(dep.shuffleId))
        assert(RapidsPipelinedShuffleInternalManager.currentActiveConsumerTaskDemand == before)
      } finally {
        probe.initializedShuffleId.foreach(SparkEnv.get.pipelinedShuffleManager.unregisterShuffle)
      }
    }
  }

  test("AQE UCX keeps multicast but leaves coalescible cross-job shuffles to AQE") {
    checkExchangeReuse(coalesce = true)
  }

  test("AQE UCX diamond and sequential broadcast reuse share one GPU shuffle") {
    checkExchangeReuse(coalesce = false)
  }

  private def checkExchangeReuse(coalesce: Boolean): Unit = {
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.rapids.sql.concurrentGpuTasks", "1")
      .set("spark.rapids.sql.batchSizeBytes", "32768")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", coalesce.toString)
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.exchange.reuse", "true")
      .set(RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.key, "true")
      .set(StreamingStageGroup.Enabled, "true")
    withCustomSession(conf) { spark =>
      val dir = Files.createTempDirectory(tmpRoot, "diamond")
      try {
        val path = dir.resolve("input").toString
        spark.range(0, 4000, 1, 3).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("diamond")
        if (coalesce) {
          val window = spark.sql(
            """WITH g AS (SELECT id, rank() OVER (PARTITION BY id % 43 ORDER BY id) r
              |  FROM diamond)
              |SELECT a.id, b.id, c.id FROM g a JOIN g b ON a.id % 43 = b.id % 43
              |JOIN g c ON a.id % 43 = c.id % 43 WHERE a.r = b.r + 1 AND a.r = c.r - 1
              |""".stripMargin)
          val required = EnsureRequirements().apply(window.queryExecution.sparkPlan.clone())
          val hashes = required.collect { case s: ShuffleExchangeExec => s }
          assert(hashes.groupBy(_.canonicalized).values.exists(_.size == 3), required)
          assert(StreamingExchangeReuse.defer(required) eq required, required)
          val reused = ReuseExchangeAndSubquery(required)
          assert(StreamingExchangeReuse.windowReuseBarriers(reused).nonEmpty, reused)
        }
        for (hint <- Seq("SHUFFLE_HASH", "BROADCAST")) {
          def query = spark.sql(
            s"""WITH g AS (SELECT id % 43 k, sum(id) v FROM diamond GROUP BY id % 43)
               |SELECT /*+ $hint(b) */ a.k, a.v + b.v FROM g a JOIN g b ON a.k = b.k
               |""".stripMargin)
          spark.conf.set("spark.rapids.sql.enabled", "false")
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
          val expected = query.collect().toList.sortBy(_.getLong(0))
          spark.conf.set("spark.rapids.sql.enabled", "true")
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          val df = query
          val required = EnsureRequirements().apply(df.queryExecution.sparkPlan.clone())
          val deduped = ReuseExchangeAndSubquery(required)
          val sameStage = StreamingExchangeReuse.sameStageKeys(deduped, pipelinedOnly = false)
          assert(sameStage.nonEmpty == (hint == "SHUFFLE_HASH"), deduped)
          if (hint == "BROADCAST") {
            val hashes = required.collect { case s: ShuffleExchangeExec => s }
            assert(hashes.size == 2 && hashes.head.sameResult(hashes.last), required)
            assert((StreamingExchangeReuse.defer(required) eq required) == coalesce, required)
            // Cluster AQE marks a shareable stage for materialization independently
            // of coalescing. A local session doesn't normally set this tag.
            val cached = df.queryExecution.analyzed.clone()
            cached.setTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE, true)
            hashes.foreach(_.setLogicalLink(cached))
            assert(StreamingExchangeReuse.defer(required) eq required, required)
          }
          assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
          val plan = df.queryExecution.executedPlan
          val exchanges = collectPipelinedExchanges(plan)
          if (coalesce && hint == "BROADCAST") {
            assert(exchanges.forall(_.replayOwner.isEmpty), plan)
          } else {
            assert(exchanges.nonEmpty && exchanges.map(_.shuffleId).distinct.size == 1, plan)
            val dep = exchanges.head.shuffleDependencyColumnar
              .asInstanceOf[GpuPipelinedShuffleDependency[_, _, _]]
            if (hint == "BROADCAST") {
              assert(exchanges.size == 2 && dep.replayReaderRouteCount == 1, plan)
              assert(!dep.isReplayLeaseAvailable, plan)
            } else {
              assert(dep.readerRouteMultiplicity == 2 && dep.localFanout, plan)
              assert(collect(plan) {
                case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) => g.shuffleId
              }.contains(dep.shuffleId), plan)
            }
          }
        }
        for (body <- Seq("SELECT k, v FROM g WHERE v > (SELECT min(v) FROM g)",
            "SELECT k % 3, sum(v) FROM g GROUP BY k % 3 HAVING sum(v) > (SELECT min(v) FROM g)",
            "SELECT k, v + (SELECT min(v) FROM g) FROM g")) {
          def scalar = spark.sql(
            s"WITH g AS (SELECT id % 43 k, sum(id) v FROM diamond GROUP BY id % 43) $body")
          spark.conf.set("spark.rapids.sql.enabled", "false")
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
          val reference = scalar.collect().toList.sortBy(_.getLong(0))
          spark.conf.set("spark.rapids.sql.enabled", "true")
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          val df = scalar
          assert(df.collect().toList.sortBy(_.getLong(0)) == reference)
          val plan = df.queryExecution.executedPlan
          val shared = (plan +: subqueriesAll(plan)).flatMap(collectPipelinedExchanges)
            .filter(_.replayOwner.nonEmpty)
          if (coalesce) {
            assert(shared.isEmpty, plan)
          } else {
            assert(shared.size == 2 && shared.map(_.shuffleId).distinct.size == 1, plan)
          }
        }
      } finally {
        Utils.deleteRecursively(dir.toFile)
      }
    }
  }

  test("only remote file splits reserve streaming scan admission up to one batch") {
    val group = StreamingStageGroup(Set(1), 1, 256L, 100L)
    def file(path: String) = PartitionedFile(InternalRow.empty,
      SparkPath.fromUrlString(path), 0L, 60L)
    val local = file("file:///data/a")
    val remote = file("s3a://bucket/b")
    assert(group.remoteScanBytes(FilePartition(0, Array(local, file("/data/b")))) == 0)
    assert(group.remoteScanBytes(FilePartition(0, Array(local, remote))) == 60)
    val both = FilePartition(0, Array(remote, file("hdfs://cluster/c")))
    assert(group.remoteScanBytes(both) == 100)
    assert(group.copy(leafBatchBytes = 0).remoteScanBytes(both) == 0)
  }

  test("streaming stage group admission checks both memory pools at the exact boundary") {
    val budget = StreamingStageGroupBudget(700, 300, 100, 1)
    assert(budget.fits(2, 1, Seq(0), 100))
    assert(!budget.copy(device = 699).fits(2, 1, Seq(0), 100))
    assert(!budget.copy(host = 299).fits(2, 1, Seq(0), 100))
    assert(!budget.fits(2, 1, Seq(0), 100, observedDevice = 201))
    assert(!budget.fits(2, 1, Seq(0), 100, observedHost = 101))
  }

  test("streaming stage group admission limits overlapping builds, not just join stages") {
    val budget = StreamingStageGroupBudget(1000, 300, 100, 1)
    assert(budget.fits(2, 2, Seq(1, 1), 100))
    assert(!budget.fits(2, 2, Seq(1, 2), 100))
    assert(!budget.fits(2, 2, Seq(2, 1), 100))
    assert(budget.fits(2, 2, Seq(3, 0), 100))
    assert(!budget.copy(device = 999).fits(2, 2, Seq(3, 0), 100))
  }

  test("AQE cache probes only replace their own pending consumer demand") {
    val pending = new RapidsPipelinedExchangeUtils.PendingReservations
    val execution = Some("1")
    pending.reserve(10, 32, execution, 0L)
    pending.reserve(20, 32, execution, 1L)
    pending.reserve(10, 16, Some("2"), 2L)
    pending.reserve(10, 16, None, 3L)
    val sibling = new Thread(() => pending.reserve(10, 16, execution, 4L))
    sibling.start()
    sibling.join()
    assert(pending.otherDemand(Set(10), None, 5L) == 112)
    assert(pending.otherDemand(Set(10), execution, 6L) == 80)
    pending.reserve(10, 32, execution, 7L)
    pending.register(40, 8L)
    assert(pending.otherDemand(Set.empty, execution, 9L) == 72)
    assert(pending.otherDemand(Set(10), Some("2"), 10L) == 64)
    assert(pending.otherDemand(Set.empty, execution, 1000L) == 0)
  }

  private def baseGpuConf(master: String): SparkConf = {
    new SparkConf()
      .setMaster(master)
      .setAppName("GpuPipelinedShuffleSuite")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.rapids.sql.enabled", "true")
      .set("spark.rapids.sql.test.enabled", "true")
      .set("spark.rapids.memory.gpu.allocFraction", "0.3")
      .set("spark.rapids.memory.gpu.maxAllocFraction", "0.5")
      .set("spark.rapids.sql.concurrentGpuTasks", "2")
      .set("spark.sql.shuffle.partitions", "2")
      .set("spark.speculation", "false")
      .set("spark.ui.enabled", "false")
  }

  private def withCustomSession(conf: SparkConf)(body: SparkSession => Unit): Unit = {
    SparkSession.getActiveSession.orElse(SparkSession.getDefaultSession).foreach(_.stop())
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

  private def collectPipelinedExchanges(plan: SparkPlan): Seq[GpuShuffleExchangeExec] = {
    collect(plan) {
      case g: GpuShuffleExchangeExec if g.pipelined => g
    }
  }

  test("Paired membership sums share a scan without merging duplicate or missing keys") {
    val dir = Files.createTempDirectory(tmpRoot, "paired-sums")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("facts", """SELECT CAST(k AS BIGINT) k, CAST(d AS BIGINT) d,
          |CAST(v AS DECIMAL(15,2)) v FROM VALUES
          |(1, 1, 2), (1, 1, 2), (1, 2, -1), (1, 3, 5), (2, 1, 8), (2, 2, NULL),
          |(3, 1, 10), (4, 2, 11), (5, 3, 12), (NULL, 3, 9), (6, NULL, 8),
          |(7, 1, NULL), (7, 2, 6) AS t(k,d,v)""".stripMargin)
        input("keys", """SELECT CAST(d AS BIGINT) d, side FROM VALUES
          |(1,1), (1,1), (2,2), (3,1), (3,2), (3,2), (NULL,1), (NULL,2)
          |AS t(d,side)""".stripMargin)
        def query(rhs: String = "v"): DataFrame = spark.sql(
          s"""SELECT l.lk, l.lv, r.rk, r.rv FROM
             |(SELECT k AS lk, sum(v) AS lv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 1) x ON facts.d = x.d
             | GROUP BY k HAVING sum(v) IS NOT NULL) l
             |JOIN (SELECT k AS rk, sum($rhs) AS rv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 2) y ON facts.d = y.d
             | GROUP BY k) r ON l.lk = r.rk""".stripMargin)
        val original = query()
        val expected = original.collect().sortBy(_.getLong(0)).toList
        input("anchors", """SELECT * FROM VALUES (1L,2L,1),(1L,2L,2),(2L,1L,3),
          |(5L,5L,4),(NULL,1L,5) AS a(id,other_id,seq)""".stripMargin)
        def anchored(key: String, residual: String): DataFrame = spark.sql(
          s"""SELECT a.seq, l.lv, r.rv FROM anchors a
             |JOIN (SELECT k AS lk, sum(v) AS lv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 1) x ON facts.d = x.d
             | GROUP BY k HAVING sum(v) IS NOT NULL) l ON a.id = l.lk
             |JOIN (SELECT k AS rk, sum(v) AS rv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 2) y ON facts.d = y.d
             | GROUP BY k) r ON a.$key = r.rk AND $residual ORDER BY a.seq""".stripMargin)
        val anchors = Seq("id" -> "l.lv > r.rv", "id" -> "l.lv > coalesce(r.rv, 0)",
          "other_id" -> "l.lv > r.rv").map { case (key, residual) =>
          (key, residual, anchored(key, residual).collect().toList)
        }
        assert(anchors.map(_._3.map(_.getInt(0))) == Seq(Seq(1, 2), Seq(1, 2, 3), Seq(3)))
        val unmerged = anchored("id", "l.lv > r.rv").queryExecution.optimizedPlan
        val shuffle = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
        val both = JoinHint(shuffle, shuffle)
        def hinted(first: JoinHint, second: JoinHint): LogicalPlan = unmerged.transformUp {
          case j @ Join(_, _, Inner, Some(_: EqualTo), _) => j.copy(hint = first)
          case j @ Join(_, _, Inner, _, _) => j.copy(hint = second)
        }
        // Reproduce the result ID shared by two separate inlined CTE usages.
        val shared = org.apache.spark.sql.catalyst.expressions.NamedExpression.newExprId
        val reused = original.queryExecution.optimizedPlan.transformAllExpressions {
          case a: AggregateExpression if a.aggregateFunction.isInstanceOf[Sum] =>
            a.copy(resultId = shared)
        }
        assert(expected.map(_.getLong(0)) == Seq(1L, 2L, 5L))
        assert(expected(1).isNullAt(3))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, reused)
        assert(df.collect().sortBy(_.getLong(0)).toList == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
        }.size == 1, df.queryExecution.optimizedPlan)
        assert(collect(plan) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec
              if a.output.exists(_.name == "_seen_sets") => a
        }.nonEmpty, plan)
        assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        def merged(first: JoinHint, second: JoinHint): LogicalPlan =
          RapidsPipelinedExchangeUtils.applySafeSubplanMerging(hinted(first, second))
        val combined = merged(both, both)
        val surviving = combined.collect { case j: Join if j.hint == both => j }
        assert(surviving.size == 1, combined)
        assert(surviving.head.condition.get.collect { case e: EqualTo => e }.size == 1, combined)
        val hintedFrame = org.apache.spark.sql.classic.Dataset.ofRows(session, combined)
        assert(hintedFrame.collect().toList == anchors.head._3)
        val executedHint = hintedFrame.queryExecution.executedPlan
        assert(collect(executedHint) {
          case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
        }.size == 1, executedHint)
        assert(!executedHint.toString.contains("GpuCpuBridgeExpression"))
        val oneSide = JoinHint(None, shuffle)
        Seq((both, JoinHint.NONE), (JoinHint.NONE, both), (oneSide, oneSide)).foreach {
          case (first, second) =>
            val untouched = merged(first, second)
            assert(untouched.collect { case j: Join if j.joinType == Inner => j }.size == 2,
              untouched)
        }
        anchors.foreach { case (key, residual, rows) =>
          val grouped = anchored(key, residual)
          assert(grouped.collect().toList == rows)
          val executed = grouped.queryExecution.executedPlan
          val scans = collect(executed) {
            case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
          }
          assert(scans.size == (if (key == "id") 1 else 2), executed)
          assert(executed.toString.contains("_seen_sets") == (key == "id"), executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"))
        }
        // Same decimal precision and references, but a different measure.
        assert(!query("-v").queryExecution.optimizedPlan.toString.contains("_set_mask"))
        assert(!query("v + 1").queryExecution.optimizedPlan.toString.contains("_set_mask"))
        spark.conf.set("spark.sql.ansi.enabled", "true")
        assert(!query().queryExecution.optimizedPlan.toString.contains("_set_mask"))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped lookup sums preserve membership, duplicates and missing groups") {
    val dir = Files.createTempDirectory(tmpRoot, "lookup-sums")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("facts", """SELECT d, k, cast(v AS DECIMAL(7,2)) v,
          |cast(v + 1 AS DECIMAL(7,2)) w FROM VALUES
          |(1L,1L,2),(1L,1L,2),(2L,1L,3),(3L,1L,-1),(4L,2L,NULL),
          |(1L,3L,5),(2L,3L,6),(4L,4L,7),(NULL,2L,8) AS t(d,k,v)""".stripMargin)
        table("members", """SELECT * FROM VALUES (1L,1),(1L,1),(2L,2),(3L,3),
          |(4L,1),(4L,2),(4L,3),(NULL,3) AS t(id,part)""".stripMargin)
        table("labels", """SELECT * FROM VALUES (1L,'a'),(1L,'a'),(2L,'b'),
          |(3L,'c'),(4L,NULL) AS t(fk,label)""".stripMargin)
        table("anchors", """SELECT * FROM VALUES ('a',0),('a',6),('a',10),
          |('b',0) AS t(tag,bound)""".stripMargin)
        def grouped(i: Int, value: String = "v") =
          s"""(SELECT /*+ BROADCAST(m) */ label, sum($value) total FROM facts
             |LEFT SEMI JOIN (SELECT id FROM members WHERE part = $i) m ON d = id
             |JOIN labels ON k = fk GROUP BY label)""".stripMargin
        def query(last: String) = spark.sql(
          s"""SELECT a.label, b.label, c.label, a.total, b.total, c.total
             |FROM ${grouped(1)} a JOIN ${grouped(2)} b ON a.label = b.label
             |JOIN ${grouped(3, last)} c ON b.label = c.label ORDER BY a.label""".stripMargin)
        def anchored() = spark.sql(
          s"""SELECT z.bound, z.tag, a.total, b.total, c.total
             |FROM anchors z JOIN ${grouped(1)} a ON z.tag = a.label
             |JOIN ${grouped(2)} b ON a.label = b.label AND coalesce(b.total,0) >= z.bound
             |JOIN ${grouped(3)} c ON a.label = c.label AND coalesce(c.total,0) + z.bound > 0
             |ORDER BY z.bound""".stripMargin)
        val same = query("v").collect().toList
        val other = query("w").collect().toList
        val filtered = anchored().collect().toList
        assert(same.size == 2 && same != other && same.last.isNullAt(5))
        assert(same.head.getDecimal(3).intValueExact() == 8)
        assert(filtered.map(_.getInt(0)) == List(6))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        def check(frame: DataFrame, expected: List[Row], merged: Boolean): Unit = {
          assert(frame.collect().toList == expected)
          val executed = frame.queryExecution.executedPlan
          val scans = collect(executed) {
            case s: GpuFileSourceScanExec if s.output.exists(a =>
              a.name == "v" || a.name == "w") => s
          }
          assert(scans.size == (if (merged) 1 else 3), frame.queryExecution.optimizedPlan)
          assert(collect(executed) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec
                if a.output.exists(_.name == "_seen_sets") => a
          }.nonEmpty == merged, executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"))
        }
        spark.conf.set(StreamingStageGroup.Enabled, "true")
        check(query("v"), same, merged = true)
        check(anchored(), filtered, merged = true)
        check(query("w"), other, merged = false)
        spark.conf.set(StreamingStageGroup.Enabled, "false")
        check(query("v"), same, merged = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped lookup bounds require proof on the matching key and preserve duplicates") {
    val dir = Files.createTempDirectory(tmpRoot, "lookup-bounds")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.constraintPropagation.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String): LogicalPlan = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          spark.read.parquet(path).queryExecution.analyzed
        }
        val fact = input("fact", "(0),(1),(1),(2),(3),(4),(NULL) AS t(k)")
        val lookup = input("lookup", "(0,0),(1,7),(1,8),(3,6),(4,2),(NULL,1) AS d(id,v)")
        val k = fact.output.head
        val Seq(id, v) = lookup.output
        val bounds = And(GreaterThanOrEqual(k, Literal(1)), LessThanOrEqual(k, Literal(3)))
        val grouped = Aggregate(Seq(k), Seq(k), Filter(bounds, fact))
        def dim(lo: Int, hi: Int) = Project(Seq(id, v), Filter(And(IsNotNull(id),
          And(GreaterThanOrEqual(id, Literal(lo)), LessThanOrEqual(id, Literal(hi)))), lookup))
        val hint = JoinHint(None, Some(HintInfo(strategy = Some(SHUFFLE_HASH))))
        val original = Join(grouped, dim(1, 3), Inner, Some(EqualTo(k, id)), hint)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan): DataFrame =
          org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p)
        val expected = frame(original).collect().toList.sortBy(_.getInt(2))
        assert(expected == List(Row(3, 3, 6), Row(1, 1, 7), Row(1, 1, 8)))
        assert(rewrite(original) == original)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val actual = rewrite(original)
        val unbounded = Project(Seq(id, v), Filter(IsNotNull(id), lookup))
        assert(actual == original.copy(right = unbounded))
        assert(rewrite(actual) == actual)
        val residual = unbounded.copy(child = Filter(And(IsNotNull(id),
          GreaterThan(v, Literal(6))), lookup))
        Seq(original.copy(right = dim(2, 3)), original.copy(right = dim(1, 2)),
          original.copy(condition = Some(EqualTo(k, v))), original.copy(hint = JoinHint.NONE),
          original.copy(right = residual), original.copy(joinType = LeftOuter),
          original.copy(left = grouped.copy(child = fact))).foreach { p =>
          assert(rewrite(p) == p, p)
        }
        val df = frame(actual)
        assert(df.collect().toList.sortBy(_.getInt(2)) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case j: com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoinExec => j
        }.size == 1, plan)
        assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        assert(rewrite(original) == original)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Repeated lookup tuples weight a grouped decimal sum without merging distinct payloads") {
    val dir = Files.createTempDirectory(tmpRoot, "multiplicity")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, query: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(query).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("amounts", """SELECT a, b, cast(v AS DECIMAL(7,2)) price FROM VALUES
          |('A','1',4.50), ('A','1',-0.25), ('A','1',NULL), ('B','2',NULL),
          |('Z','0',9.00), (NULL,'1',3.00) AS t(a,b,v)""".stripMargin)
        input("labels", """SELECT * FROM VALUES
          |('a','1','x'), ('a','1','x'), ('A','1','x'), ('a','1','y'),
          |('b','2',NULL), ('b','2',NULL), (NULL,'1','x') AS t(c,d,label)""".stripMargin)
        def query(value: String): DataFrame = spark.sql(
          s"""SELECT label, $value FROM amounts JOIN labels
             |ON a = upper(c) AND b = d GROUP BY label""".stripMargin)
        val expected = query("sum(price)").collect().toList.sortBy(_.toString)
        assert(expected == Seq(Row(null, null), Row("x", new java.math.BigDecimal("12.75")),
          Row("y", new java.math.BigDecimal("4.25"))))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = query("sum(price)")
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val plan = df.queryExecution.executedPlan
        assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        assert(collect(plan) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec
              if a.output.exists(_.name == "_copies") => a
        }.nonEmpty, plan)
        assert(collect(plan) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec
              if a.aggregateExpressions.exists(_.references.exists(_.name == "_copies")) => a
        }.nonEmpty, plan)
        Seq("sum(distinct price)", "sum(price), count(*)", "sum(price) filter (where price > 0)",
          "try_sum(price)").foreach { value =>
          val untouched = query(value).queryExecution.sparkPlan
          assert(!untouched.toString.contains("_copies"), untouched)
        }
        spark.conf.set("spark.sql.ansi.enabled", "true")
        assert(!query("sum(price)").queryExecution.sparkPlan.toString.contains("_copies"))
        spark.conf.set("spark.sql.ansi.enabled", "false")
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        assert(!query("sum(price)").queryExecution.sparkPlan.toString.contains("_copies"))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Rollup decimal measures are computed once without changing grouping nulls") {
    val dir = Files.createTempDirectory(tmpRoot, "rollup")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("items").toString
        spark.sql(
          """SELECT a, b, c, CAST(p AS DECIMAL(7,2)) price, CAST(q AS BIGINT) qty,
            |CAST(q AS DECIMAL(33,0)) wide
            |FROM VALUES (1,2,3,2.25,3), (1,2,3,2.25,3), (1,2,NULL,-1.50,2),
            |(1,NULL,5,NULL,4), (NULL,3,2,6.00,NULL) AS t(a,b,c,p,q)""".stripMargin)
          .repartition(2).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("items")
        def query(value: String, keys: String = "a,b,c"): DataFrame =
          spark.sql(s"SELECT $keys, grouping_id() gid, $value total " +
            s"FROM items GROUP BY ROLLUP($keys)")
        val value = "sum(coalesce(price * qty, 0.00))"
        val cpu = query(value)
        val expected = cpu.collect().toList.sortBy(_.toString)
        def hiddenMask(): DataFrame = spark.sql(
          s"SELECT a, b, c, $value total FROM items GROUP BY ROLLUP(a,b,c)")
        val hidden = hiddenMask()
        val withoutMask = hidden.collect().toList.sortBy(_.toString)
        val hiddenPlan = hidden.queryExecution.optimizedPlan
        assert(expected.exists(r => r.getLong(3) == 7L && r.getDecimal(4).toString == "10.50"))
        val original = cpu.queryExecution.optimizedPlan
        val varying = original.transformUp {
          case e: Expand =>
            val idx = e.output.indexWhere(_.name == "price")
            assert(idx >= 0)
            val last = e.projections.last.updated(idx, Literal.create(null, e.output(idx).dataType))
            e.copy(projections = e.projections.init :+ last)
        }
        assert(varying.resolved && varying != original)
        val duplicate = original.transformUp {
          case e: Expand =>
            e.copy(projections = e.projections.map(p => p :+ p.head),
              output = e.output :+ e.output.head)
        }
        assert(duplicate.resolved && duplicate != original)
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p)
        assert(rewrite(original) == original)
        val untouched = Seq(query("sum(distinct price * qty)"), query("sum(price * wide)"),
          query("sum(price * qty) FILTER (WHERE qty > 0)"), query(value, "a,b"),
          query("sum(price * cast(qty as decimal(3,0)))"),
          query("sum(price * qty), count(*)")).map(_.queryExecution.optimizedPlan)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val actual = rewrite(original)
        assert(actual != original && actual.resolved && actual.output == original.output)
        assert(rewrite(actual) == actual)
        (untouched ++ Seq(varying, duplicate)).foreach(p => assert(rewrite(p) == p, p))

        // Masks with identical low bytes must not merge. Repeated masks must
        // still merge even when they occur in non-adjacent projections.
        def expanded(p: LogicalPlan): Expand = p.collectFirst { case e: Expand => e }.get
        val base = expanded(hiddenPlan)
        val mask = base.output.indexWhere(_.name == "spark_grouping_id")
        assert(mask >= 0)
        def withMasks(values: Seq[Literal]): Expand = {
          val input = hiddenPlan.transformUp {
            case e: Expand =>
              e.copy(projections = values.map(v => e.projections.head.updated(mask, v)))
          }
          val result = rewrite(input)
          assert(result.resolved && result.output == input.output)
          expanded(result)
        }
        val masks = Seq.tabulate(127)(i => Literal(i.toLong * 256))
        val atLimit = withMasks(masks :+ masks.head)
        assert(atLimit.output(mask).name == "_set_ordinal")
        val labels = atLimit.projections.map(_(mask))
        assert(labels.head == labels.last && labels.distinct.size == masks.size)
        val overLimit = withMasks(masks ++ Seq(Literal(-1L), Literal(-2L)))
        assert(overLimit.output(mask) == base.output(mask))
        val nullable = withMasks(masks.take(3) :+ Literal.create(null, LongType))
        assert(nullable.output(mask) == base.output(mask))
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        assert(rewrite(original) == original)
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        val df = query(value)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val plan = df.queryExecution.executedPlan
        assert(!plan.toString.contains("_set_ordinal"))
        val compact = hiddenMask()
        assert(compact.collect().toList.sortBy(_.toString) == withoutMask)
        val compactPlan = compact.queryExecution.executedPlan
        assert(collect(compactPlan) {
          case e: com.nvidia.spark.rapids.GpuExpandExec if e.output.exists(a =>
              a.name == "_set_ordinal" && a.dataType == org.apache.spark.sql.types.ByteType) => e
        }.size == 1, compactPlan)
        assert(!compactPlan.toString.contains("GpuCpuBridgeExpression"))
        assert(collect(plan) {
          case e: com.nvidia.spark.rapids.GpuExpandExec
              if e.child.output.exists(_.name == "_rollup_measure") => e
        }.size == 1, plan)
        assert(collect(plan) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
        }.nonEmpty, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Frequency shuffle counts all pairs without transporting a partial row count") {
    val dir = Files.createTempDirectory(tmpRoot, "frequency")
    // Leave a producer slot alongside both reducers.
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("events", """(1,7L),(1,7L),(2,7L),(1,NULL),(1,NULL),(2,8L),
          |(NULL,7L),(3,7L) AS e(k,id)""".stripMargin)
        table("labels", "(1,10),(1,10),(2,NULL),(2,NULL),(NULL,10) AS d(dk,label)")
        def query(expr: String): DataFrame = spark.sql(
          s"""SELECT /*+ BROADCAST(labels) */ id, $expr n FROM events
             |JOIN labels ON k = dk GROUP BY id,label HAVING $expr > 1""".stripMargin)
        val cases = Seq("count(*)", "count(id)", "count(*) filter (where label is null)")
        val expected = cases.map(e => query(e).collect().toList.sortBy(_.toString))
        assert(expected.head.size == 4 && expected.head.contains(Row(null, 4L)))
        table("visits", """(1,0L),(1,0L),(2,0L),(3,0L),(3,0L),(2,536870911L),
          |(2,536870912L),(1,NULL),(1,NULL),(2,-1L) AS t(k,id)""".stripMargin)
        table("days", """(1,DATE '1969-12-31'),(2,DATE '1970-01-02'),(2,DATE '1970-01-02'),
          |(3,NULL) AS t(dk,dt)""".stripMargin)
        def frequencies(predicate: String, extra: String): DataFrame = spark.sql(
          s"""SELECT /*+ BROADCAST(days) */ id AS visitor, count(*) n $extra
             |FROM visits JOIN days ON k = dk WHERE $predicate
             |GROUP BY id,dt HAVING count(*) > 1""".stripMargin)
        val bounded = "id BETWEEN 0L AND 536870911L"
        val checks = Seq((bounded, "", true), (bounded, ",dt", false),
          ("id BETWEEN 0L AND 536870912L", "", false),
          ("id <= 536870911L", "", false), (s"($bounded) OR id IS NULL", "", false))
        val answers = checks.map { case (predicate, extra, _) =>
          frequencies(predicate, extra).collect().toList.sortBy(_.toString)
        }
        assert(answers.head == List.fill(3)(Row(0L, 2L)) :+ Row(536870911L, 2L))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        checks.zip(answers).foreach { case ((predicate, extra, packed), rows) =>
          val df = frequencies(predicate, extra)
          assert(df.collect().toList.sortBy(_.toString) == rows)
          val plan = df.queryExecution.executedPlan
          val shuffles = collectPipelinedExchanges(plan)
          assert(shuffles.size == 1, plan)
          assert(shuffles.head.output.size == (if (packed) 1 else 2), plan)
          if (packed) assert(shuffles.head.output.head.dataType == IntegerType, plan)
          assert(collect(plan) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
          }.size == 1, plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
        cases.zip(expected).foreach { case (expr, rows) =>
          val df = query(expr)
          assert(df.collect().toList.sortBy(_.toString) == rows)
          val plan = df.queryExecution.executedPlan
          val counts = collect(plan) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
          }
          assert(counts.size == (if (expr == "count(*)") 1 else 2), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
          if (expr == "count(*)") {
            val shuffles = collectPipelinedExchanges(plan)
            assert(shuffles.size == 1 && shuffles.head.output.size == 2, plan)
          }
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  private def driverlessConf: SparkConf =
    baseGpuConf("local[16]")
      // Keep the chained probe within one tenant's half of the test RMM pool.
      .set("spark.rapids.sql.concurrentGpuTasks", "4")
      .set("spark.rapids.sql.batchSizeBytes", "268435456")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .set(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.cudf.sql.driverlessBroadcast.enabled", "true")
      .set(StreamingStageGroup.Enabled, "true")
      .set("spark.rapids.sql.enabled", "false")

  test("Driverless AQE broadcasts preserve probe pipelines and small dimension bounds") {
    val dir = Files.createTempDirectory(tmpRoot, "driverless-aqe")
    try {
      withCustomSession(driverlessConf) { spark =>
        val path = dir.resolve("fact").toString
        spark.range(0, 20000, 1, 4).selectExpr("id", "id % 128 AS k", "id % 19 AS grp")
          .write.parquet(path)
        def query(roundRobin: Boolean = false): DataFrame = {
          val fact = spark.read.parquet(path)
          val small = spark.range(32, 96, 1, 2).selectExpr("id AS k", "id % 7 AS w")
          // The 8.8 MB estimate exceeds the small-domain cutoff.
          val ids = spark.range(0, 1100000, 1, 4)
          val large = if (roundRobin) ids.repartition(3) else ids
          val orders = spark.range(0, 20000, 2, 4)
          fact.join(small.hint("broadcast"), "k")
            .join(large.hint("broadcast"), "id")
            .join(orders.hint("shuffle_hash"), "id")
            .groupBy("grp").sum("w")
        }
        val expected = query().collect().toList.sortBy(_.getLong(0))
        assert(expected.size == 19)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = query()
        assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
        val plan = df.queryExecution.executedPlan
        val joins = collect(plan) { case j: GpuDriverlessBroadcastHashJoinExec => j }
        assert(joins.size == 1, plan)
        val join = joins.head
        assert(join.metrics("executorBuilds").value > 0, plan)
        assert(join.fallbackBroadcast.metrics("driverlessBuildBytes").value > 8L * 1024 * 1024,
          plan)
        assert(join.fallbackBroadcast.metrics("driverlessStageFallbacks").value == 0, plan)
        val builds = join.children.collect {
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) => g
        }
        assert(builds.size == 1 && builds.head.initializedShuffleId.isDefined, plan)
        assert(!builds.head.pipelined && builds.head.streamingStageGroup.isEmpty, plan)
        assert(!RapidsPipelinedExchangeUtils.hasIndeterminateAncestor(join), plan)
        val scans = collect(plan) { case s: GpuFileSourceScanExec => s }
        assert(scans.exists(_.dataFilters.exists {
          case GreaterThanOrEqual(a: Attribute, Literal(32L, LongType)) => a.name == "k"
          case _ => false
        }), plan)
        assert(scans.exists(_.dataFilters.exists {
          case LessThanOrEqual(a: Attribute, Literal(95L, LongType)) => a.name == "k"
          case _ => false
        }), plan)
        val streams = collectPipelinedExchanges(plan)
        assert(streams.size >= 2 && streams.forall(_.gpuOutputPartitioning
          .isInstanceOf[com.nvidia.spark.rapids.shims.GpuHashPartitioning]), plan)
        val keys = streams.map(_.pipelinedReuseKey).toSet
        assert(streams.forall(_.streamingStageGroup.exists(_.keys == keys)), plan)
        assert(!keys.contains(builds.head.pipelinedReuseKey), plan)
        // A pipelined final aggregate alone would mask a blocking fact-side shuffle.
        assert(streams.exists { g =>
          g.streamingStageGroup.exists(_.upstreamDepth == 2) &&
            g.child.exists(_ eq join)
        }, plan)

        // Losing the probe group must not replace or invalidate the admitted build.
        val root = streams.minBy(_.streamingStageGroup.get.upstreamDepth)
        val lost = new PipelinedGroupLostException(root.shuffleId, "lost probe")
        val retry = StreamingStageGroupRecovery.recover(root, lost)
        assert(!StreamingStageGroupRecovery.containsGroup(retry))
        assert(retry.exists {
          case ReusedExchangeExec(_, g: GpuShuffleExchangeExec) => g eq builds.head
          case _ => false
        }, retry)

        // A round-robin build would leave the producer statically indeterminate.
        val guarded = query(roundRobin = true)
        assert(guarded.collect().toList.sortBy(_.getLong(0)) == expected)
        val safe = guarded.queryExecution.executedPlan
        assert(collect(safe) { case j: GpuDriverlessBroadcastHashJoinExec => j }.isEmpty, safe)
        assert(collectPipelinedExchanges(safe).nonEmpty, safe)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Driverless non-AQE builds isolate their own pipelined aggregate") {
    val conf = driverlessConf.set("spark.sql.adaptive.enabled", "false")
    withCustomSession(conf) { spark =>
      def query(): DataFrame = {
        val probe = spark.range(0, 20000, 1, 4).selectExpr("id % 100 AS k").groupBy("k").count()
        val build = spark.range(0, 10000, 1, 4).selectExpr("id % 50 AS k").groupBy("k").count()
        build.hint("broadcast").join(probe, "k")
      }
      val expected = query().collect().toList.sortBy(_.getLong(0))
      assert(expected.size == 50)
      spark.conf.set("spark.rapids.sql.enabled", "true")
      val df = query()
      assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
      val plan = df.queryExecution.executedPlan
      val Seq(join) = collect(plan) { case j: GpuDriverlessBroadcastHashJoinExec => j }
      val build = join.left.asInstanceOf[GpuShuffleExchangeExec]
      assert(!build.pipelined && build.streamingStageGroup.isEmpty, plan)
      val Seq(producer) = collectPipelinedExchanges(build.child)
      val Seq(probe) = collectPipelinedExchanges(join.right)
      assert(producer.pipelinedReuseKey != probe.pipelinedReuseKey)
      Seq(producer, probe).foreach { g =>
        assert(g.streamingStageGroup.exists(group =>
          group.keys == Set(g.pipelinedReuseKey) && group.upstreamDepth == 1), plan)
      }
      val lost = new PipelinedGroupLostException(probe.shuffleId, "lost probe")
      val retry = StreamingStageGroupRecovery.recover(join, lost)
      assert(retry.children.head eq build)
      assert(collectPipelinedExchanges(retry) == Seq(producer), retry)
    }
  }

  test("Completed broadcasts isolate round-robin ancestors but shuffle stages do not") {
    val conf = baseGpuConf("local[4]")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    withCustomSession(conf) { spark =>
      def query(): DataFrame = {
        val probe = spark.range(0, 50, 1, 3).selectExpr("id % 5 AS k")
        val build = spark.range(0, 7, 1, 2).repartition(3).hint("broadcast")
        probe.join(build, probe("k") === build("id")).groupBy("k").count()
      }
      val expected = query().collect().toList.sortBy(_.getLong(0))
      assert(expected.size == 5 && expected.forall(_.getLong(1) == 10L))
      spark.conf.set("spark.rapids.sql.enabled", "true")
      val df = query()
      assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
      val plan = df.queryExecution.executedPlan
      val builds = collect(plan) { case b: BroadcastQueryStageExec => b }
      assert(builds.size == 1 && builds.head.isMaterialized, plan)
      val stages = collect(builds.head) { case s: ShuffleQueryStageExec => s }
      assert(stages.size == 1 && stages.head.isMaterialized, plan)
      assert(RapidsPipelinedExchangeUtils.hasIndeterminateAncestor(stages.head), plan)
      assert(!RapidsPipelinedExchangeUtils.hasIndeterminateAncestor(builds.head), plan)
      assert(collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }.nonEmpty, plan)
      assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
    }
  }

  test("Private scalar aggregate streams one reader over independent union scans") {
    val dir = Files.createTempDirectory(tmpRoot, "scalar-union")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows AS t(v)").repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("lhs", "(1L),(1L),(7L),(9L),(NULL)")
        table("rhs", "(2L),(NULL),(10L)")
        def query(right: String): DataFrame = spark.sql(
          s"""SELECT v FROM lhs WHERE v > (SELECT sum(v) FROM (
             |SELECT v FROM lhs WHERE v < 5 UNION ALL $right))""".stripMargin)
        val scan = "SELECT v FROM rhs WHERE v < 5"
        val grouped = "SELECT min(v) AS v FROM rhs WHERE v < 5 GROUP BY v"
        val expected = query(scan).collect().toList.sortBy(_.getLong(0))
        assert(expected == List(Row(7L), Row(9L)))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        Seq(scan, grouped).foreach { input =>
          val df = query(input)
          assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
          val plan = df.queryExecution.executedPlan
          def owner(s: SparkPlan): SparkPlan = s match {
            case ReusedSubqueryExec(child) => owner(child)
            case _ => s
          }
          val subs = subqueriesAll(plan).map(owner).distinctBy(_.id)
          val readers = subs.flatMap(collectPipelinedExchanges)
            .map(_.outputPartitioning.numPartitions)
          assert(readers == (if (input == scan) Seq(1) else Nil), plan)
          assert(subs.exists(s => collect(s) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
          }.nonEmpty), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Union sums share a private exchange without collapsing branch groups") {
    val dir = Files.createTempDirectory(tmpRoot, "union-groups")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.requireAllClusterKeysForDistribution", "false")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT k, cast(v AS DECIMAL(7,2)) v FROM VALUES $rows AS t(k,v)")
            .repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("first_branch", "(1,1.0),(1,1.0),(2,NULL),(NULL,5.0)")
        input("second_branch", "(1,2.0),(2,NULL),(NULL,-1.0),(3,6.0)")
        def query(sum: String): DataFrame = spark.sql(
          s"""SELECT k, sum(total), count(*), count(total) FROM (
             |SELECT k, sum(v) total FROM first_branch GROUP BY k UNION ALL
             |SELECT k, $sum total FROM second_branch GROUP BY k)
             |GROUP BY k ORDER BY k LIMIT 10""".stripMargin)
        val expected = query("sum(v)").collect().toList
        assert(expected.map(_.getLong(2)) == List(2L, 2L, 2L, 1L))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = query("sum(v)")
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        val exchanges = collectPipelinedExchanges(plan)
        assert(exchanges.size == 1, plan)
        assert(exchanges.head.output.exists(_.name == "_source_group"), plan)
        assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        Seq("sum(distinct v)", "max(v)", "sum(-v)").foreach { other =>
          assert(!query(other).queryExecution.optimizedPlan.toString.contains("_source_group"))
        }
        spark.conf.set("spark.sql.requireAllClusterKeysForDistribution", "true")
        assert(!query("sum(v)").queryExecution.optimizedPlan.toString.contains("_source_group"))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Terminal groups use one reducer only for lookup keys and narrow small private shuffles") {
    val dir = Files.createTempDirectory(tmpRoot, "lookup-groups")
    // The uncoalesced case needs 16 readers within the 75% consumer watermark.
    val conf = baseGpuConf("local[24]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("sales", "(1,11L),(1,10L),(2,8L),(3,4L),(NULL,2L) AS f(k,amount)")
        table("labels", "(1,'a'),(1,'a'),(2,NULL),(3,'b'),(NULL,'x') AS d(dk,label)")
        def query(keys: String): DataFrame = spark.sql(
          s"""SELECT /*+ BROADCAST(labels) */ $keys, sum(amount) AS total FROM sales
             |JOIN labels ON k = dk GROUP BY $keys ORDER BY total DESC LIMIT 2""".stripMargin)
        val cases = Seq("label", "label,amount")
        val expected = cases.map(keys => query(keys).collect().toList)
        assert(expected.head == List(Row("a", 42L), Row(null, 8L)))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for {
          parts <- Seq(2, 16)
          coalesce <- Seq(true, false)
          (keys, rows) <- cases.zip(expected)
        } {
          spark.conf.set("spark.sql.shuffle.partitions", parts)
          spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", coalesce)
          val df = query(keys)
          assert(df.collect().toList == rows)
          val plan = df.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(plan).map(_.outputPartitioning.numPartitions)
          val width = if (!coalesce) parts else if (keys == "label") 1 else math.min(parts, 4)
          assert(widths == Seq(width), plan)
          assert(plan.toString.contains("GpuHashAggregate"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Rank carries one copy of a grouped sum needed again by a later window") {
    val dir = Files.createTempDirectory(tmpRoot, "window-alias")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.exchange.reuse", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("sales").toString
        spark.sql("""SELECT * FROM VALUES ('a',1,1,4L,9L),('a',1,1,4L,9L),
          |('a',1,2,NULL,2L),('a',2,1,7L,1L),(NULL,1,1,5L,NULL)
          |AS t(k,y,m,v,w)""".stripMargin).repartition(3).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("sales")
        def query(column: String) = spark.sql(
          s"""SELECT k,y,m,sum(v) total,
             |sum(sum($column)) OVER (PARTITION BY k,y) yearly,
             |rank() OVER (PARTITION BY k ORDER BY y,m) pos
             |FROM sales GROUP BY k,y,m ORDER BY k,y,m LIMIT 10""".stripMargin)
        val same = query("v").collect().toList
        val different = query("w").collect().toList
        assert(same.size == 4 && same != different && same.contains(Row("a", 1, 2, null, 8L, 2)))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for ((enabled, column) <- Seq((false, "v"), (true, "v"), (true, "w"))) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = query(column)
          assert(df.collect().toList == (if (column == "v") same else different))
          val plan = df.queryExecution.executedPlan
          val widths = collect(plan) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a.output.size
          }
          assert(widths.nonEmpty && widths.max == (if (enabled && column == "v") 4 else 5), plan)
          assert(plan.toString.contains("GpuRunningWindow"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Terminal window shares the group shuffle only for compatible distributions") {
    val dir = Files.createTempDirectory(tmpRoot, "window-groups")
    // Strict distribution needs two concurrent 16-reader stages plus producers.
    val conf = baseGpuConf("local[44]")
      .set("spark.rapids.sql.concurrentGpuTasks", "4")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("facts", "(1,2,5L),(1,2,6L),(1,3,1L),(2,2,9L),(3,2,4L) AS f(k,g,v)")
        table("labels", "(1,'a'),(2,NULL),(3,NULL) AS d(dk,label)")
        table("bins", "(2,1),(2,1),(3,NULL) AS b(bg,bucket)")
        def lookup(): DataFrame = spark.sql(
          """SELECT /*+ BROADCAST(labels,bins) */ label, bucket, sum(v) AS subtotal,
            |sum(sum(v)) OVER (PARTITION BY label) AS total
            |FROM facts JOIN labels ON k = dk JOIN bins ON g = bg
            |GROUP BY label,bucket ORDER BY label,bucket LIMIT 10""".stripMargin)
        val lookupRows = lookup().collect().toList
        assert(lookupRows == List(Row(null, 1, 26L, 26L), Row("a", null, 1L, 23L),
          Row("a", 1, 22L, 23L)))
        def query(): DataFrame = spark.sql(
          """SELECT /*+ BROADCAST(labels) */ label, g, sum(v) AS subtotal,
            |sum(sum(v)) OVER (PARTITION BY label) AS total
            |FROM facts JOIN labels ON k = dk GROUP BY label,g
            |ORDER BY label,g LIMIT 10""".stripMargin)
        val expected = query().collect().toList
        assert(expected == List(Row(null, 2, 13L, 13L), Row("a", 2, 11L, 12L),
          Row("a", 3, 1L, 12L)))
        def dimension(name: String, size: Int, columns: String*): Unit = {
          val path = dir.resolve(name).toString
          spark.range(size).selectExpr(columns: _*).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        dimension("codes", 256, "id AS ck", "id AS code")
        dimension("periods", 4096, "id AS pk", "id % 128 AS short_period",
          "id % 1024 AS long_period", "id AS full_period")
        def periods(key: String) = spark.sql(
          s"""SELECT /*+ BROADCAST(codes,periods) */ code, $key, sum(v) AS subtotal,
             |sum(sum(v)) OVER (PARTITION BY code) AS total
             |FROM facts JOIN codes ON k = ck JOIN periods ON g = pk
             |GROUP BY code,$key ORDER BY code,$key LIMIT 10""".stripMargin)
        val periodsCases = Seq("short_period" -> 4, "long_period" -> 8, "full_period" -> 16)
        val reference = periodsCases.map { case (key, _) => periods(key).collect().toList }
        assert(reference.forall(_.nonEmpty))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        spark.conf.set("spark.sql.shuffle.partitions", 16)
        for ((strict, coalesce) <- Seq((false, true), (true, true), (false, false))) {
          spark.conf.set("spark.sql.requireAllClusterKeysForDistribution", strict)
          spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", coalesce)
          val df = query()
          assert(df.collect().toList == expected)
          val plan = df.queryExecution.executedPlan
          val shuffles = collectPipelinedExchanges(plan)
          assert(shuffles.size == (if (strict || !coalesce) 2 else 1), plan)
          assert(shuffles.forall(_.outputPartitioning.numPartitions == 16), plan)
          assert(plan.toString.contains("GpuHashAggregate"), plan)
          assert(plan.toString.contains("GpuWindow"), plan)
          val bounded = lookup()
          assert(bounded.collect().toList == lookupRows)
          val executed = bounded.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(executed).map(_.outputPartitioning.numPartitions)
          assert(widths == (if (strict || !coalesce) Seq(16, 16) else Seq(4)), executed)
          assert(executed.toString.contains("GpuWindow"), executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"), executed)
        }
        spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", true)
        for (enabled <- Seq(false, true); ((key, width), rows) <- periodsCases.zip(reference)) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = periods(key)
          assert(df.collect().toList == rows)
          val plan = df.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(plan).map(_.outputPartitioning.numPartitions)
          assert(widths == Seq(if (enabled) width else 16), plan)
          assert(plan.toString.contains("GpuWindow"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Rollup keys narrow only for verified broadcast values and restore long outputs") {
    val dir = Files.createTempDirectory(tmpRoot, "rollup-keys")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("dims", """SELECT * FROM VALUES (1L, -128L, -32768L, 32768L, 'headABCtail'),
          |(2L, 127L, 32767L, -32769L, 'headZBCtail'), (3L, NULL, 128L, 1L, NULL),
          |(3L, 0L, -129L, 1L, 'headABXtail') AS d(k, small, medium, wide, code)""".stripMargin)
        table("facts", """SELECT id % 4 AS fk, 'x' AS cat, CAST(id AS DECIMAL(7,2)) p,
          |id AS qty FROM range(32)""".stripMargin)
        def query(dim: String = "dims"): DataFrame = spark.sql(
          s"""SELECT * FROM (SELECT *, rank() OVER (PARTITION BY cat ORDER BY total DESC) r
             |FROM (SELECT /*+ BROADCAST(d) */ cat, small, medium, wide, code,
             |sum(coalesce(p * qty, 0.00)) total FROM facts JOIN $dim d ON fk = k
             |GROUP BY ROLLUP(cat,small,medium,wide,code))) WHERE r <= 100""".stripMargin)
        table("mixed", """SELECT k, small, medium, wide,
          |IF(k = 2L, concat(code, 'x'), code) code FROM dims""".stripMargin)
        val cpu = query()
        val expected = cpu.collect().toList.sortBy(_.toString)
        val mixedRows = query("mixed").collect().toList.sortBy(_.toString)
        table("labels", """SELECT * FROM VALUES
          |(0L,'red','label1930'),(1L,'blue','label20517'),(2L,'red','label1930'),
          |(3L,NULL,'label20517'),(2L,'blue','label20517') AS t(k,shade,tag)""".stripMargin)
        def labels(): DataFrame = spark.sql(
          """SELECT * FROM (SELECT *, rank() OVER (PARTITION BY cat ORDER BY total DESC) r
            |FROM (SELECT /*+ BROADCAST(d) */ cat, shade, tag, k,
            |sum(coalesce(p * qty, 0.00)) total FROM facts JOIN labels d ON fk = k
            |GROUP BY ROLLUP(cat,shade,tag,k))) WHERE r <= 100""".stripMargin)
        val labelRows = labels().collect().toList.sortBy(_.toString)
        table("rank_labels", """SELECT k, shade, tag,
          |IF(k = 3L, NULL, concat(tag, cast(k AS STRING))) AS code FROM labels""".stripMargin)
        def byLabel(key: String, order: String): DataFrame = spark.sql(
          s"""SELECT * FROM (SELECT *, rank() OVER (PARTITION BY $key ORDER BY $order) r
             |FROM (SELECT /*+ BROADCAST(d) */ shade, tag, code,
             |sum(coalesce(p * qty, 0.00)) total FROM facts JOIN rank_labels d ON fk = k
             |GROUP BY ROLLUP(shade,tag,code))) WHERE r <= 2""".stripMargin)
        val partitions = Seq(("shade", "total DESC"), ("tag", "total DESC"),
          ("shade", "total DESC, shade")).map { case (key, order) =>
          val df = byLabel(key, order)
          (key, order, df.schema, df.collect().toList.sortBy(_.toString))
        }
        val dictionaries = Seq(
          ("unique_codes", "id", "id"),
          ("repeat_key", "if(id = 1299, 1L, id)", "id"),
          ("repeat_label", "id", "if(id = 2, 1L, id)"),
          ("wide_key", "if(id = 1299, 2147483648L, id)", "id"))
        def ranked(name: String) = spark.sql(
          s"""SELECT * FROM (SELECT *, rank() OVER (PARTITION BY cat ORDER BY total DESC) r
             |FROM (SELECT /*+ BROADCAST(d) */ cat, descr, small, medium,
             |sum(coalesce(p * qty, 0.00)) total FROM facts JOIN $name d ON fk = k
             |GROUP BY ROLLUP(cat,descr,small,medium))) WHERE r <= 100""".stripMargin)
        val rankedRows = dictionaries.map { case (name, key, label) =>
          table(name, s"""SELECT $key AS k, IF(id IN (0, 3), NULL,
            |concat('label', cast($label AS STRING))) AS descr,
            |id % 4 AS small, id % 5 AS medium FROM range(1300)""".stripMargin)
          val rows = ranked(name).collect().toList.sortBy(_.toString)
          assert(rows.exists(_.isNullAt(1)) && rows.exists(!_.isNullAt(1)))
          name -> rows
        }
        // Distinct strings with the same Spark hash must not share a group.
        val hashes = spark.sql("SELECT DISTINCT hash(tag) FROM labels").collect()
        assert(hashes.toList == List(Row(-436821531)))
        assert(expected.exists(r => !r.isNullAt(3) && r.getLong(3) == -32769L))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = query()
        assert(gpu.schema == cpu.schema)
        assert(gpu.collect().toList.sortBy(_.toString) == expected)
        val plan = gpu.queryExecution.executedPlan
        val expanded = collect(plan) { case e: com.nvidia.spark.rapids.GpuExpandExec => e }
        assert(expanded.size == 1, plan)
        val keys = expanded.head.output.map(a => a.name -> a.dataType).toMap
        assert(keys.get("_compact_small").contains(org.apache.spark.sql.types.ByteType), plan)
        assert(keys.get("_compact_medium").contains(org.apache.spark.sql.types.ShortType), plan)
        assert(keys.get("wide").contains(LongType), plan)
        assert(keys.get("_compact_code").contains(StringType), plan)
        assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        val mixed = query("mixed")
        assert(mixed.collect().toList.sortBy(_.toString) == mixedRows)
        val mixedPlan = mixed.queryExecution.executedPlan
        assert(!mixedPlan.toString.contains("_compact_code"), mixedPlan)
        assert(mixedPlan.toString.contains("_compact_small"), mixedPlan)
        val encoded = labels()
        assert(encoded.collect().toList.sortBy(_.toString) == labelRows)
        val encodedPlan = encoded.queryExecution.executedPlan
        assert(encodedPlan.toString.contains("_label_shade"), encodedPlan)
        assert(!encodedPlan.toString.contains("_label_tag"), encodedPlan)
        assert(encodedPlan.toString.contains("GpuWindowGroupLimit"), encodedPlan)
        assert(!encodedPlan.toString.contains("GpuCpuBridgeExpression"), encodedPlan)
        for ((key, order, schema, rows) <- partitions; enabled <- Seq(false, true)) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = byLabel(key, order)
          assert(df.schema == schema)
          assert(df.collect().toList.sortBy(_.toString) == rows)
          val executed = df.queryExecution.executedPlan
          val types = collect(executed) {
            case r: com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec
                if r.mode == org.apache.spark.sql.execution.window.Partial =>
              r.gpuPartitionSpec.map(_.dataType)
          }
          val compact = enabled && key == "shade" && order == "total DESC"
          assert(types == Seq(Seq(if (compact) IntegerType else StringType)), executed)
          val Seq(expanded) = collect(executed) {
            case e: com.nvidia.spark.rapids.GpuExpandExec => e.output.map(_.name)
          }
          assert(expanded.contains("_label_code") == (enabled && order == "total DESC"), executed)
          assert(!expanded.contains("_label_tag"), executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"), executed)
        }
        for ((name, rows) <- rankedRows; enabled <- Seq(false, true)) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = ranked(name)
          assert(df.collect().toList.sortBy(_.toString) == rows)
          val executed = df.queryExecution.executedPlan
          val useKey = enabled && name == "unique_codes"
          val expandedKeys = collect(executed) {
            case e: com.nvidia.spark.rapids.GpuExpandExec => e.output.map(_.name)
          }
          assert(expandedKeys.size == 1, executed)
          assert(expandedKeys.head.contains("_surrogate_descr") == useKey, executed)
          val joins = collect(executed) { case b: GpuBroadcastHashJoinExecBase => b }
          assert(joins.size == (if (useKey) 2 else 1), executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"), executed)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Filtered lookup precedes an inner join chain without losing duplicate keys") {
    val dir = Files.createTempDirectory(tmpRoot, "early-lookup")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1m")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String): LogicalPlan = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          spark.read.parquet(path).queryExecution.analyzed
        }
        val facts = input("facts", "(1,7,3),(1,8,3),(2,7,5),(1,NULL,3) AS t(fk,d,site)")
        val links = input("links", "(1,3),(1,3),(2,4) AS t(k,ref)")
        val names = input("names", "(3,'a'),(4,'b') AS t(id,label)")
        val days = input("days", "(7,1),(7,1),(8,0),(NULL,1) AS t(day,keep)")
        val Seq(fk, d, site) = facts.output
        val Seq(k, ref) = links.output
        val Seq(id, label) = names.output
        val Seq(day, keep) = days.output
        val first = Join(facts, links, Inner, Some(EqualTo(fk, k)), JoinHint.NONE)
        val mid = Project(Seq(d, ref), first)
        val second = Join(mid, names, Inner, Some(EqualTo(ref, id)), JoinHint.NONE)
        val cols = Project(Seq(label, d), second)
        val lookup = Project(Seq(day), Filter(EqualTo(keep, Literal(1)), days))
        val original = Join(cols, lookup, Inner, Some(EqualTo(d, day)), JoinHint.NONE)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        def optimize(p: LogicalPlan) = RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p)
        val expected = frame(original).collect().toList.sortBy(_.toString)
        assert(expected == List.fill(4)(Row("a", 7, 7)) ++ List.fill(2)(Row("b", 7, 7)))
        val pair = Join(links, facts, Inner,
          Some(And(EqualTo(k, fk), EqualTo(ref, site))), JoinHint.NONE)
        val selected = Project(Seq(day), Filter(In(keep, Seq(Literal(1), Literal(2))), days))
        val composite = original.copy(left = Project(Seq(d, k), pair), right = selected)
        val pairRows = frame(composite).collect().toList
        assert(pairRows == List.fill(4)(Row(7, 1, 7)))
        assert(optimize(original) == original)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val result = optimize(original)
        assert(result.resolved && result.output == original.output)
        assert(result.exists(_ == original.copy(left = facts)), result)
        assert(optimize(result) == result)
        val df = frame(result)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val executed = df.queryExecution.executedPlan
        assert(collect(executed) { case j: GpuBroadcastHashJoinExecBase => j }.nonEmpty, executed)
        assert(!executed.toString.contains("GpuCpuBridgeExpression"), executed)
        val pushed = optimize(composite)
        assert(pushed.resolved && pushed.output == composite.output)
        val earlyPair = pair.copy(right = composite.copy(left = facts))
        assert(pushed.exists(_ == earlyPair), pushed)
        val paired = frame(pushed)
        assert(paired.collect().toList == pairRows)
        assert(collect(paired.queryExecution.executedPlan) {
          case j: GpuBroadcastHashJoinExecBase => j
        }.nonEmpty)
        val residual = composite.copy(left = pair.copy(condition =
          Some(And(EqualTo(k, fk), GreaterThan(ref, site)))))
        assert(optimize(residual) == residual)
        val outer = original.copy(left = cols.copy(child = second.copy(joinType = LeftOuter)))
        assert(optimize(outer) == outer)
        val late = original.copy(condition = Some(EqualTo(ref, day)), left = second)
        assert(optimize(late) == late)
        val limited = original.copy(left = LocalLimit(Literal(1), cols))
        assert(optimize(limited) == limited)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        assert(optimize(original) == original)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Composite bridge key constrains fact pairs without dropping duplicate matches") {
    val dir = Files.createTempDirectory(tmpRoot, "bridge")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1m")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String) = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(2).write.parquet(path)
          spark.read.parquet(path).queryExecution.analyzed
        }
        val sales = input("sales", "(1,2,5), (1,3,1), (2,4,4), (3,2,8) AS s(i,d,q)")
        val days = input("days",
          "(2,7,1), (2,7,1), (3,8,1), (4,7,0), (5,NULL,1) AS t(day,w,flag)")
        val stock = input("stock",
          "(1,6,2), (1,8,3), (1,9,1), (1,NULL,1), (2,6,2), (3,7,1) AS r(k,x,n)")
        val dates = input("dates",
          "(6,7), (6,7), (7,7), (8,8), (9,9), (NULL,7) AS b(when_id,week)")
        val Seq(i, d, q) = sales.output
        val Seq(day, w, flag) = days.output
        val Seq(k, x, n) = stock.output
        val Seq(id, week) = dates.output
        val domain = Project(Seq(day, w), Filter(EqualTo(flag, Literal(1)), days))
        val dim = Project(Seq(id, week), Filter(IsNotNull(id), dates))
        val pair = And(EqualTo(i, k), GreaterThan(q, n))
        val facts = Join(sales, stock, Inner, Some(pair), JoinHint.NONE)
        val lookup = Join(Project(Seq(i, d, x), facts), domain, Inner,
          Some(EqualTo(d, day)), JoinHint.NONE)
        val probe = Project(Seq(i, x, w), lookup)
        val same = EqualTo(w, week)
        val bridge = Join(probe, dim, Inner, Some(And(EqualTo(id, x), same)), JoinHint.NONE)
        val original = Project(Seq(i, x), bridge)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan): DataFrame =
          org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        val expected = frame(original).collect().toList.sortBy(_.toString)
        assert(expected == List.fill(4)(Row(1, 6)) ++ List.fill(2)(Row(3, 7)))
        def optimize(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p)
        assert(optimize(original) == original)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val eligible = Join(dim, domain, LeftSemi, Some(same), JoinHint.NONE)
        val translated = Join(stock, eligible, Inner, Some(EqualTo(x, id)), JoinHint.NONE)
        val joined = facts.copy(left = lookup.copy(left = sales),
          right = Project(stock.output :+ week, translated),
          condition = Some(And(pair, same)))
        val rewritten = original.copy(child = probe.copy(child = Project(lookup.output, joined)))
        val actual = optimize(original)
        assert(actual == rewritten)
        assert(optimize(actual) == actual)
        val df = frame(actual)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case j: org.apache.spark.sql.rapids.execution.GpuHashJoin
              if j.leftKeys.size == 2 => j
        }.nonEmpty, plan)
        def replaceLookup(j: Join) =
          original.copy(child = bridge.copy(left = probe.copy(child = j)))
        def replaceFacts(j: Join) = replaceLookup(lookup.copy(left = Project(Seq(i, d, x), j)))
        def unchanged(p: LogicalPlan): Unit = {
          assert(p.resolved)
          assert(optimize(p) == p)
        }
        unchanged(replaceFacts(facts.copy(joinType = LeftOuter)))
        // The lookup sees only i, d, x. Moving it below that projection must
        // not expose two attributes with the same expression ID at the join.
        val shadow = Alias(n, "shadow")(exprId = w.exprId)
        val hidden = replaceFacts(facts.copy(right = Project(stock.output :+ shadow, stock)))
        assert(hidden.resolved)
        assert(optimize(hidden).resolved)
        unchanged(hidden)
        unchanged(replaceLookup(lookup.copy(joinType = LeftOuter)))
        unchanged(replaceLookup(lookup.copy(right = LocalLimit(Literal(1), domain))))
        unchanged(replaceFacts(facts.copy(condition = Some(And(EqualTo(i, k),
          GreaterThan(org.apache.spark.sql.catalyst.expressions.Add(q, Literal(1)), n))))))
        unchanged(replaceLookup(lookup.copy(right = Project(Seq(day, w),
          Filter(IsNotNull(day), days)))))
        unchanged(original.copy(child = bridge.copy(joinType = LeftOuter)))
        unchanged(original.copy(projectList = Seq(i, week)))
        unchanged(original.copy(child = bridge.copy(condition =
          Some(And(EqualNullSafe(id, x), same)))))
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        unchanged(original)
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        unchanged(original)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A dense broadcast filter preserves inner join multiplicity and semi membership") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-range")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._

        val probePath = dir.resolve("probe").toString
        spark.range(-2, 70).write.parquet(probePath)
        val probe = spark.read.parquet(probePath)
        val dense = (0L until 64L).toList
        def check(name: String, joinType: String, gap: Boolean, elided: Boolean,
            duplicate: Boolean = true): Unit = {
          val path = dir.resolve(name).toString
          val values = spark.range(if (duplicate) 65 else 64).selectExpr("id % 64 AS k")
          val data = if (gap) values.filter($"k" =!= 7L) else values
          data.write.parquet(path)
          val build = spark.read.parquet(path).hint("broadcast")
          val df = probe.join(build, $"id" === $"k", joinType).select("id")
          val keys = (if (duplicate) 0L :: dense else dense).filterNot(k => gap && k == 7L)
          val expected = if (joinType == "left_semi") keys.distinct else keys
          assert(df.collect().map(_.getLong(0)).sorted.toList == expected.sorted)
          val plan = df.queryExecution.executedPlan
          val joins = collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }
          assert(joins.isEmpty == elided, s"$name:\n$plan")
          assert(collect(plan) { case f: com.nvidia.spark.rapids.GpuFilterExec => f }.nonEmpty)
        }
        check("duplicate", "inner", gap = false, elided = false)
        check("semi", "left_semi", gap = false, elided = true)
        check("gap", "left_semi", gap = true, elided = false)
        check("unique", "inner", gap = false, elided = true, duplicate = false)
        check("missing", "inner", gap = true, elided = false, duplicate = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A two-range broadcast label requires every assignment and unique dense keys") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-labels")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("probe").toString
        spark.range(-40, 40).selectExpr("if(id = 36, null, id) AS probe").write.parquet(path)
        val labels = "if(k <= -7, 27, -4)"
        def check(name: String, value: String, elide: Boolean, size: Int = 64,
            condition: String = "true", residual: String = ""): Unit = {
          val build = dir.resolve(name).toString
          spark.range(size).selectExpr("31 - (id % 64) AS k").filter(condition)
            .selectExpr("k", s"$value AS label").repartition(2).write.parquet(build)
          def query(): DataFrame = spark.sql(
            s"""SELECT /*+ BROADCAST(b) */ p.probe, b.k, b.label
               |FROM parquet.`$path` p JOIN parquet.`$build` b
               |ON p.probe = b.k $residual""".stripMargin)
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = query().collect().toList.sortBy(_.getLong(0))
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val df = query()
          assert(df.collect().toList.sortBy(_.getLong(0)) == expected, name)
          val plan = df.queryExecution.executedPlan
          val joins = collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }
          assert(joins.isEmpty == elide, s"$name:\n$plan")
          assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        }
        check("split", labels, elide = true)
        check("duplicate", labels, elide = false, size = 65)
        check("gap", labels, elide = false, condition = "k <> 3")
        check("outlier", s"if(k = 4, 27, $labels)", elide = false)
        check("missing", s"if(k = 4, null, $labels)", elide = false)
        check("residual", labels, elide = false, residual = "AND p.probe < b.label")
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A dense broadcast filter cannot replace build columns or a residual condition") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-payload")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val probe = dir.resolve("probe").toString
        val build = dir.resolve("build").toString
        spark.range(130).selectExpr("id", "id % 65 AS probe_key").write.parquet(probe)
        spark.range(64).selectExpr("id AS k", "id + 1 AS payload").write.parquet(build)
        def check(columns: String, residual: String): Unit = {
          def query(): DataFrame = spark.sql(
            s"""SELECT /*+ BROADCAST(b) */ $columns
               |FROM parquet.`$probe` p JOIN parquet.`$build` b
               |ON p.probe_key = b.k $residual""".stripMargin)
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = try {
            query().collect().toList.sortBy(_.getLong(0))
          } finally {
            spark.conf.set("spark.rapids.sql.enabled", "true")
          }
          val actual = query()
          assert(actual.collect().toList.sortBy(_.getLong(0)) == expected)
          val plan = actual.queryExecution.executedPlan
          assert(collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }.nonEmpty, plan)
        }
        check("p.id, b.payload", "")
        check("p.id", "AND p.id < b.payload")
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A broadcast key filter cannot remove rows before a window ranks them") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-window")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._
        val path = dir.resolve("probe").toString
        spark.range(128).write.parquet(path)
        // Keep the scan and window in one AQE stage so a misplaced filter reaches the scan.
        val ranked = spark.read.parquet(path).coalesce(1).selectExpr("id",
          "row_number() over (partition by id % 2 order by id) AS rn")
        val build = spark.range(32, 96).toDF("k").hint("broadcast")
        val df = ranked.join(build, $"id" === $"k", "left_semi")
        val rows = df.collect().sortBy(_.getLong(0))
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }.nonEmpty, plan)
        assert(rows.toList == (32L until 96L).map(id => Row(id, (id / 2 + 1).toInt)).toList)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A broadcast key filter must not renumber a nondeterministic projection") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-projection")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.files.minPartitionNum", "1")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._
        val path = dir.resolve("probe").toString
        spark.range(0, 128, 1, 1).write.parquet(path)
        val probe = spark.read.parquet(path).sortWithinPartitions("id")
          .selectExpr("id", "monotonically_increasing_id() AS pos")
        val build = spark.range(32, 96).toDF("k").hint("broadcast")
        val df = probe.join(build, $"id" === $"k", "left_semi")
        val rows = df.collect().sortBy(_.getLong(0))
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }.nonEmpty, plan)
        assert(rows.toList == (32L until 96L).map(id => Row(id, id)).toList)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Late membership on a composite join key filters only the matching probe") {
    val dir = Files.createTempDirectory(tmpRoot, "early-membership")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1m")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String): DataFrame = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(2).write.parquet(path)
          spark.read.parquet(path)
        }
        val probe = input("probe", "(1,1), (1,1), (2,1), (NULL,1), (1,3) AS t(id,i)")
        val build = input("build", "(1,1,5), (1,1,6), (2,1,7), (NULL,1,9) AS t(k,j,v)")
        // Leave a gap so the dense-domain shortcut cannot remove the semi join.
        val dim = input("dim", "(1), (1), (3), (NULL) AS t(d)")
        val expected = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j")).select("id", "v")
          .join(dim, probe("id") === dim("d"), "left_semi").collect().toList.sortBy(_.toString)
        assert(expected == List(Row(1, 5), Row(1, 5), Row(1, 6), Row(1, 6)))
        val left = probe.queryExecution.analyzed
        val right = build.queryExecution.analyzed
        val keys = dim.queryExecution.analyzed
        val Seq(id, item) = left.output
        val Seq(k, other, value) = right.output
        val pair = And(EqualTo(id, k), EqualTo(item, other))
        val join = Join(left, right, Inner, Some(pair), JoinHint.NONE)
        val project = Project(Seq(id, value), join)
        val semi = Join(project, keys, LeftSemi,
          Some(EqualTo(id, keys.output.head)), JoinHint.NONE)
        val strategy = new StrategyRules
        assert(strategy(semi).isEmpty)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val Seq(PlanLater(filtered)) = strategy(semi)
        assert(filtered == project.copy(child = join.copy(left = semi.copy(left = left))))
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, filtered)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftSemi => j
        }.nonEmpty, plan)
        assert(strategy(semi.copy(condition = Some(EqualTo(value, keys.output.head)))).isEmpty)
        assert(strategy(semi.copy(left = project.copy(child = join.copy(joinType = LeftOuter))))
          .isEmpty)
        assert(strategy(semi.copy(left = project.copy(child = join.copy(
          condition = Some(And(EqualTo(id, k), GreaterThan(item, other))))))).isEmpty)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        assert(strategy(semi).isEmpty)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Filter unmatched probe rows before shuffling on the outer join keys") {
    val dir = Files.createTempDirectory(tmpRoot, "unmatched")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1m")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, rows: String): DataFrame = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(2).write.parquet(path)
          spark.read.parquet(path)
        }
        val probe = input("probe",
          "(1,1,7), (2,1,7), (2,1,7), (2,2,8), (3,1,9), (NULL,1,7) AS t(id,i,d)")
        val build = input("build", "(1,1), (1,1), (2,2), (NULL,1) AS t(k,j)")
        val dim = input("dim", "(7), (7), (8), (NULL) AS t(day)")
        val expected = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j"), "left_outer").where("k IS NULL")
          .select("id", "d").join(dim, probe("d") === dim("day"), "left_semi")
          .collect().toList.sortBy(_.toString)
        assert(expected == List(Row(2, 7), Row(2, 7), Row(null, 7)))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val left = probe.queryExecution.analyzed
        val right = build.queryExecution.analyzed
        val dates = dim.queryExecution.analyzed
        val Seq(id, item, date) = left.output
        val Seq(key, other) = right.output
        val outer = Join(left, right, LeftOuter,
          Some(And(EqualTo(id, key), EqualTo(item, other))), JoinHint.NONE)
        val project = Project(Seq(id, date), Filter(IsNull(key), outer))
        val semi = Join(project, dates, LeftSemi,
          Some(EqualTo(date, dates.output.head)), JoinHint.NONE)
        val rewritten = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(semi)
        assert(rewritten.output == semi.output)
        assert(rewritten.collect { case j: Join => j.joinType } == Seq(LeftOuter, LeftSemi))
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(rewritten) == rewritten)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, rewritten)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftOuter => j
        }.nonEmpty, plan)
        Seq(outer.copy(condition = Some(EqualNullSafe(id, key))),
          outer.copy(condition = Some(EqualTo(item, other)))).foreach { unsafe =>
          val keep = semi.copy(left = project.copy(child = Filter(IsNull(key), unsafe)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(keep) == keep)
        }
        val withBuild = project.copy(projectList = Seq(id, date, other))
        val buildKey = semi.copy(left = withBuild,
          condition = Some(EqualTo(other, dates.output.head)))
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(buildKey) == buildKey)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(semi) == semi)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Sparse broadcast ranges use existing probe statistics without proving membership") {
    val dir = Files.createTempDirectory(tmpRoot, "sparse-broadcast")
    val conf = baseGpuConf("local[4]")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.cbo.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("probe").toString
        val build = dir.resolve("keys").toString
        spark.range(0, 72, 1, 9).write.parquet(path)
        spark.range(56).filter("id <> 7").toDF("k").write.parquet(build)
        val rel = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
          case lr: LogicalRelation => lr
        }.get
        val fs = rel.relation.asInstanceOf[HadoopFsRelation]
        // Eight sampled files cover 0..63, but the logical statistics cover 0..71.
        // The broadcast spans 56 keys, crossing the 85% selectivity threshold.
        val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
          override def inputFiles: Array[String] = super.inputFiles.sorted
        }
        val ordered = fs.copy(location = index)(fs.sparkSession)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def query() = {
          val probe = org.apache.spark.sql.classic.Dataset.ofRows(session,
            rel.copy(relation = ordered))
          val keys = spark.read.parquet(build).hint("broadcast")
          probe.join(keys, probe("id") === keys("k"), "left_semi")
        }
        val expected = query().collect().map(_.getLong(0)).sorted.toList
        assert(expected == (0L until 56L).filterNot(_ == 7L).toList)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for ((enabled, cbo) <- Seq((true, true), (false, true), (true, false))) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          spark.conf.set("spark.sql.cbo.enabled", cbo)
          val df = query()
          assert(df.collect().map(_.getLong(0)).sorted.toList == expected)
          val plan = df.queryExecution.executedPlan
          val Seq(scan) = collect(plan) {
            case s: GpuFileSourceScanExec if s.output.exists(_.name == "id") => s
          }
          val pushed = scan.dataFilters.exists(_.exists {
            case LessThanOrEqual(_, Literal(55L, LongType)) => true
            case _ => false
          })
          assert(pushed == (enabled && cbo), plan)
          assert(collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftSemi => j
          }.nonEmpty, plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("An unsampled Parquet file can contain an unmatched fact key") {
    val dir = Files.createTempDirectory(tmpRoot, "sampled-bounds")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("keys").toString
        spark.range(0, 33, 1, 33).write.parquet(path)
        val rel = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
          case lr: LogicalRelation => lr
        }.get
        val fs = rel.relation.asInstanceOf[HadoopFsRelation]
        // Fix the file order so the 32-file sample misses the final partition.
        val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
          override def inputFiles: Array[String] = super.inputFiles.sorted
        }
        val ordered = fs.copy(location = index)(fs.sparkSession)
        val fact = rel.copy(relation = ordered)
        val key = fact.output.head
        assert(ParquetFooterStatsRule.lookupLongBounds(ordered, key.name).contains((0L, 31L)))
        val domain = ParquetFooterStatsRule.makeMinimalFkFilter(fact, key, 0L, 31L)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, Filter(domain, fact))
        assert(df.collect().map(_.getLong(0)).sorted.toList == (0L to 31L).toList)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Large adaptive builds stay shuffled unless a composite scan benefits") {
    val dir = Files.createTempDirectory(tmpRoot, "adaptive-build")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "false")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("probe", "SELECT id, id % 2 AS part FROM range(262144)")
        table("dim", "SELECT id % 64 AS k, id % 3 AS p FROM range(128)")
        def query(extra: String) = spark.sql(
          s"SELECT id, p FROM probe JOIN dim ON id = k $extra ORDER BY id, p")
        val cases = Seq("", "AND part = p").map(e => e -> query(e).collect().toList)
        assert(cases.head._2.size == 128 && cases.last._2.size < 128)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val build = spark.table("dim").repartition(2)
        assert(build.collect().length == 128)
        val Seq(stage) = collect(build.queryExecution.executedPlan) {
          case s: ShuffleQueryStageExec => s
        }
        val right = LogicalQueryStage(build.queryExecution.optimizedPlan, stage)
        val left = spark.table("probe").queryExecution.optimizedPlan
        val bytes = right.stats.sizeInBytes.toLong
        assert(right.stats.isRuntime && bytes > 0 && left.stats.sizeInBytes > 64 * bytes)
        spark.conf.set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", bytes.toString)
        val threshold = "spark.sql.adaptive.autoBroadcastJoinThreshold"
        spark.conf.set(threshold, bytes.toString)
        val first = EqualTo(left.output.head, right.output.head)
        val both = And(first, EqualTo(left.output.last, right.output.last))
        val rapids = new RapidsConf(spark.sparkContext.conf)
        def planned(j: Join) = PipelinedShuffleShims.localGroups(j, rapids, PlanLater(_))
        val single = Join(left, right, Inner, Some(first), JoinHint.NONE)
        spark.conf.set(StreamingStageGroup.Enabled, "true")
        val keep = Some(HintInfo(strategy = Some(NO_BROADCAST_HASH)))
        assert(planned(single).contains(PlanLater(single.copy(hint = JoinHint(None, keep)))))
        assert(planned(single.copy(condition = Some(both))).isEmpty)
        assert(planned(single.copy(hint = JoinHint(None, keep))).isEmpty)
        for ((extra, expected) <- cases) {
          val df = query(extra)
          assert(df.collect().toList == expected)
          val plan = df.queryExecution.executedPlan
          assert(collect(plan) { case s: GpuFileSourceScanExec => s }.size == 2, plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        }
        spark.conf.set(threshold, (bytes - 1).toString)
        assert(planned(single).isEmpty)
        spark.conf.set(threshold, bytes.toString)
        spark.conf.set(StreamingStageGroup.Enabled, "false")
        assert(planned(single).isEmpty)

        // Materialize real hash shuffles before asking AQE to reconsider the join.
        spark.conf.set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "false")
        def keyed(input: DataFrame, key: String, n: Int): LogicalQueryStage = {
          val df = input.repartition(n, input(key))
          assert(df.collect().length == 128)
          val Seq(stage) = collect(df.queryExecution.executedPlan) {
            case s: ShuffleQueryStageExec => s
          }
          assert(stage.outputPartitioning.numPartitions == n, stage)
          val result = LogicalQueryStage(df.queryExecution.optimizedPlan, stage)
          assert(result.stats.isRuntime && result.stats.sizeInBytes > 0)
          result
        }
        val smallProbe = spark.table("probe").where("id < 128")
        val probe = keyed(smallProbe, "id", 2)
        val dim = keyed(spark.table("dim"), "k", 2)
        val otherWidth = keyed(smallProbe, "id", 3)
        spark.conf.set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
        val twoCopies = dim.stats.sizeInBytes.toLong * 2
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", twoCopies.toString)
        spark.conf.set(threshold, (twoCopies - 1).toString)
        val eq = EqualTo(probe.output.head, dim.output.head)
        val aligned = Join(probe, dim, Inner, Some(eq), JoinHint.NONE)
        def keepsRight(j: Join): Boolean = planned(j).exists {
          case PlanLater(join: Join) => join.hint.rightHint == keep
          case _ => false
        }
        assert(!keepsRight(aligned))
        spark.conf.set(StreamingStageGroup.Enabled, "true")
        assert(keepsRight(aligned))
        assert(keepsRight(aligned.copy(condition = Some(EqualTo(eq.right, eq.left)))))
        assert(!keepsRight(aligned.copy(condition = Some(EqualTo(eq.left, dim.output.last)))))
        assert(!keepsRight(Join(otherWidth, dim, Inner,
          Some(EqualTo(otherWidth.output.head, dim.output.head)), JoinHint.NONE)))
        spark.conf.set(threshold, twoCopies.toString)
        assert(!keepsRight(aligned))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A composite shuffle defers broadcast strings and restores duplicate matches once") {
    val dir = Files.createTempDirectory(tmpRoot, "deferred-strings")
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "8k")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.shuffle.partitions", "2")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("dim", """SELECT * FROM VALUES (0L,'a','x'),(0L,'a','x'),
          |(2L,'b',NULL),(NULL,'z','y') AS d(k,label,descr)""".stripMargin)
        table("fact", """SELECT id, id % 7 AS part, nullif(id % 4, 3L) AS fk
          |FROM range(8192)""".stripMargin)
        table("peer", """SELECT id % 8192 AS pk, (id % 8192) % 7 AS p
          |FROM range(16384)""".stripMargin)
        def query() = spark.sql(
          """SELECT id, label, descr FROM fact JOIN dim ON fk = k
            |JOIN peer ON id = pk AND part = p""".stripMargin)
        val expected = query().collect().toList.sortBy(_.getLong(0))
        assert(expected.size == 12288 && expected.count(_.isNullAt(2)) == 4096)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for ((enabled, reuse) <- Seq((false, true), (true, false), (true, true))) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          spark.conf.set("spark.sql.exchange.reuse", reuse)
          val df = query()
          assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
          val plan = df.queryExecution.executedPlan
          val shuffles = collect(plan) { case g: GpuShuffleExchangeExec => g }
          assert(shuffles.nonEmpty, plan)
          val deferred = enabled && reuse
          assert(shuffles.exists(_.output.exists(_.dataType == StringType)) == !deferred, plan)
          val joins = collect(plan) { case b: GpuBroadcastHashJoinExecBase => b }
          assert(joins.size == (if (deferred) 2 else 1), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A grouped bridge defers wide columns without losing duplicate matches") {
    val dir = Files.createTempDirectory(tmpRoot, "grouped-bridge")
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.shuffle.partitions", "2")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("payload", "(1,'a',2,3,4),(1,'b',5,6,7),(2,NULL,8,9,0) AS d(k,a,b,c,d)")
        table("links", "(1,7),(1,7),(2,8),(NULL,7),(2,9) AS t(fk,ref)")
        table("items", "(7,3),(7,5),(8,NULL),(NULL,1) AS f(id,v)")
        def query() = spark.sql(
          """SELECT k,a,b,c,d,total FROM payload JOIN links ON k = fk
            |JOIN (SELECT id, sum(v) total FROM items GROUP BY id) ON ref = id""".stripMargin)
        val expected = query().collect().toList.sortBy(_.toString)
        assert(expected.size == 5 && expected.count(_.isNullAt(5)) == 1)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for (enabled <- Seq(false, true)) {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = query()
          assert(df.collect().toList.sortBy(_.toString) == expected)
          val plan = df.queryExecution.executedPlan
          val widths = collect(plan) { case g: GpuShuffleExchangeExec => g.output.size }
          assert(widths.nonEmpty && widths.contains(5), plan)
          assert(widths.exists(_ > 5) == !enabled, plan)
          assert(plan.toString.contains("GpuHashAggregate"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A selective join precedes a wide dimension projected to a single key") {
    val dir = Files.createTempDirectory(tmpRoot, "early-dimension")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def path(name: String): String = dir.resolve(name).toString
        def scan(name: String, bytes: Long): LogicalRelation = {
          val lr = spark.read.parquet(path(name)).queryExecution.analyzed.collectFirst {
            case rel: LogicalRelation => rel
          }.get
          val fs = lr.relation.asInstanceOf[HadoopFsRelation]
          // Exercise the planner's size thresholds without a multi-GiB test dataset.
          val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
            override def sizeInBytes: Long = bytes
          }
          lr.copy(relation = fs.copy(location = index)(fs.sparkSession))
        }
        spark.range(200).selectExpr("id % 11 AS fk", "id % 5 AS day", "id AS v")
          .write.parquet(path("fact"))
        spark.range(5).selectExpr("id AS d").write.parquet(path("dates"))
        def check(name: String, duplicate: Boolean): Unit = {
          spark.range(if (duplicate) 9 else 8).selectExpr("id % 8 AS k", "id AS payload")
            .write.parquet(path(name))
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = try {
            spark.sql(
              s"""SELECT k, sum(v) FROM parquet.`${path("fact")}` f
                 |JOIN parquet.`${path(name)}` c ON fk = k
                 |JOIN parquet.`${path("dates")}` t ON day = d
                 |WHERE d > 1 GROUP BY k""".stripMargin).collect().toList.sortBy(_.getLong(0))
          } finally {
            spark.conf.set("spark.rapids.sql.enabled", "true")
          }
          val fact = scan("fact", 3L << 30)
          val dim = scan(name, 512L << 20)
          val dates = scan("dates", 1L << 20)
          val Seq(fk, day, value) = fact.output
          val key = dim.output.head
          val date = dates.output.head
          val byKey = Join(fact, Project(Seq(key), dim), Inner, Some(EqualTo(fk, key)),
            JoinHint.NONE)
          val byDate = Join(byKey, Filter(GreaterThan(date, Literal(1L)), dates), Inner,
            Some(EqualTo(day, date)), JoinHint.NONE)
          val original = Aggregate(Seq(key), Seq(key, Alias(Sum(value).toAggregateExpression(),
            "total")()), Project(Seq(key, value), byDate))
          val plan = PushSelectiveDimJoinBelowFactJoinRule(original)
          assert(plan.collect { case j: Join => j }.size == (if (duplicate) 2 else 1), plan)
          val df = org.apache.spark.sql.classic.Dataset.ofRows(session, plan)
          assert(df.collect().toList.sortBy(_.getLong(0)) == expected)
          val executed = df.queryExecution.executedPlan
          assert(collect(executed) { case a: GpuFileSourceScanExec => a }.nonEmpty, executed)
        }
        check("unique", duplicate = false)
        check("duplicate", duplicate = true)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Local membership probes preserve duplicate build keys and ordinary counts") {
    val dir = Files.createTempDirectory(tmpRoot, "membership-probes")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("data").toString
        spark.sql("""SELECT * FROM VALUES (0, 1), (0, 1), (0, 2), (0, NULL), (1, 1),
          |(1, 3), (2, 1), (2, 1), (2, NULL), (11, 1), (12, 1), (13, 2)
          |AS t(src, k)""".stripMargin).repartition(2).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("probe_rows")
        val branches = (0 to 2).map { n =>
          s"""SELECT /*+ BROADCAST(d) */ d.src AS grp, ${1 << n} AS bit
             |FROM probe_rows f JOIN probe_rows d ON f.k = d.k
             |WHERE f.src = $n AND d.src >= 10""".stripMargin
        }.mkString(" UNION ALL ")
        def query(fn: String): DataFrame =
          spark.sql(s"SELECT grp, $fn(bit) FROM ($branches) GROUP BY grp ORDER BY grp")
        val expected = query("bit_or").collect().toList
        val counts = query("count").collect().toList
        // COUNT of a non-null column can become COUNT(1). SUM still consumes
        // the union attribute, but cannot discard duplicate probe rows.
        val sums = query("sum").collect().toList
        assert(expected == List(Row(11, 7), Row(12, 7), Row(13, 1)))
        assert(counts == List(Row(11, 5L), Row(12, 5L), Row(13, 1L)))
        assert(sums == List(Row(11, 12L), Row(12, 12L), Row(13, 1L)))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        def check(fn: String, rows: List[Row], locals: Int): Unit = {
          val df = query(fn)
          assert(df.collect().toList == rows)
          val plan = df.queryExecution.executedPlan
          val probes = collect(plan) { case a: com.nvidia.spark.rapids.GpuHashAggregateExec
            if a.aggregateExpressions.isEmpty && a.groupingExpressions.size == 1 => a }
          assert(probes.size == locals, plan)
        }
        check("bit_or", expected, 3)
        check("count", counts, 0)
        check("sum", sums, 0)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped intersection keeps common nulls and ignores duplicate input rows") {
    val dir = Files.createTempDirectory(tmpRoot, "grouped-intersection")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("keys").toString
        def input(n: Int): DataFrame =
          spark.read.parquet(path).where(s"src = $n").select("a", "b")
        def common(): DataFrame = input(0).intersect(input(1)).intersect(input(2))
        spark.conf.set("spark.rapids.sql.enabled", "false")
        val expected = try {
          spark.sql(
            """SELECT * FROM VALUES
              |(0,1,2), (1,1,2), (2,1,2), (2,1,2),
              |(0,NULL,3), (1,NULL,3), (2,NULL,3),
              |(0,4,5), (0,4,5), (0,4,5), (1,4,5),
              |(0,NULL,6), (2,NULL,6), (1,7,8), (2,7,8) AS t(src,a,b)""".stripMargin)
            .repartition(2).write.parquet(path)
          common().collect().toList.sortBy(_.getInt(1))
        } finally {
          spark.conf.set("spark.rapids.sql.enabled", "true")
        }
        assert(expected == List(Row(1, 2), Row(null, 3)))
        val original = common().queryExecution.analyzed
        val grouped = RapidsPipelinedExchangeUtils.groupSharedIntersections(original)
        assert(grouped != original && grouped.output == original.output)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, grouped)
        assert(df.collect().toList.sortBy(_.getInt(1)) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case a: com.nvidia.spark.rapids.GpuHashAggregateExec
          if a.aggregateExpressions.exists(_.aggregateFunction.isInstanceOf[
            org.apache.spark.sql.rapids.aggregate.GpuBitOrAgg]) => a }.nonEmpty, plan)
        val two = input(0).intersect(input(1))
        val mixed = input(2).selectExpr("coalesce(a, 0) AS a", "b")
        def strings(n: Int): DataFrame = input(n).selectExpr("cast(a as string) AS a")
        Seq(two, two.intersectAll(input(2)), two.intersect(mixed),
          input(0).intersectAll(input(1)).intersect(input(2)).intersect(input(3)),
          strings(0).intersect(strings(1)).intersect(strings(2))).foreach { untouched =>
          val p = untouched.queryExecution.analyzed
          assert(RapidsPipelinedExchangeUtils.groupSharedIntersections(p) == p)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Small final reductions avoid range sampling only within the stage group limit") {
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "false")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "false")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    withCustomSession(conf) { spark =>
      // Each mapper emits 65536 distinct Long keys and Long counts (1 MiB).
      // Materialize the partials so AQE sees their size before the range exchange.
      def query(parts: Int) = spark.range(0, parts * 65536L, 1, parts)
        .selectExpr("id % 65536 AS k").groupBy("k").count().orderBy("k")
      val expected = Seq(40, 72).map(n => n -> query(n).collect().toList).toMap
      spark.conf.set("spark.rapids.sql.enabled", "true")
      for ((n, enabled, pipelined) <- Seq((40, true, true), (40, false, true),
          (40, true, false), (72, true, true))) {
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", pipelined)
        spark.conf.set(StreamingStageGroup.Enabled, enabled)
        val df = query(n)
        assert(df.collect().toList == expected(n))
        val plan = df.queryExecution.executedPlan
        val widths = collect(plan) { case s: GpuShuffleExchangeExec =>
          s.outputPartitioning.numPartitions
        }
        val single = enabled && pipelined && n == 40
        assert(widths == Seq(if (single) 1 else 2, 2), plan)
        assert(collect(plan) { case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a }
          .size == 2, plan)
      }
    }
  }

  test("Conditional counters cross the join as bytes only for additive consumers") {
    val dir = Files.createTempDirectory(tmpRoot, "conditional-counters")
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.cbo.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, rows: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(rows).coalesce(1).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("events", """SELECT * FROM VALUES (1L,1),(1L,1),(1L,2),(2L,NULL),(3L,2),
          |(4L,1),(5L,2),(6L,1),(NULL,1) AS t(k,v)""".stripMargin)
        // Five grouped rows at 24 bytes cost exactly twelve indicator rows at 10 bytes.
        table("repeated", "SELECT id % 5 AS k, id % 3 AS v FROM range(12)")
        table("labels", """SELECT * FROM VALUES (1L,'x'),(1L,'x'),(2L,'y'),(3L,'x'),
          |(NULL,'z'),(7L,'w') AS t(id,label)""".stripMargin)
        def query(source: String, count: Boolean, weight: Int = 1): DataFrame = {
          val extra = if (count) ", count(*)" else ""
          spark.sql(s"""SELECT label, sum(first_count), sum(second_count)$extra
            |FROM (SELECT k, sum(CASE WHEN v = 1 THEN $weight ELSE 0 END) AS first_count,
            |  sum(CASE WHEN v = 2 THEN 1 ELSE 0 END) AS second_count
            |  FROM $source GROUP BY k) e JOIN labels ON k = id GROUP BY label""".stripMargin)
        }
        def rows(df: DataFrame) = df.collect().toList.sortBy(_.getString(0))
        val expected = rows(query("events", count = false))
        assert(expected == List(Row("x", 4L, 3L), Row("y", 0L, 0L)))
        val counted = rows(query("events", count = true))
        assert(counted.head.getLong(3) == 3L)
        val repeated = rows(query("repeated", count = false))
        val weighted = rows(query("events", count = false, weight = 256))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        def check(source: String, answer: List[Row], narrow: Boolean = false,
            enabled: Boolean = true, count: Boolean = false, weight: Int = 1): Unit = {
          spark.conf.set(StreamingStageGroup.Enabled, enabled)
          val df = query(source, count, weight)
          assert(rows(df) == answer)
          val plan = df.queryExecution.executedPlan
          val shuffles = collect(plan) { case g: GpuShuffleExchangeExec => g }
          assert(shuffles.nonEmpty && !plan.toString.contains("GpuCpuBridgeExpression"), plan)
          val schema = Seq(LongType, ByteType, ByteType)
          assert(shuffles.exists(_.output.map(_.dataType) == schema) == narrow, plan)
        }
        check("events", expected, enabled = false)
        check("events", counted, count = true)
        check("events", weighted, weight = 256)
        check("repeated", repeated)
        check("events", expected, narrow = true)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Disjoint Parquet ranges eliminate only the local group shuffle") {
    val dir = Files.createTempDirectory(tmpRoot, "local-groups")
    val conf = baseGpuConf("local[2]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.parquet.fieldId.read.enabled", "false")
      .set("spark.sql.files.maxPartitionBytes", "1m")
    try {
      withCustomSession(conf) { spark =>
        Seq(("separate", "4L", "2L"), ("touch", "3L", "2L"),
          ("nulls", "NULL", "NULL")).foreach { case (tag, boundary, second) =>
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val path = dir.resolve(tag).toString
          def append(values: String): Unit = {
            spark.sql(s"SELECT * FROM VALUES $values AS t(k,v)").coalesce(1)
              .write.mode("append").parquet(path)
          }
          append(s"(1L,3L),($second,4L),(3L,5L),(3L,NULL)")
          append(s"($boundary,9L),(5L,6L),(5L,8L)")
          spark.read.parquet(path).createOrReplaceTempView("facts")
          def grouped(): DataFrame = spark.sql(
            "SELECT k, min(v), max(v), count(v), sum(v) FROM facts GROUP BY k")
          val expected = grouped().collect().toList.sortBy(_.toString)
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val gpu = grouped()
          assert(gpu.collect().toList.sortBy(_.toString) == expected)
          val plan = gpu.queryExecution.executedPlan
          val aggs = collect(plan) { case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a }
          assert(aggs.size == (if (tag == "separate") 1 else 2), plan)
          assert(plan.toString.contains("GpuColumnarExchange") == (tag != "separate"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"))
          if (tag == "separate") {
            val distinct = spark.sql("SELECT k, count(DISTINCT v) FROM facts GROUP BY k")
            assert(distinct.collect().toSet == Set(Row(1L, 1L), Row(2L, 1L), Row(3L, 1L),
              Row(4L, 1L), Row(5L, 2L)))
            assert(distinct.queryExecution.executedPlan.toString.contains("GpuColumnarExchange"))
            // A string extremum needs Spark's normal sort-aggregate planning path.
            val strings = spark.sql("SELECT k, min(CAST(v AS STRING)) FROM facts GROUP BY k")
            assert(strings.collect().toSet == Set(Row(1L, "3"), Row(2L, "4"), Row(3L, "5"),
              Row(4L, "9"), Row(5L, "6")))
            assert(strings.queryExecution.executedPlan.toString.contains("GpuColumnarExchange"))
          }
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped membership folds only matching sums and rejects null keys") {
    val dir = Files.createTempDirectory(tmpRoot, "grouped-membership")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("values").toString
        spark.sql("SELECT * FROM VALUES (1, 4), (1, 5), (2, 1), (NULL, 10), (3, NULL) t(k,v)")
          .repartition(2).write.parquet(path)
        def grouped(): Aggregate = {
          val df = spark.read.parquet(path)
          val scan = df.queryExecution.analyzed
          val agg = df.groupBy("k").sum("v").queryExecution.analyzed.asInstanceOf[Aggregate]
          agg.copy(child = Project(scan.output, scan))
        }
        val inner = grouped()
        val outer = grouped()
        val proj = outer.child.asInstanceOf[Project]
        val key = outer.output.head
        val having = Filter(GreaterThan(inner.output.last, Literal(5L)), inner)
        val values = ListQuery(Project(Seq(inner.output.head), having), numCols = 1)
        val membership = InSubquery(Seq(key), values)
        val input = Filter(And(membership, IsNotNull(key)), proj.child)
        val original = outer.copy(child = proj.copy(child = input))
        val folded = RapidsPipelinedExchangeUtils.foldSelfMembership(original)
        assert(folded.isInstanceOf[Project] && folded.output == original.output)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        Seq(original, folded).foreach { plan =>
          val df = org.apache.spark.sql.classic.Dataset.ofRows(session, plan)
          assert(df.collect().toList == List(Row(1, 9L)))
        }
        val negated = outer.copy(child = proj.copy(child = input.copy(
          condition = And(Not(membership), IsNotNull(key)))))
        assert(RapidsPipelinedExchangeUtils.foldSelfMembership(negated) == negated)
        val different = original.copy(aggregateExpressions = Seq(key))
        assert(RapidsPipelinedExchangeUtils.foldSelfMembership(different) == different)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("StreamingShuffleSerializerInstance ByteBuf round-trip for Kudo GPU/CPU and JCudf") {
    val metrics = Map[String, GpuMetric](
      METRIC_DATA_SIZE -> NoopMetric,
      METRIC_SHUFFLE_SER_STREAM_TIME -> NoopMetric,
      METRIC_SHUFFLE_DESER_STREAM_TIME -> NoopMetric,
      METRIC_SHUFFLE_SER_COPY_BUFFER_TIME -> NoopMetric,
      METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM -> NoopMetric
    ).withDefaultValue(NoopMetric)
    val types = Array[DataType](LongType, StringType)

    Seq(
      (true, RapidsConf.ShuffleKudoMode.GPU),
      (true, RapidsConf.ShuffleKudoMode.CPU),
      (false, RapidsConf.ShuffleKudoMode.GPU)
    ).foreach { case (useKudo, mode) =>
      val ser = new GpuColumnarBatchSerializer(metrics, types, mode, useKudo, false)
      val inst = ser.newInstance()
      assert(inst.isInstanceOf[StreamingShuffleSerializerInstance])
      val streamInst = inst.asInstanceOf[StreamingShuffleSerializerInstance]
      val buf = Unpooled.directBuffer(256)
      try {
        withResource(new ColumnarBatch(Array.empty, 17)) { zeroColBatch =>
          streamInst.writeValueToByteBuf(zeroColBatch, buf)
        }
        withResource(new ColumnarBatch(Array.empty, 25)) { zeroColBatch2 =>
          streamInst.writeValueToByteBuf(zeroColBatch2, buf)
        }
        val iter = streamInst.keyValueIteratorFromByteBuf(buf)
        val rows = scala.collection.mutable.ArrayBuffer.empty[Int]
        while (iter.hasNext) {
          val (_, cbAny) = iter.next()
          withResource(cbAny.asInstanceOf[ColumnarBatch]) { cb =>
            rows += cb.numRows()
          }
        }
        assert(rows.toSeq == Seq(17, 25))
      } finally {
        buf.release()
      }
    }
  }

  test("local PipelinedChannelShuffleManager executes GPU pipelined shuffles in non-AQE and AQE") {
    Seq(false, true).foreach { aqe =>
      val conf = baseGpuConf("local[6]")
        .set("spark.shuffle.manager.incremental",
          "org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager")
        .set("spark.sql.shuffle.localPipelined.enabled", "true")
        .set("spark.sql.adaptive.enabled", aqe.toString)
        .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", aqe.toString)

      withCustomSession(conf) { spark =>
        import spark.implicits._

        def buildDf: DataFrame = spark.range(0, 5000, 1, 2)
          .repartition(2, $"id")
          .select(($"id" % 11).as("k"), ($"id" * 2).as("v"))
          .groupBy($"k")
          .sum("v")

        spark.conf.set("spark.sql.shuffle.localPipelined.enabled", "false")
        val expected = buildDf.collect().sortBy(_.getLong(0))

        spark.conf.set("spark.sql.shuffle.localPipelined.enabled", "true")
        val df = buildDf
        val actual = df.collect().sortBy(_.getLong(0))
        assert(actual.sameElements(expected))

        val pipelinedNodes = collectPipelinedExchanges(df.queryExecution.executedPlan)
        assert(pipelinedNodes.nonEmpty,
          s"Expected GPU pipelined exchanges for aqe=$aqe:\n${df.queryExecution.executedPlan}")
        pipelinedNodes.foreach { g =>
          assert(g.shuffleDependencyColumnar.isInstanceOf[GpuPipelinedShuffleDependency[_, _, _]])
        }
      }
    }
  }

  test("StreamingShuffleManager runs GPU pipelined agg, join, empty-build probe, and reuse") {
    val parquetDir = Files.createTempDirectory(tmpRoot, "rtm-parquet")
    try {
      Seq(false, true).foreach { aqe =>
        val conf = baseGpuConf("local[8]")
          .set("spark.shuffle.manager.incremental",
            "org.apache.spark.shuffle.streaming.StreamingShuffleManager")
          .set("spark.shuffle.streaming.sharedWriterServer.enabled", "true")
          .set("spark.shuffle.streaming.sharedConnections.enabled", "true")
          .set("spark.shuffle.streaming.reader.waitForTerminationAcks", "false")
          .set("spark.shuffle.streaming.writer.waitForTerminationAcks", "false")
          .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          .set("spark.sql.adaptive.enabled", aqe.toString)
          .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", aqe.toString)
          .set("spark.sql.autoBroadcastJoinThreshold", "-1")

        withCustomSession(conf) { spark =>
          import spark.implicits._

          val leftPath = parquetDir.resolve(s"left_$aqe").toString
          val rightPath = parquetDir.resolve(s"right_$aqe").toString
          spark.range(0, 8000, 1, 2)
            .select($"id".as("k"), ($"id" % 17).as("g"), ($"id" * 3).as("v"))
            .write.mode("overwrite").parquet(leftPath)
          spark.range(0, 4000, 2, 2)
            .select($"id".as("rk"), ($"id" + 5).as("rv"))
            .write.mode("overwrite").parquet(rightPath)

          val left = spark.read.parquet(leftPath)
          val right = spark.read.parquet(rightPath)

          def runQueries(): (Array[Row], Array[Row], Long, Array[Row]) = {
            val aggDf = left.groupBy($"g").agg("v" -> "sum").orderBy($"g")
            val aggRes = aggDf.collect()
            if (spark.conf.get("spark.sql.shuffle.distributedPipelined.enabled") == "true") {
              assert(collectPipelinedExchanges(aggDf.queryExecution.executedPlan).nonEmpty,
                s"Expected pipelined exchange in aggDf (aqe=$aqe):\n" +
                  aggDf.queryExecution.executedPlan)
            }

            val joinDf = left.join(right, $"k" === $"rk")
              .groupBy($"g")
              .agg("rv" -> "sum")
            val joinRes = joinDf.collect().sortBy(_.getLong(0))
            if (spark.conf.get("spark.sql.shuffle.distributedPipelined.enabled") == "true") {
              assert(collectPipelinedExchanges(joinDf.queryExecution.executedPlan).nonEmpty,
                s"Expected pipelined exchange in joinDf (aqe=$aqe):\n" +
                  joinDf.queryExecution.executedPlan)
            }

            val emptyRight = right.filter($"rk" < 0)
            val emptyJoinDf = left.join(emptyRight, $"k" === $"rk")
            val emptyCnt = emptyJoinDf.count()

            val singleKeyRight = right.filter($"rk" === 2)
            val sparseJoinCnt = left.join(singleKeyRight, $"k" === $"rk").count()
            assert(sparseJoinCnt == 1L)

            val rep = left.select($"g", $"v").repartition(2, $"g").groupBy($"g").sum("v")
            val selfJoinDf = rep.as("a").join(rep.as("b"), $"a.g" === $"b.g")
              .select($"a.g", ($"a.sum(v)" + $"b.sum(v)").as("total"))
            val selfRes = try {
              selfJoinDf.collect().sortBy(_.getLong(0))
            } catch {
              case t: Throwable =>
                fail(
                  s"selfJoinDf failed (aqe=$aqe, pipe=" +
                    s"${spark.conf.get("spark.sql.shuffle.distributedPipelined.enabled")}), " +
                    s"plan:\n${selfJoinDf.queryExecution.executedPlan}",
                  t)
            }
            if (spark.conf.get("spark.sql.shuffle.distributedPipelined.enabled") == "true" &&
                spark.conf.get("spark.sql.exchange.reuse") == "true") {
              val reusedNodes = collect(selfJoinDf.queryExecution.executedPlan) {
                case r @ ReusedExchangeExec(_, g: GpuShuffleExchangeExec) if g.pipelined => r
              }
              assert(reusedNodes.nonEmpty,
                s"Expected reused GPU pipelined exchange in selfJoinDf (aqe=$aqe):\n" +
                  selfJoinDf.queryExecution.executedPlan)
            }

            (aggRes, joinRes, emptyCnt, selfRes)
          }

          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
          val (expAgg, expJoin, expEmpty, expSelf) = runQueries()

          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          val (actAgg, actJoin, actEmpty, actSelf) = runQueries()

          assert(actAgg.sameElements(expAgg))
          assert(actJoin.sameElements(expJoin))
          assert(actEmpty == 0L && expEmpty == 0L)
          assert(actSelf.sameElements(expSelf))
        }
      }
    } finally {
      Utils.deleteRecursively(parquetDir.toFile)
    }
  }

  test("GpuSemaphore releases while waiting on multi-batch StreamingShuffleReader") {
    val parquetDir = Files.createTempDirectory(tmpRoot, "rtm-sem-stress")
    try {
      val conf = baseGpuConf("local[6]")
        .set("spark.rapids.sql.concurrentGpuTasks", "1")
        .set("spark.rapids.sql.batchSizeBytes", "16384")
        .set("spark.shuffle.manager.incremental",
          "org.apache.spark.shuffle.streaming.StreamingShuffleManager")
        .set("spark.shuffle.streaming.sharedWriterServer.enabled", "true")
        .set("spark.shuffle.streaming.sharedConnections.enabled", "true")
        .set("spark.shuffle.streaming.reader.waitForTerminationAcks", "false")
        .set("spark.shuffle.streaming.writer.waitForTerminationAcks", "false")
        .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
        .set("spark.sql.adaptive.enabled", "true")
        .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")

      withCustomSession(conf) { spark =>
        import spark.implicits._
        val dataPath = parquetDir.resolve("multi_batch").toString
        spark.range(0, 50000, 1, 2)
          .select(
            ($"id" % 97).cast(IntegerType).as("k"),
            $"id".as("v"),
            $"id".cast(StringType).as("s"))
          .write.mode("overwrite").parquet(dataPath)

        val df = spark.read.parquet(dataPath)
          .repartition(2, $"v")
          .groupBy($"k")
          .agg("v" -> "sum", "s" -> "count")

        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
        val expected = df.collect().sortBy(_.getInt(0))

        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
        val pipelinedDf = spark.read.parquet(dataPath)
          .repartition(2, $"v")
          .groupBy($"k")
          .agg("v" -> "sum", "s" -> "count")
        val actual = pipelinedDf.collect().sortBy(_.getInt(0))

        assert(actual.sameElements(expected))
        assert(collectPipelinedExchanges(pipelinedDf.queryExecution.executedPlan).size >= 2)
      }
    } finally {
      Utils.deleteRecursively(parquetDir.toFile)
    }
  }

  test("StreamingShuffleManager supports Kudo CPU, JCudf, range replay, and root repartition") {
    val parquetDir = Files.createTempDirectory(tmpRoot, "rtm-modes")
    try {
      Seq(
        ("kudo-cpu", "true", "CPU"),
        ("jcudf", "false", "GPU")
      ).foreach { case (label, useKudo, kudoMode) =>
        val conf = baseGpuConf("local[8]")
          .set("spark.rapids.shuffle.kudo.serializer.enabled", useKudo)
          .set("spark.rapids.shuffle.kudo.write.mode", kudoMode)
          .set("spark.rapids.shuffle.kudo.read.mode", kudoMode)
          .set("spark.shuffle.manager.incremental",
            "org.apache.spark.shuffle.streaming.StreamingShuffleManager")
          .set("spark.shuffle.streaming.sharedWriterServer.enabled", "true")
          .set("spark.shuffle.streaming.sharedConnections.enabled", "true")
          .set("spark.shuffle.streaming.reader.waitForTerminationAcks", "false")
          .set("spark.shuffle.streaming.writer.waitForTerminationAcks", "false")
          .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          .set("spark.sql.adaptive.enabled", "true")
          .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")

        withCustomSession(conf) { spark =>
          import spark.implicits._
          val path = parquetDir.resolve(label).toString
          spark.range(0, 6000, 1, 2)
            .select(
              ($"id" % 31).as("k"),
              $"id".as("v"),
              $"id".cast(StringType).as("s"))
            .write.mode("overwrite").parquet(path)

          // 1. Root-level repartition in AQE must keep GPU C2R/coalesce transitions
          val rootRepDf = spark.read.parquet(path).repartition(2, $"k")
          assert(rootRepDf.collect().length == 6000)

          // 2. RangePartitioning (orderBy) over pipelined groupBy input
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
          val expOrdered = spark.read.parquet(path)
            .groupBy($"k")
            .agg("v" -> "sum", "s" -> "max")
            .orderBy($"sum(v)".desc)
            .collect()

          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          val ordDf = spark.read.parquet(path)
            .groupBy($"k")
            .agg("v" -> "sum", "s" -> "max")
            .orderBy($"sum(v)".desc)
          val actOrdered = ordDf.collect()
          assert(actOrdered.sameElements(expOrdered), s"Mismatch in mode $label")
          assert(collectPipelinedExchanges(ordDf.queryExecution.executedPlan).nonEmpty,
            s"Expected pipelined exchange for $label:\n${ordDf.queryExecution.executedPlan}")
        }
      }
    } finally {
      Utils.deleteRecursively(parquetDir.toFile)
    }
  }

  test("UCX packs narrow Parquet scans but bounds wide scan tasks") {
    val dir = Files.createTempDirectory(tmpRoot, "parquet-packing")
    val conf = baseGpuConf("local[4]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.files.minPartitionNum", "1")
      .set("spark.sql.files.openCostInBytes", "1024")
      .set("spark.sql.files.maxPartitionBytes", "512k")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "256k")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("values").toString
        spark.conf.set("spark.rapids.sql.enabled", "false")
        val columns = (0 until 5).map(i => s"id + $i AS c$i")
        // Each uncompressed file is about 160 KiB. Two fit in a Spark split
        // budget, but not in the GPU batch budget.
        spark.range(0, 16384, 1, 4).selectExpr(columns: _*)
          .write.option("compression", "uncompressed").parquet(path)
        for (width <- Seq(4, 5)) {
          def scan = spark.read.parquet(path).selectExpr((0 until width).map(i => s"c$i"): _*)
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = scan.collect().sortBy(_.getLong(0))
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val gpu = scan
          assert(gpu.collect().sortBy(_.getLong(0)).sameElements(expected))
          val plan = gpu.queryExecution.executedPlan
          val partitions = collect(plan) {
            case s: GpuFileSourceScanExec => s.inputRDD.getNumPartitions
          }
          assert(partitions == Seq(if (width == 4) 2 else 4), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("UCX retains compressed partition buffers after the input iterator advances") {
    val dir = Files.createTempDirectory(tmpRoot, "compressed-ucx")
    val conf = baseGpuConf("local[8]")
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.rapids.shuffle.mode", "UCX")
      .set(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "lz4")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.files.maxPartitionBytes", "32768")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("values").toString
        spark.range(0, 65536, 1, 4).write.parquet(path)
        def totals = spark.read.parquet(path).selectExpr("id % 127 as k", "id")
          .groupBy("k").sum("id")

        spark.conf.set("spark.rapids.sql.enabled", "false")
        val expected = totals.collect().sortBy(_.getLong(0))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = totals
        assert(gpu.collect().sortBy(_.getLong(0)).sameElements(expected))
        val plan = gpu.queryExecution.executedPlan
        assert(collectPipelinedExchanges(plan).exists(_.usesPipelinedGPUShuffle), plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("RapidsPipelinedShuffleManager runs GPU-to-GPU UCX pipelined shuffles without D2H/H2D") {
    val parquetDir = Files.createTempDirectory(tmpRoot, "ucx-rtm")
    try {
      Seq(false, true).foreach { aqe =>
        val conf = baseGpuConf("local[8]")
          .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
          .set("spark.shuffle.manager.incremental",
            "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
          .set("spark.rapids.shuffle.mode", "UCX")
          .set("spark.rapids.sql.concurrentGpuTasks", "1")
          .set("spark.rapids.sql.batchSizeBytes", "32768")
          .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          .set("spark.sql.adaptive.enabled", aqe.toString)
          .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", aqe.toString)
          .set("spark.sql.autoBroadcastJoinThreshold", "-1")

        withCustomSession(conf) { spark =>
          import spark.implicits._
          val lPath = parquetDir.resolve(s"l_$aqe").toString
          val rPath = parquetDir.resolve(s"r_$aqe").toString
          spark.range(0, 12000, 1, 2)
            .select($"id".as("k"), ($"id" % 23).as("g"), ($"id" * 2).as("v"))
            .write.mode("overwrite").parquet(lPath)
          spark.range(0, 6000, 2, 2)
            .select($"id".as("rk"), ($"id" + 7).as("rv"))
            .write.mode("overwrite").parquet(rPath)

          def buildQuery: DataFrame = {
            val l = spark.read.parquet(lPath)
            val r = spark.read.parquet(rPath)
            val joined = l.join(r, $"k" === $"rk")
              .groupBy($"g")
              .agg("v" -> "sum", "rv" -> "sum")
            joined.as("a").join(joined.as("b"), $"a.g" === $"b.g")
              .select($"a.g", ($"a.sum(v)" + $"b.sum(rv)").as("score"))
              .orderBy($"score".desc)
          }

          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
          val expected = buildQuery.collect()

          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
          val ucxDf = buildQuery
          val actual = ucxDf.collect()
          assert(actual.sameElements(expected), s"UCX RTM mismatch for aqe=$aqe")

          val plan = ucxDf.queryExecution.executedPlan
          val pipeExchanges = collectPipelinedExchanges(plan)
          assert(pipeExchanges.nonEmpty, s"Expected UCX pipelined exchanges:\n$plan")
          pipeExchanges.foreach { ex =>
            assert(ex.usesPipelinedGPUShuffle,
              s"Expected usesPipelinedGPUShuffle=true on $ex")
          }
          // Verify zero host GpuShuffleCoalesceExec in the GPU-to-GPU UCX pipelined plan!
          val hostCoalesces = collect(plan) { case c: GpuShuffleCoalesceExec => c }
          assert(hostCoalesces.isEmpty,
            s"UCX GPU-to-GPU pipelined plan must not insert host GpuShuffleCoalesceExec:\n$plan")

          // Verify mixed GPU scan + CPU fallback pipelined exchange + RangePartitioner replay
          spark.conf.set("spark.rapids.sql.test.enabled", "false")
          spark.conf.set("spark.rapids.sql.exec.HashAggregateExec", "false")
          try {
            spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
            val expFallback = spark.read.parquet(lPath)
              .groupBy($"g")
              .agg("v" -> "sum")
              .orderBy($"g")
              .collect()

            spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
            val actFallback = spark.read.parquet(lPath)
              .groupBy($"g")
              .agg("v" -> "sum")
              .orderBy($"g")
              .collect()
            assert(actFallback.sameElements(expFallback),
              s"Mixed CPU-fallback UCX RTM mismatch for aqe=$aqe")
          } finally {
            spark.conf.unset("spark.rapids.sql.exec.HashAggregateExec")
            spark.conf.set("spark.rapids.sql.test.enabled", "true")
          }
        }
      }
    } finally {
      Utils.deleteRecursively(parquetDir.toFile)
    }
  }

  test("RapidsUcxStreamingCommunicator remote loopback, host spill overflow, " +
      "and chained multi-join parity") {
    val parquetDir = Files.createTempDirectory("ucx-rtm-multijoin")
    try {
      // Leave room for producers alongside the three reader stages.
      val conf = baseGpuConf("local[8]")
        .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
        .set("spark.shuffle.manager.incremental",
          "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
        .set("spark.rapids.shuffle.mode", "UCX")
        .set("spark.rapids.sql.concurrentGpuTasks", "4")
        .set("spark.rapids.sql.batchSizeBytes", "65536")
        .set("spark.sql.shuffle.partitions", "1")
        .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
        .set("spark.sql.adaptive.enabled", "true")
        .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
        .set("spark.sql.autoBroadcastJoinThreshold", "-1")

      withCustomSession(conf) { spark =>
        import spark.implicits._

        // 1. Test host spill and credit pause/resume across two bridge endpoints.
        val rConf = new RapidsConf(spark.sparkContext.conf)
        val shuffleId = 990001
        val outQ = com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueueManager.getOrCreate(
          shuffleId, numPartitions = 1, maxOutputBytes = 64L)
        try {
          withResource(com.nvidia.spark.rapids.shuffle.RapidsUcxTransportBridge.create(rConf)) {
            srvBridge =>
              withResource(com.nvidia.spark.rapids.shuffle.RapidsUcxTransportBridge.create(rConf)) {
                cliBridge =>
                  val srvPort = srvBridge.startListener("127.0.0.1")
                  val cliPort = cliBridge.startListener("127.0.0.1")
                  val srvPeer = org.apache.spark.sql.rapids.RapidsUcxPeerInfo(
                    "srv", 1, "127.0.0.1", srvPort)
                  val cliPeer = org.apache.spark.sql.rapids.RapidsUcxPeerInfo(
                    "cli", 2, "127.0.0.1", cliPort)
                  srvBridge.setLocalPeerIndex(1)
                  cliBridge.setLocalPeerIndex(2)
                  srvBridge.connectPeer(cliPeer)
                  cliBridge.connectPeer(srvPeer)

                  outQ.beginLocalWriter(1, isSingleUse = true, context = null)
                  val schema = Array[DataType](LongType, StringType)
                  (0 until 6).foreach { batchIdx =>
                    withResource(ai.rapids.cudf.ColumnVector.fromLongs(
                      (batchIdx * 10L) until (batchIdx * 10L + 10L): _*)) { c0 =>
                      val strs = (0 until 10).map(i => s"val_${batchIdx}_$i")
                      withResource(ai.rapids.cudf.ColumnVector.fromStrings(strs: _*)) { c1 =>
                        withResource(new ai.rapids.cudf.Table(c0, c1)) { tbl =>
                          withResource(tbl.contiguousSplit()) { splits =>
                            if (batchIdx == 0) {
                              withResource(RapidsUcxPacket.fromContiguousTable(splits.head)) { p =>
                                val loss = intercept[PipelinedGroupLostException] {
                                  outQ.enqueueBatch(Array(0), Array(p), isSingleUse = true,
                                    hostBudget = 0L)
                                }
                                assert(loss.shuffleId == shuffleId)
                              }
                            }
                            val pkt = com.nvidia.spark.rapids.shuffle.RapidsUcxPacket
                              .fromContiguousTable(splits.head)
                            outQ.enqueueBatch(Array(0), Array(pkt), isSingleUse = true)
                          }
                        }
                      }
                    }
                  }
                  outQ.endLocalWriter()
                  outQ.markGlobalAllMappersDone(1)

                  // Small `highWaterMark = 1` + `maxInFlightBytes = 128` forces atomic pause &
                  // resume transitions on `RapidsUcxExchangeQueue` + `RapidsUcxClientStream`.
                  withResource(new com.nvidia.spark.rapids.shuffle.RapidsUcxExchangeQueue(
                    shuffleId = shuffleId,
                    highWaterMark = 1,
                    lowWaterMark = 0,
                    maxInFlightBytes = 128L)) { exQ =>
                    exQ.registerSource(
                      cliBridge.openRemoteSource(
                        srvPeer, shuffleId, 1, 0, singleUse = true, exQ))
                    exQ.markNoMoreSources()

                    var totalRows = 0L
                    var sumCol0 = 0L
                    var done = false
                    while (!done) {
                      val (pktOpt, _) = exQ.pollNext(null, 30000L)
                      pktOpt match {
                        case None =>
                          done = true
                        case Some(pkt) =>
                          withResource(pkt.toColumnarBatch(schema)) { cb =>
                            totalRows += cb.numRows()
                            withResource(
                              cb.column(0)
                                .asInstanceOf[com.nvidia.spark.rapids.GpuColumnVector]
                                .getBase
                                .copyToHost()) { hCol =>
                              (0 until cb.numRows()).foreach { r =>
                                sumCol0 += hCol.getLong(r)
                              }
                            }
                          }
                      }
                    }
                    assert(totalRows == 60L)
                    assert(sumCol0 == (0L until 60L).sum)
                  }
              }
          }
        } finally {
          com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueueManager.unregisterShuffle(shuffleId)
        }

        // 2. Chained multi-stage GPU join (`(fact ⋈ dim1) ⋈ dim2 -> groupBy -> orderBy`)
        val factPath = parquetDir.resolve("fact").toString
        val dim1Path = parquetDir.resolve("dim1").toString
        val dim2Path = parquetDir.resolve("dim2").toString
        spark.range(0, 20000, 1, 4)
          .select(
            $"id".as("fk1"),
            (($"id" * 7) % 5000).as("fk2"),
            ($"id" % 19).as("grp"),
            ($"id" * 3).as("amt"))
          .write.mode("overwrite").parquet(factPath)
        spark.range(0, 20000, 2, 2)
          .select($"id".as("pk1"), ($"id" % 11).as("w1"))
          .write.mode("overwrite").parquet(dim1Path)
        spark.range(0, 5000, 1, 2)
          .select($"id".as("pk2"), ($"id" % 13).as("w2"))
          .write.mode("overwrite").parquet(dim2Path)

        def runMultiJoin(): DataFrame = {
          val f = spark.read.parquet(factPath)
          val d1 = spark.read.parquet(dim1Path)
          val d2 = spark.read.parquet(dim2Path)
          f.join(d1, $"fk1" === $"pk1")
            .join(d2, $"fk2" === $"pk2")
            .groupBy($"grp")
            .agg(org.apache.spark.sql.functions.sum($"amt" + $"w1" + $"w2").as("total"))
            .orderBy($"total".desc, $"grp".asc)
        }

        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "false")
        val expMulti = runMultiJoin().collect()

        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", "true")
        assert(spark.conf.getOption(StreamingStageGroup.Enabled).isEmpty)
        val ungrouped = runMultiJoin()
        assert(ungrouped.collect().sameElements(expMulti))
        val plain = collectPipelinedExchanges(ungrouped.queryExecution.executedPlan)
        assert(plain.nonEmpty && plain.forall(_.streamingStageGroup.isEmpty))

        spark.conf.set(StreamingStageGroup.Enabled, "true")
        val multiDf = runMultiJoin()
        val actMulti = multiDf.collect()
        assert(actMulti.sameElements(expMulti))
        assert(collectPipelinedExchanges(multiDf.queryExecution.executedPlan).size >= 3,
          s"Expected chained pipelined exchanges in multi-join:\n" +
            multiDf.queryExecution.executedPlan)
        val streams = collectPipelinedExchanges(multiDf.queryExecution.executedPlan)
        assert(streams.flatMap(_.streamingStageGroup.map(_.upstreamDepth)).max >= 2)
        // Even if AQE materializes both join builds, eight readers leave no producer slot.
        try {
          spark.conf.set("spark.sql.shuffle.partitions", "8")
          val oversized = runMultiJoin()
          assert(oversized.collect().sameElements(expMulti))
          assert(collectPipelinedExchanges(oversized.queryExecution.executedPlan).isEmpty)
        } finally {
          spark.conf.set("spark.sql.shuffle.partitions", "1")
        }
        val hostLimit = RapidsConf.ASYNC_READ_MAX_IN_FLIGHT_HOST_MEMORY_BYTES.key
        val previous = spark.conf.getOption(hostLimit)
        try {
          spark.conf.set(hostLimit, "32k")
          val bounded = runMultiJoin()
          assert(bounded.collect().sameElements(expMulti))
          assert(collectPipelinedExchanges(bounded.queryExecution.executedPlan).isEmpty)
        } finally {
          previous.fold(spark.conf.unset(hostLimit))(spark.conf.set(hostLimit, _))
        }
        val leaf = streams.find(g => g.streamingStageGroup.exists(_.leafBatchBytes > 0)).get
        def isolated() = {
          val copy = leaf.copy()(leaf.outputPartitioning)
          StreamingStageGroupPlanning.annotate(copy)
          copy
        }
        val manager = SparkEnv.get.pipelinedShuffleManager
        val pool = GpuDeviceManager.getMemorySize
        assert(pool > 0)
        // These direct RDD actions bypass SQLExecution's propagation of baseGpuConf.
        // Otherwise the cold share depends on the free GPU memory at suite startup.
        def collectProbe[T](rdd: RDD[T]): Array[T] =
          SQLExecution.withSQLConfPropagated(leaf.session)(rdd.collect())
        // The session can disable groups between annotation and dependency allocation.
        // Use the original multi-stage budget so it differs from the normal two-task share.
        val disabled = leaf.copy()(leaf.outputPartitioning)
        disabled.copyPipelinedStateFrom(leaf)
        spark.conf.set(StreamingStageGroup.Enabled, "false")
        try {
          val dep = disabled.shuffleDependencyColumnar
            .asInstanceOf[GpuPipelinedShuffleDependency[_, _, _]]
          assert(dep.streamingStageGroup.isEmpty)
          val lost = new PipelinedGroupLostException(dep.shuffleId, "ungrouped shuffle")
          var attempts = 0
          assert(intercept[PipelinedGroupLostException] {
            StreamingStageGroupRecovery.run(disabled) { _ =>
              attempts += 1
              throw lost
            }
          } eq lost)
          assert(attempts == 1, "An ungrouped shuffle must not be retried")
          assert(manager.holdsShuffle(dep.shuffleId))
          assert(!StreamingStageGroupRecovery.containsGroup(disabled))
          val estimates = collectProbe(disabled.executeColumnar().mapPartitions { batches =>
            batches.foreach(b => withResource(b)(_ => ()))
            Iterator(StreamingStageGroupAdmission.deviceBudget(TaskContext.get()))
          })
          assert(estimates.nonEmpty && estimates.forall(_.isEmpty))
        } finally {
          spark.conf.set(StreamingStageGroup.Enabled, "true")
          disabled.initializedShuffleId.foreach(manager.unregisterShuffle)
        }
        // Exercise a fresh exchange with the original group's budget, not a consumed queue.
        val probe = isolated()
        probe.streamingStageGroup = leaf.streamingStageGroup
        try {
          val stages = probe.streamingStageGroup.get
          assert(stages.stageCount >= 3)
          val producers = probe.shuffleDependencyColumnar.rdd.mapPartitions { batches =>
            val budget = StreamingStageGroupAdmission.deviceBudget(TaskContext.get())
            batches.foreach(pair => withResource(pair._2)(_ => ()))
            Iterator(budget)
          }.collect()
          val share = pool / stages.capacity / stages.stageCount
          assert(producers.nonEmpty && producers.forall(_.contains(share)))
          val estimates = collectProbe(probe.executeColumnar().mapPartitions { batches =>
            batches.foreach(b => withResource(b)(_ => ()))
            Iterator(StreamingStageGroupAdmission.deviceBudget(TaskContext.get()))
          })
          assert(estimates.nonEmpty && estimates.forall(_.contains(share)))
        } finally {
          manager.unregisterShuffle(probe.shuffleId)
        }
        val sibling = isolated()
        val failed = isolated()
        val siblingId = sibling.shuffleId
        val failedId = failed.shuffleId
        try {
          assert(manager.holdsShuffle(siblingId) && manager.holdsShuffle(failedId))
          val counts = StreamingStageGroupRecovery.run(failed) { p =>
            val g = p.asInstanceOf[GpuShuffleExchangeExec]
            if (g.pipelined) {
              val group = g.streamingStageGroup.get
              collectProbe(g.executeColumnar().mapPartitions[Int] { _ =>
                assert(StreamingStageGroupAdmission.deviceBudget(TaskContext.get())
                  .contains(pool / group.capacity / group.stageCount))
                throw new PipelinedGroupLostException(failedId, "lost peer")
              })
              fail("Lost group returned a result")
            }
            assert(!manager.holdsShuffle(failedId) && manager.holdsShuffle(siblingId))
            assert(g.shuffleId != failedId)
            collectProbe(g.executeColumnar().mapPartitions { batches =>
              assert(StreamingStageGroupAdmission.deviceBudget(TaskContext.get()).isEmpty)
              batches.map(b => withResource(b)(_.numRows()))
            })
          }
          assert(counts.sum > 0)
          val unrelated = new IllegalArgumentException("not a group loss")
          assert(intercept[IllegalArgumentException] {
            StreamingStageGroupRecovery.run(sibling)(_ => throw unrelated)
          } eq unrelated)
        } finally {
          manager.unregisterShuffle(siblingId)
          manager.unregisterShuffle(failedId)
        }
      }
    } finally {
      Utils.deleteRecursively(parquetDir.toFile)
      Utils.deleteRecursively(tmpRoot.toFile)
    }
  }
}
