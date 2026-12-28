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

import com.nvidia.spark.rapids.{GpuColumnarBatchSerializer, GpuDeviceManager, GpuMetric, GpuSemaphore, GpuShuffleCoalesceExec, GpuStageMemoryEstimator, NoopMetric, ParquetFooterStatsRule, PushSelectiveDimJoinBelowFactJoinRule, RapidsConf, StrategyRules}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.TaskPriority
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsUcxPacket}
import io.netty.buffer.Unpooled
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, SparkEnv, TaskContext}
import org.apache.spark.paths.SparkPath
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.shuffle.streaming.StreamingShuffleSerializerInstance
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, EqualNullSafe, EqualTo, GreaterThan, GreaterThanOrEqual, In, InSubquery, IsNotNull, IsNull, LessThanOrEqual, ListQuery, Literal, Not, SparkPartitionID}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftOuter, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Expand, Filter, HintInfo, Join, JoinHint, LocalLimit, LogicalPlan, Project, SHUFFLE_HASH}
import org.apache.spark.sql.execution.{ExpandExec, FilterExec, PlanLater, ProjectExec, ReusedSubqueryExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanHelper, BroadcastQueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.datasources.{FilePartition, HadoopFsRelation, InMemoryFileIndex, LogicalRelation, PartitionedFile}
import org.apache.spark.sql.execution.exchange.{RapidsPipelinedExchangeUtils, ReusedExchangeExec, StreamingStageGroupBudget, StreamingStageGroupPlanning, StreamingStageGroupRecovery}
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase._
import org.apache.spark.sql.types.{DataType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.Utils

object GpuPipelinedShuffleSuite {
  // Inspect the cold estimate without adding test-only accessors to the shared semaphore.
  def stageDefault(): Long = {
    def field(obj: AnyRef, suffix: String): AnyRef = {
      val f = obj.getClass.getDeclaredFields.find(_.getName.endsWith(suffix)).get
      f.setAccessible(true)
      f.get(obj)
    }
    val estimates = field(field(GpuSemaphore, "instance"), "stageEstimators")
      .asInstanceOf[java.util.Map[Int, GpuStageMemoryEstimator]]
    field(estimates.get(TaskContext.get().stageId()), "defaultEstimate").asInstanceOf[Long]
  }
}

class GpuPipelinedShuffleSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {

  private val tmpRoot = Files.createTempDirectory("gpu-pipelined-shuffle-suite")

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
    assert(budget.fits(2, 1, 0, 100))
    assert(!budget.copy(device = 699).fits(2, 1, 0, 100))
    assert(!budget.copy(host = 299).fits(2, 1, 0, 100))
    assert(!budget.fits(2, 1, 0, 100, observedDevice = 201))
    assert(!budget.fits(2, 1, 0, 100, observedHost = 101))
  }

  test("Scalar aggregate products retain output IDs and leave conditional joins intact") {
    import org.apache.spark.sql.catalyst.expressions.{CreateNamedStruct, GetStructField,
      ScalarSubquery}
    import org.apache.spark.sql.catalyst.plans.Cross
    import org.apache.spark.sql.catalyst.plans.logical.OneRowRelation

    val struct = CreateNamedStruct(Seq(Literal("v"), Literal(7)))
    val scalar = ScalarSubquery(Project(Seq(Alias(struct, "s")()), OneRowRelation()))
    def field(name: String): Project =
      Project(Seq(Alias(GetStructField(scalar, 0), name)()), OneRowRelation())
    val pair = Join(field("a"), field("b"), Inner, None, JoinHint.NONE)
    val triple = Join(pair, field("c"), Cross, None, JoinHint.NONE)
    val collapsed = RapidsPipelinedExchangeUtils.collapseScalarProducts(triple)
    assert(collapsed.isInstanceOf[Project])
    assertResult(triple.output)(collapsed.output)
    Seq(pair.copy(condition = Some(Literal(false))), pair.copy(joinType = LeftOuter),
      pair.copy(right = pair.left),
      pair.copy(right = Project(Seq(Alias(Literal(4), "d")()), OneRowRelation()))).foreach { j =>
      assertResult(j)(RapidsPipelinedExchangeUtils.collapseScalarProducts(j))
    }
  }

  test("tiny pipelined aggregate stages respect size and original partition limits") {
    val mib = BigInt(1024 * 1024)
    def width(size: BigInt, current: Int = 16): Int =
      RapidsPipelinedExchangeUtils.smallStageWidth(size, current)
    assert(width(0) == 16)
    assert(width(1) == 1)
    assert(width(8 * mib) == 1)
    assert(width(8 * mib + 1) == 2)
    assert(width(24 * mib) == 3)
    assert(width(32 * mib - 1) == 4)
    assert(width(32 * mib) == 16)
    assert(width(31 * mib, 2) == 2)
  }

  test("size a pipelined aggregate after fusing broadcast bounds") {
    import org.apache.spark.sql.catalyst.expressions.{GreaterThanOrEqual, LessThanOrEqual}
    import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
    import org.apache.spark.sql.execution.FileSourceScanExec
    import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec

    val conf = new SparkConf().setMaster("local[2]").setAppName("domain-sizing")
      .set("spark.sql.adaptive.enabled", "false").set("spark.sql.shuffle.partitions", "16")
      .set("spark.sql.codegen.wholeStage", "false")
    val dir = Files.createTempDirectory(tmpRoot, "domain-sizing")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("data").toString
        spark.range(10).write.parquet(path)
        val grouped = spark.read.parquet(path).groupBy("id").count().queryExecution.executedPlan
        // Model a 2 GB input without writing it. With a grouped aggregate the
        // stacked bounds estimate 28 MB, while the fused filter estimates 35 MB.
        val source = spark.range(250000000L).queryExecution.optimizedPlan
        val pipe = grouped.transformUp {
          case scan: FileSourceScanExec =>
            val key = scan.output.head
            scan.setLogicalLink(source)
            scan.setTagValue(RapidsPipelinedExchangeUtils.pushedBcBoundsTag,
              Set((1, key.exprId)))
            def bounds(high: Long) = And(GreaterThanOrEqual(key, Literal(0L)),
              LessThanOrEqual(key, Literal(high)))
            FilterExec(bounds(9), FilterExec(bounds(12), scan))
          case s: ShuffleExchangeExec => s.withPipelinedShuffle
        }
        val plan = ShuffleExchangeExec(HashPartitioning(Seq(pipe.output.last), 16), pipe)
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        val result = RapidsPipelinedExchangeUtils.applyPreOverridePlanRules(plan)
        assert(result.collect { case f: FilterExec => f }.size == 1, result)
        assert(result.collect {
          case s: ShuffleExchangeExec if s.pipelined => s.outputPartitioning.numPartitions
        } == Seq(16), result)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("only resize a pipelined aggregate consumer below a second exchange") {
    import org.apache.spark.sql.catalyst.expressions.{ArrayDistinct, Concat, CreateArray, Explode}
    import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
    import org.apache.spark.sql.execution.GenerateExec
    import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec

    val conf = new SparkConf().setMaster("local[2]").setAppName("intermediate-stage")
      .set("spark.sql.adaptive.enabled", "false").set("spark.sql.shuffle.partitions", "16")
      .set("spark.sql.codegen.wholeStage", "false")
    withCustomSession(conf) { spark =>
      val grouped = spark.range(1000).selectExpr("id % 3 k").groupBy("k").count()
        .queryExecution.executedPlan
      def wrap(p: SparkPlan) = ShuffleExchangeExec(HashPartitioning(Seq(p.output.last), 16), p)
      val pipe = grouped.transformUp {
        case s: ShuffleExchangeExec => s.withPipelinedShuffle
      }
      val resize = RapidsPipelinedExchangeUtils.coalesceSmallAggregateStages _
      assert(resize(pipe).fastEquals(pipe))
      val regular = wrap(grouped)
      assert(resize(regular).fastEquals(regular))
      val result = resize(wrap(pipe))
      assert(result.outputPartitioning.numPartitions == 16)
      assert(result.collect {
        case s: ShuffleExchangeExec if s.pipelined => s.outputPartitioning.numPartitions
      } == Seq(1), result)
      assert(resize(result).fastEquals(result))
      val partitionFilter = FilterExec(IsNotNull(SparkPartitionID()), pipe)
      val guarded = wrap(partitionFilter)
      assert(resize(guarded).fastEquals(guarded))
      val pid = Alias(SparkPartitionID(), "pid")()
      val projected = wrap(ProjectExec(Seq(pid), pipe))
      assert(resize(projected).fastEquals(projected))
      val expanded = wrap(ExpandExec(Seq(Seq(pid.child)), Seq(pid.toAttribute), pipe))
      assert(resize(expanded).fastEquals(expanded))
      val generated = wrap(GenerateExec(Explode(CreateArray(Seq(pid.child))), Nil,
        outer = false, Seq(pid.toAttribute), pipe))
      assert(resize(generated).fastEquals(generated))
      val array = Alias(CreateArray(Seq(Literal(1))), "items")()
      val concat = Concat(Seq(array.child, array.toAttribute))
      val unknown = wrap(GenerateExec(Explode(concat), Nil, outer = false,
        Seq(pid.toAttribute), ProjectExec(Seq(array), pipe)))
      assert(resize(unknown).fastEquals(unknown))
      val distinct = wrap(GenerateExec(Explode(ArrayDistinct(array.toAttribute)), Nil,
        outer = false, Seq(pid.toAttribute), ProjectExec(Seq(array), pipe)))
      assert(resize(distinct).fastEquals(distinct))
    }
  }

  Seq("", "HAVING count(*) > 172").foreach { having =>
    test(s"local pipelined nested aggregation coalesces its intermediate GPU shuffle [$having]") {
      checkNestedShuffle(having)
    }
  }

  test("local pipelined nested aggregation coalesces across computed grouping keys") {
    checkNestedShuffle("HAVING count(*) > 172", "n % 5")
  }

  test("local pipelined nested aggregation coalesces below a rollup") {
    checkNestedShuffle("HAVING count(*) > 172", "n % 5", rollup = true)
  }

  test("local pipelined nested aggregation coalesces below stack") {
    checkNestedShuffle("HAVING count(*) > 172", "m",
      lateral = "LATERAL VIEW stack(2, n % 5, n % 7) vals AS m")
  }

  test("local pipelined nested aggregation coalesces below deduplicated arrays") {
    checkNestedShuffle("HAVING count(*) > 172", "n, m",
      lateral = "LATERAL VIEW explode(array_distinct(array(n % 5, n % 7, n % 5))) v AS m")
  }

  test("local pipelined nested aggregation coalesces below concatenated arrays") {
    checkNestedShuffle("HAVING count(*) > 172", "n, m",
      lateral = "LATERAL VIEW explode(concat(array(n % 5), array(n % 7, n % 3))) v AS m")
  }

  test("local pipelined nested aggregation coalesces below conditional arrays") {
    checkNestedShuffle("HAVING count(*) > 172", "n, m",
      lateral = "LATERAL VIEW explode(if(n % 2 = 0, array(n % 5, n % 7), array(n % 3))) v AS m")
  }

  test("local pipelined nested aggregation preserves positions in conditional arrays") {
    checkNestedShuffle("", "pos, m",
      lateral = "LATERAL VIEW posexplode(CASE WHEN n % 2 = 0 THEN array(1, 2) " +
        "WHEN n > 0 THEN array(3) END) v AS pos, m")
  }

  test("local pipelined nested aggregation coalesces below a fixed array explosion") {
    checkNestedShuffle("HAVING count(*) > 172", "m",
      lateral = "LATERAL VIEW explode(array(n % 5, n % 7)) vals AS m")
  }

  test("local pipelined nested aggregation coalesces below a folded literal array") {
    checkNestedShuffle("HAVING count(*) > 172", "n, m",
      lateral = "LATERAL VIEW explode(array(1, 2)) vals AS m")
  }

  test("local pipelined nested aggregation preserves positions below posexplode") {
    checkNestedShuffle("HAVING count(*) > 172", "pos, m",
      lateral = "LATERAL VIEW posexplode(array(n % 5, n % 7)) vals AS pos, m")
  }

  test("local pipelined nested aggregation coalesces below a map explosion") {
    checkNestedShuffle("HAVING count(*) > 172", "tag, m",
      lateral = "LATERAL VIEW explode(map(1, n % 5, 2, n % 7)) vals AS tag, m")
  }

  private def checkNestedShuffle(
      having: String,
      key: String = "n",
      rollup: Boolean = false,
      lateral: String = ""): Unit = {
    val conf = baseGpuConf("local[8]")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.shuffle.partitions", "3")
      .set("spark.rapids.sql.enabled", "false")
    // The local channel manager requires known widths. Expand reports unknown
    // partitioning, so exercise grouping sets with the GPU transport instead.
    if (rollup) {
      conf.set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
        .set("spark.shuffle.manager.incremental",
          "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
        .set("spark.rapids.shuffle.mode", "UCX")
        .set("spark.sql.shuffle.distributedPipelined.enabled", "true")
    } else {
      conf.set("spark.shuffle.manager.incremental",
        "org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager")
        .set("spark.sql.shuffle.localPipelined.enabled", "true")
    }
    withCustomSession(conf) { spark =>
      val grouping = if (rollup) s"ROLLUP($key)" else key
      def query = spark.sql(
        s"""SELECT $key, count(*) FROM
          |(SELECT id % 29 k, count(*) n FROM range(0, 5000, 1, 2) GROUP BY id % 29 $having)
          |$lateral GROUP BY $grouping""".stripMargin)
      val expected = query.collect().sortBy(_.toString)
      spark.conf.set("spark.rapids.sql.enabled", "true")
      val df = query
      assert(df.collect().sortBy(_.toString).sameElements(expected))
      val plan = df.queryExecution.executedPlan
      val widths = collectPipelinedExchanges(plan).map(_.outputPartitioning.numPartitions)
      assert(widths.contains(1), plan)
      assert(plan.outputPartitioning.numPartitions == 3, plan)
    }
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

  Seq(true, false).foreach { adaptive =>
    test(s"GPU scalar branches use one fact scan and preserve empty aggregates (AQE=$adaptive)") {
      checkScalarFusion(adaptive)
    }
  }

  private def checkScalarFusion(adaptive: Boolean): Unit = {
    val dir = Files.createTempDirectory(tmpRoot, "scalar-fusion")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", adaptive.toString)
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.range(1000).selectExpr("id k", "if(id % 5 = 0, null, id % 7) v").write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        spark.range(7).createOrReplaceTempView("other")
        def query = spark.sql(
          """SELECT (SELECT count(*) FROM facts WHERE k < 50) n,
            |(SELECT sum(k) FILTER (WHERE v > 2) FROM facts WHERE k < 250) filtered,
            |(SELECT count(*) FROM facts WHERE greatest(v, 1) < 2) floored,
            |(SELECT sum(k) FROM facts WHERE least(v, 5) > 4) capped,
            |(SELECT count(*) FROM facts WHERE coalesce(v, 0) < 2) filled,
            |(SELECT count(*) FROM facts WHERE v IN (1, 4)) hits,
            |(SELECT max(k) FROM facts WHERE k IN (1,2,3,4,5,6,7,8,9,10,11,12)) listed,
            |(SELECT sum(v) FROM facts WHERE k NOT IN (1,2,3,4,5,6,7,8,9,10,11,12)) excluded,
            |(SELECT bool_and(v > 1) FROM facts WHERE k < 20) above,
            |(SELECT bool_or(v < 3) FILTER (WHERE k > 2) FROM facts WHERE k < 50) below,
            |(SELECT bool_or(v IS NULL) FROM facts WHERE k > 1000) emptyFlag,
            |(SELECT bit_and(v) FROM facts WHERE k < 20) commonBits,
            |(SELECT bit_or(k) FILTER (WHERE v > 2) FROM facts WHERE k < 50) anyBits,
            |(SELECT bit_xor(v) FROM facts WHERE k > 1000) emptyBits,
            |(SELECT max(id) FROM other) unrelated,
            |(SELECT sum(v) FROM facts WHERE k > 1000) s,
            |(SELECT max(v) FROM facts WHERE k > 500) m""".stripMargin)
        val expected = query.collect().toList
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = query
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case f: GpuFileSourceScanExec => f }.size == 1, plan)
        assert(collect(plan) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
        }.nonEmpty, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  Seq(true, false).foreach { adaptive =>
    test(s"GPU partial aggregation precedes a wide dimension broadcast (AQE=$adaptive)") {
      checkPartialAggregation(adaptive)
    }
  }

  private def checkPartialAggregation(adaptive: Boolean): Unit = {
    val dir = Files.createTempDirectory(tmpRoot, "prejoin")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", adaptive.toString)
      .set("spark.sql.ansi.enabled", "false").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val data = dir.resolve("data").toString
        spark.range(20000).selectExpr("id % 10 fk", "id v",
          "cast(if(id % 5 = 0, null, id) AS INT) units",
          "cast(id % 53 AS DECIMAL(7,2)) price", "cast(id % 7 AS DECIMAL(7,2)) discount")
          .write.parquet(data)
        spark.read.parquet(data).createOrReplaceTempView("measures")
        spark.range(16).selectExpr("id % 8 pk", "cast(id % 3 as string) name")
          .createOrReplaceTempView("labels")
        def query = spark.sql(
          """SELECT /*+ BROADCAST(labels) */ name, sum(v), count(*), sum(price - discount),
            |bool_and(units > 1), bool_or(units > 19000) FILTER (WHERE v > 10000),
            |bit_and(units), bit_or(v), bit_xor(units), bit_xor(v) FILTER (WHERE v > 5000),
            |sum(least(greatest(units, 2), 50)), max(greatest(units, v)),
            |sum(v * (v - 1)), max(v + 1), sum(units * v), sum(coalesce(units, 1)),
            |sum(CASE WHEN v > 18000 THEN v ELSE 0 END), count(if(v < 50, v, null)),
            |sum(v) FILTER (WHERE coalesce(units, 0) * v > 50000),
            |count(*) FILTER (WHERE units + 2147483648L > 2147483650L),
            |sum(v) FILTER (WHERE units IN (1, 3, 5, NULL)),
            |count(*) FILTER (WHERE units NOT IN (1,2,3,4,5,6,7,8,9,10,11)),
            |sum(v) FILTER (WHERE v > 19000), count(*) FILTER (WHERE v <= 100)
            |FROM measures JOIN labels ON fk = pk GROUP BY name""".stripMargin)
        val expected = query.collect().toSet
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = query
        assert(df.collect().toSet == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case j: GpuBroadcastHashJoinExecBase if j.left.exists(
              _.isInstanceOf[com.nvidia.spark.rapids.GpuHashAggregateExec]) => j
        }.nonEmpty, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("single-column scalar masks keep Parquet pruning and skip redundant row filtering") {
    val dir = Files.createTempDirectory(tmpRoot, "scalar-masks")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.range(1000).selectExpr("if(id % 3 = 0, null, id) k").write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        def query(extra: String) = spark.sql(
          s"""SELECT (SELECT count(*) FROM facts WHERE k < 50 $extra) n,
             |(SELECT sum(k) FROM facts WHERE k > 1000 $extra) s,
             |(SELECT count(*) FROM facts WHERE k IN (5, 12, 60) $extra) hits,
             |(SELECT sum(k) FROM facts WHERE k NOT IN (5, 12, 60) $extra) excluded,
             |(SELECT count(*) FROM facts WHERE k <> 11 $extra) different,
             |(SELECT count(*) FROM facts WHERE (k < 5 OR k > 990) $extra) tails,
             |(SELECT max(k) FROM facts WHERE k BETWEEN 80 AND 150 $extra) m""".stripMargin)
        // Catalyst can drop the disjunction from the k > 1000 branch, so it
        // stays in the other masks. A shared exclusion must still filter the scan.
        val shared = "AND k NOT IN (1, 90, 1200)"
        Seq("", "AND (k < 10 OR k > 120)", shared).foreach { extra =>
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = query(extra).collect().toList
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val df = query(extra)
          assert(df.collect().toList == expected)
          val plan = df.queryExecution.executedPlan
          val scans = collect(plan) { case f: GpuFileSourceScanExec => f }
          assert(scans.size == 1 && scans.head.dataFilters.nonEmpty, plan)
          val filters = collect(plan) { case f: com.nvidia.spark.rapids.GpuFilterExec => f }
          assert(filters.nonEmpty == (extra == shared), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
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
        def query(rhs: String = "v", left: String = "HAVING sum(v) IS NOT NULL",
            right: String = "", on: String = "l.lk = r.rk"): DataFrame = spark.sql(
          s"""SELECT l.lk, l.lv, r.rk, r.rv FROM
             |(SELECT k AS lk, sum(v) AS lv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 1) x ON facts.d = x.d
             | GROUP BY k $left) l
             |JOIN (SELECT k AS rk, sum($rhs) AS rv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 2) y ON facts.d = y.d
             | GROUP BY k $right) r ON $on""".stripMargin)
        def nested(on: String, columns: String = "f.k, f.d, l.lk, l.lv, r.rk, r.rv",
            hint: String = ""): DataFrame =
          spark.sql(s"""SELECT $hint $columns FROM facts f
             |JOIN (SELECT k AS lk, sum(v) AS lv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 1) x ON facts.d = x.d
             | GROUP BY k HAVING sum(v) IS NOT NULL) l ON l.lk = f.k
             |JOIN (SELECT k AS rk, sum(v) AS rv FROM facts
             | LEFT SEMI JOIN (SELECT d FROM keys WHERE side = 2) y ON facts.d = y.d
             | GROUP BY k) r ON $on ORDER BY f.k, f.d""".stripMargin)
        val conditions = Seq("f.k = r.rk", "r.rk = f.k AND (l.lv > r.rv OR r.rv IS NULL)")
        val reference = conditions.map(on => nested(on).collect().toList)
        val pruned = "r.rv, f.k, l.lv, f.d"
        val projected = conditions.map(on => nested(on, pruned).collect().toList)
        assert(reference.head.size == 7 && reference.last.size == 6)
        val comparisons = Seq(
          "r.rk = l.lk AND (l.lv > r.rv OR r.rv IS NULL)",
          "l.lv >= r.rv AND l.lk = r.rk AND l.lv < r.rv + 2")
        val compared = comparisons.map { on =>
          query(on = on).collect().sortBy(_.getLong(0)).toList
        }
        assert(compared.map(_.map(_.getLong(0))) == Seq(Seq(1L, 2L), Seq(5L)))
        val original = query()
        val expected = original.collect().sortBy(_.getLong(0)).toList
        val having = Seq(("", ""), ("", "HAVING sum(v) > 0"),
          ("HAVING sum(v) > 4", "HAVING sum(v) IS NULL"))
        val totals = having.map { case (left, right) =>
          query(left = left, right = right).collect().sortBy(_.getLong(0)).toList
        }
        // Group 7 matches both sets but has only null values on the left.
        assert(totals.head.last.getLong(0) == 7L && totals.head.last.isNullAt(1))
        assert(totals.last.map(_.getLong(0)) == Seq(2L))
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
        having.zip(totals).foreach { case ((left, right), rows) =>
          val paired = query(left = left, right = right)
          assert(paired.collect().sortBy(_.getLong(0)).toList == rows)
          assert(collect(paired.queryExecution.executedPlan) {
            case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
          }.size == 1, paired.queryExecution.optimizedPlan)
        }
        comparisons.zip(compared).foreach { case (on, rows) =>
          val paired = query(on = on)
          assert(paired.collect().sortBy(_.getLong(0)).toList == rows)
          assert(collect(paired.queryExecution.executedPlan) {
            case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
          }.size == 1, paired.queryExecution.optimizedPlan)
        }
        // Equality within a disjunction does not guarantee matching groups.
        assert(!query(on = "l.lk = r.rk OR l.lv > r.rv").queryExecution.optimizedPlan
          .toString.contains("_set_mask"))
        // Preserve duplicates from the third input and residual join predicates.
        conditions.zip(reference).foreach { case (on, rows) =>
          val paired = nested(on)
          assert(paired.collect().toList == rows)
          assert(paired.queryExecution.optimizedPlan.toString.contains("_set_mask"))
        }
        // Column pruning removes the first summary key before the second join.
        conditions.zip(projected).foreach { case (on, rows) =>
          val paired = nested(on, pruned)
          assert(paired.collect().toList == rows)
          assert(paired.queryExecution.optimizedPlan.toString.contains("_set_mask"))
          assert(collect(paired.queryExecution.executedPlan) {
            case s: GpuFileSourceScanExec if s.output.exists(_.name == "v") => s
          }.size == 1)
        }
        // The shared join must retain the requested strategy on both inputs.
        val hinted = nested(conditions.last, pruned, "/*+ SHUFFLE_HASH(f, l, r) */")
        assert(hinted.collect().toList == projected.last)
        val optimized = hinted.queryExecution.optimizedPlan
        assert(optimized.toString.contains("_set_mask"), optimized)
        val strategies = optimized.collect {
          case Join(_, _, Inner, Some(cond), hint) if hint != JoinHint.NONE =>
            assert(cond.collect { case eq: EqualTo => eq }.size == 1, cond)
            hint
        }
        val shuffle = org.apache.spark.sql.catalyst.plans.logical.SHUFFLE_HASH
        assert(strategies.size == 1, optimized)
        assert(strategies.head.leftHint.exists(_.strategy.contains(shuffle)), optimized)
        assert(strategies.head.rightHint.exists(_.strategy.contains(shuffle)), optimized)
        Seq("SHUFFLE_HASH(l)", "SHUFFLE_HASH(l), BROADCAST(r)").foreach { hints =>
          val separate = nested(conditions.head, pruned, s"/*+ $hints */")
          assert(!separate.queryExecution.optimizedPlan.toString.contains("_set_mask"))
        }
        assert(!nested("f.d = r.rk", pruned).queryExecution.optimizedPlan.toString
          .contains("_set_mask"))
        assert(!nested("f.d = r.rk").queryExecution.optimizedPlan.toString.contains("_set_mask"))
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

  test("Partitioned builds keep a materialized shuffle only for matching keys") {
    import org.apache.spark.sql.execution.adaptive.LogicalQueryStage

    val dir = Files.createTempDirectory(tmpRoot, "partitioned-build")
    val conf = baseGpuConf("local[2]")
      .set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1k")
      .set("spark.sql.adaptive.maxShuffledHashJoinLocalMapThreshold", "1m")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "1m")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("probe").toString
        spark.range(1000000).write.parquet(path)
        val probe = spark.read.parquet(path).queryExecution.optimizedPlan
        val data = spark.range(10000).selectExpr("id", "id % 3 AS k")
        val build = data.repartition(4, data("id"))
        build.collect()
        val stages = collect(build.queryExecution.executedPlan) {
          case s: ShuffleQueryStageExec => s
        }
        assert(stages.size == 1 && stages.head.isMaterialized)
        val stage = LogicalQueryStage(build.queryExecution.optimizedPlan, stages.head)
        val eq = EqualTo(stage.output.head, probe.output.head)
        val join = Join(stage, probe, Inner, Some(eq), JoinHint.NONE)
        val hint = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
        def rewrite(j: Join): Option[Join] = PipelinedShuffleShims.keepPartitionedBuild(j)
        val expected = join.copy(hint = JoinHint(hint, None))
        assertResult(Some(expected))(rewrite(join))
        val swapped = join.copy(left = probe, right = stage)
        assertResult(Some(swapped.copy(hint = JoinHint(None, hint))))(rewrite(swapped))
        val renamed = Project(Seq(Alias(probe.output.head, "renamed")()), probe)
        val aliased = join.copy(right = renamed,
          condition = Some(EqualTo(stage.output.head, renamed.output.head)))
        assert(rewrite(aliased).contains(aliased.copy(hint = expected.hint)))

        def shuffledProbe(partitions: Int): Join = {
          val input = spark.range(50000).selectExpr("id", "id % 10000 AS nextKey")
          val df = input.repartition(partitions, input("id"))
          df.collect()
          val other = collect(df.queryExecution.executedPlan) {
            case s: ShuffleQueryStageExec => s
          }
          assert(other.size == 1)
          val right = LogicalQueryStage(df.queryExecution.optimizedPlan, other.head)
          join.copy(right = right, condition = Some(EqualTo(stage.output.head, right.output.head)))
        }
        val aligned = shuffledProbe(4)
        val misaligned = shuffledProbe(3)
        assert(rewrite(aligned).exists(_.hint == expected.hint))
        assert(rewrite(misaligned).isEmpty)

        def composite(size: Long, partitions: Int): LogicalQueryStage = {
          val input = spark.range(size).selectExpr("id", "id % 10000 AS k")
          val df = input.repartition(partitions, input("id"), input("k"))
          df.collect()
          val Seq(exchange) = collect(df.queryExecution.executedPlan) {
            case s: ShuffleQueryStageExec => s
          }
          LogicalQueryStage(df.queryExecution.optimizedPlan, exchange)
        }
        val pair = composite(10000, 4)
        def onPair(other: LogicalPlan): Join = {
          val first = EqualTo(pair.output.head, other.output.head)
          val second = EqualTo(other.output.last, pair.output.last)
          join.copy(left = pair, right = other, condition = Some(And(first, second)))
        }
        val both = onPair(composite(50000, 4))
        assertResult(Some(both.copy(hint = expected.hint)))(rewrite(both))
        val And(firstKey, secondKey) = both.condition.get
        assert(rewrite(both.copy(condition = Some(And(secondKey, firstKey)))).isEmpty)
        assert(rewrite(both.copy(condition = Some(firstKey))).isEmpty)
        assert(rewrite(onPair(composite(50000, 3))).isEmpty)
        assert(rewrite(onPair(aligned.right)).isEmpty)
        val scan = Project(Seq(probe.output.head, Alias(probe.output.head, "k")()), probe)
        assert(rewrite(onPair(scan)).isEmpty)

        // Leave small builds to adaptive broadcast selection.
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1m")
        assert(rewrite(join).isEmpty)
        assert(rewrite(both).isEmpty)
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1k")

        def chain(lookup: LogicalPlan): Join = {
          val first = Join(probe, lookup, Inner,
            Some(EqualTo(probe.output.head, lookup.output.head)), JoinHint.NONE)
          val keys = Project(Seq(probe.output.head, lookup.output.last), first)
          join.copy(right = keys, condition = Some(EqualTo(stage.output.head, lookup.output.last)))
        }
        val chained = chain(aligned.right)
        val key = chained.condition.get
        val residual = Not(EqualTo(stage.output.last, probe.output.head))
        Seq(key, And(key, residual), And(residual, key)).foreach { condition =>
          val filtered = chained.copy(condition = Some(condition))
          assertResult(Some(filtered.copy(hint = expected.hint)))(rewrite(filtered))
        }
        assert(rewrite(chain(misaligned.right)).isEmpty)
        assert(rewrite(chained.copy(condition = Some(eq))).isEmpty)
        assert(rewrite(chained.copy(condition = Some(And(key, residual.child)))).isEmpty)

        val tiny = spark.range(10)
        val filtered = spark.range(20).join(tiny.hint("broadcast"), Seq("id"), "left_semi")
        filtered.collect()
        val broadcasts = collect(filtered.queryExecution.executedPlan) {
          case b: BroadcastQueryStageExec => b
        }
        assert(broadcasts.size == 1)
        def semi(input: LogicalPlan): Join = Join(probe, input, LeftSemi,
          Some(EqualTo(probe.output.head, input.output.head)), JoinHint.NONE)
        val broadcast = LogicalQueryStage(tiny.queryExecution.optimizedPlan, broadcasts.head)
        assert(rewrite(join.copy(right = semi(broadcast))).exists(_.hint == expected.hint))
        assert(rewrite(join.copy(right = semi(aligned.right))).isEmpty)
        assert(rewrite(expected).isEmpty)
        assert(rewrite(join.copy(joinType = LeftOuter)).isEmpty)
        assert(rewrite(join.copy(condition =
          Some(EqualTo(stage.output.last, probe.output.head)))).isEmpty)
        spark.conf.set("spark.sql.adaptive.maxShuffledHashJoinLocalMapThreshold", "1k")
        assert(rewrite(join).isEmpty)
        spark.conf.set("spark.sql.adaptive.maxShuffledHashJoinLocalMapThreshold", "1m")
        spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
        assert(rewrite(join).isEmpty)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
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
          spark.sql(s"SELECT k, g, cast(v AS DECIMAL(7,2)) v FROM VALUES $rows AS t(k,g,v)")
            .repartition(3).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("first_branch", "(1,0,1.0),(1,0,1.0),(2,NULL,NULL),(NULL,1,5.0)")
        input("second_branch", "(1,1,2.0),(2,NULL,NULL),(NULL,1,-1.0),(3,1,6.0)")
        def query(sum: String): DataFrame = spark.sql(
          s"""SELECT k, sum(total), count(*), count(total) FROM (
             |SELECT k, sum(v) total FROM first_branch GROUP BY k UNION ALL
             |SELECT k, $sum total FROM second_branch GROUP BY k)
             |GROUP BY k ORDER BY k LIMIT 10""".stripMargin)
        def composite(count: String, groups: String = "k, g"): DataFrame = spark.sql(
          s"""SELECT id, bucket, sum(total), sum(n), count(*) FROM (
             |SELECT k AS id, g AS bucket, sum(v) total, count(*) n
             |FROM first_branch GROUP BY k, g UNION ALL
             |SELECT k AS other, g AS label, sum(v) total, $count n
             |FROM second_branch GROUP BY $groups)
             |GROUP BY id, bucket ORDER BY id, bucket LIMIT 10""".stripMargin)
        val pairs = composite("count(*)").collect().toList
        assert(pairs.map(_.getLong(3)) == List(2L, 2L, 1L, 2L, 1L))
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
        val aliased = spark.sql(
          """SELECT id, sum(total), count(*), count(total) FROM (
            |SELECT k AS id, sum(v) total FROM first_branch GROUP BY k UNION ALL
            |SELECT k AS other, sum(v) total FROM second_branch GROUP BY k)
            |GROUP BY id ORDER BY id LIMIT 10""".stripMargin)
        assert(aliased.collect().toList == expected)
        val streams = collectPipelinedExchanges(aliased.queryExecution.executedPlan)
        assert(streams.size == 1 && streams.head.output.exists(_.name == "_source_group"))
        val grouped = composite("count(*)")
        assert(grouped.collect().toList == pairs)
        val groupedPlan = grouped.queryExecution.executedPlan
        val shuffles = collectPipelinedExchanges(groupedPlan)
        assert(shuffles.size == 1, groupedPlan)
        assert(shuffles.head.output.exists(_.name == "_source_group"), groupedPlan)
        assert(!composite("count(v)").queryExecution.optimizedPlan.toString
          .contains("_source_group"))
        assert(!composite("count(*)", "g, k").queryExecution.optimizedPlan.toString
          .contains("_source_group"))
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

  test("Terminal window shares the group shuffle only for compatible distributions") {
    val dir = Files.createTempDirectory(tmpRoot, "window-groups")
    val conf = baseGpuConf("local[2]")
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
          // With two exchanges the independent small-stage rule coalesces the
          // tiny intermediate aggregate. The window still requires its own shuffle.
          val expectedWidths = if (strict || !coalesce) Seq(16, 1) else Seq(16)
          assert(shuffles.map(_.outputPartitioning.numPartitions) == expectedWidths, plan)
          assert(plan.toString.contains("GpuHashAggregate"), plan)
          assert(plan.toString.contains("GpuWindow"), plan)
          val bounded = lookup()
          assert(bounded.collect().toList == lookupRows)
          val executed = bounded.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(executed).map(_.outputPartitioning.numPartitions)
          assert(widths == (if (strict || !coalesce) Seq(16, 1) else Seq(4)), executed)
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
        val nullable = "sum(price * qty)"
        val expectedNullable = query(nullable).collect().toList.sortBy(_.toString)
        assert(expectedNullable.exists(_.isNullAt(4)))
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
        val nullableMask = withMasks(masks.take(3) :+ Literal.create(null, LongType))
        assert(nullableMask.output(mask) == base.output(mask))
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
        spark.conf.set("spark.cudf.sql.expand.prefixSum.enabled", "true")
        Seq(value -> expected, nullable -> expectedNullable).foreach { case (expr, rows) =>
          val reduced = query(expr)
          assert(reduced.collect().toList.sortBy(_.toString) == rows)
          val executed = reduced.queryExecution.executedPlan
          assert(collect(executed) {
            case e: com.nvidia.spark.rapids.GpuExpandExec if e.reducePrefixes => e
          }.size == 1, executed)
          assert(collect(executed) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
          }.size == 1, executed)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Frequency shuffle counts all pairs without transporting a partial row count") {
    val dir = Files.createTempDirectory(tmpRoot, "frequency")
    val conf = baseGpuConf("local[2]")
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
        spark.conf.set("spark.rapids.sql.enabled", "true")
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

        // Three distinct labels reserve two low bits. Exercise both endpoints
        // of the remaining positive Int range and repeated occurrences.
        spark.conf.set("spark.rapids.sql.enabled", "false")
        table("facts", """(-2L,0L),(-2L,0L),(-1L,0L),(-1L,0L),(0L,536870911L),
          |(0L,536870911L),(0L,536870912L),(0L,536870912L),(0L,-1L),(0L,-1L),
          |(1L,0L),(1L,0L),(NULL,1L),(0L,NULL) AS f(k,id)""".stripMargin)
        def check(name: String, rows: String, packed: Boolean, upper: Long = 536870911L,
            result: String = "id"): Unit = {
          spark.conf.set("spark.rapids.sql.enabled", "false")
          table(name, s"$rows AS d(dk,label)")
          def pairs(): DataFrame = spark.sql(
            s"""SELECT /*+ BROADCAST(d) */ $result, count(*) n FROM facts
               |JOIN $name d ON k = dk WHERE id BETWEEN 0 AND $upper
               |AND k BETWEEN -2 AND 0 GROUP BY id,label HAVING count(*) > 1""".stripMargin)
          val cpu = pairs().collect().toList.sortBy(_.toString)
          assert(cpu.nonEmpty)
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val df = pairs()
          assert(df.collect().toList.sortBy(_.toString) == cpu, name)
          val plan = df.queryExecution.executedPlan
          val shuffles = collectPipelinedExchanges(plan)
          assert(shuffles.size == 1, plan)
          assert((shuffles.head.output.size == 1) == packed, plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
        val dense = "(0L,11),(-2L,13),(-1L,12)"
        check("dense", dense, packed = true)
        check("overflow", dense, packed = false, upper = 536870912L)
        check("returned", dense, packed = false, result = "id,label")
        check("duplicate", dense + ",(-1L,14)", packed = false)
        check("sameLabel", "(0L,11),(-2L,11),(-1L,12)", packed = false)
        check("nullLabel", "(0L,11),(-2L,NULL),(-1L,12)", packed = false)
        check("sparse", "(0L,11),(-2L,13)", packed = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Terminal lookup groups coalesce only when the entire tuple comes from the build") {
    val dir = Files.createTempDirectory(tmpRoot, "lookup-groups")
    val conf = baseGpuConf("local[2]")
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
        for (coalesce <- Seq(true, false); (keys, rows) <- cases.zip(expected)) {
          spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", coalesce)
          val df = query(keys)
          assert(df.collect().toList == rows)
          val plan = df.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(plan).map(_.outputPartitioning.numPartitions)
          assert(widths == Seq(if (coalesce && keys == "label") 1 else 2), plan)
          assert(plan.toString.contains("GpuHashAggregate"), plan)
          assert(!plan.toString.contains("GpuCpuBridgeExpression"), plan)
        }
        // When grouping by build attributes, the probe-side partial is
        // pushed below the join. A window after the final aggregate can
        // share the single reducer, including for null and repeated labels.
        def windowQuery(keys: String): DataFrame = spark.sql(
          s"""SELECT /*+ BROADCAST(labels) */ $keys, count(amount) AS total,
             |sum(count(amount)) OVER (PARTITION BY label) AS overall FROM sales
             |JOIN labels ON k = dk GROUP BY $keys
             |ORDER BY total DESC, $keys LIMIT 10""".stripMargin)
        val windowKeys = Seq("label,dk", "label,amount")
        spark.conf.set("spark.rapids.sql.enabled", "false")
        val windowRows = windowKeys.map(k => windowQuery(k).collect().toList)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for (enabled <- Seq(true, false); (keys, rows) <- windowKeys.zip(windowRows)) {
          spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", enabled)
          val df = windowQuery(keys)
          assert(df.collect().toList == rows)
          val plan = df.queryExecution.executedPlan
          val widths = collectPipelinedExchanges(plan).map(_.outputPartitioning.numPartitions)
          val expectedWidths = if (enabled && keys == "label,dk") Seq(1) else Seq(2, 1)
          assert(widths == expectedWidths, plan)
          assert(plan.toString.contains("GpuWindow"), plan)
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
      .set("spark.cudf.sql.expand.prefixSum.enabled", "true")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).repartition(2).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("dims", """SELECT *, CASE k WHEN 1 THEN 'red' WHEN 2 THEN '桃'
          |ELSE NULL END AS label FROM VALUES (1L, -128L, -32768L, 32768L, 'headABCtail'),
          |(2L, 127L, 32767L, -32769L, 'headZBCtail'), (3L, NULL, 128L, 1L, NULL),
          |(3L, 0L, -129L, 1L, 'headABXtail') AS d(k, small, medium, wide, code)""".stripMargin)
        table("facts", """SELECT id % 4 AS fk, 'x' AS cat, CAST(id AS DECIMAL(7,2)) p,
          |id AS qty FROM range(32)""".stripMargin)
        def query(dim: String = "dims"): DataFrame = spark.sql(
          s"""SELECT * FROM (SELECT *, rank() OVER (PARTITION BY cat ORDER BY total DESC) r
             |FROM (SELECT /*+ BROADCAST(d) */ cat, small, medium, wide, label, code,
             |sum(coalesce(p * qty, 0.00)) total FROM facts JOIN $dim d ON fk = k
             |GROUP BY ROLLUP(cat,small,medium,wide,label,code))) WHERE r <= 100""".stripMargin)
        table("mixed", """SELECT k, small, medium, wide, label,
          |IF(k = 2L, concat(code, 'x'), code) code FROM dims""".stripMargin)
        // Repeated labels span multiple dictionary slices. Check the global limit
        // both at capacity and with one extra label.
        val dimensions = Seq("bounded", "overBound", "uniqueLabels", "sameLabel", "sameId",
          "largeId")
        dimensions.foreach { name =>
          val rows = if (name == "bounded" || name == "overBound") 65537 else 2048
          val key = name match {
            case "uniqueLabels" =>
              "CASE id WHEN 2046 THEN -2147483648L WHEN 2047 THEN 2147483647L ELSE id END"
            case "sameId" => "IF(id = 2047, 2L, id)"
            case "largeId" => "IF(id = 2047, 2147483648L, id)"
            case _ => "id"
          }
          val value = name match {
            case "bounded" => "id % 1024"
            case "overBound" => "IF(id = 65536, 1024L, id % 1024)"
            case "sameLabel" => "IF(id = 2047, 2L, id)"
            case _ => "id"
          }
          table(name, s"""SELECT $key k, 1L small, 2L medium, 3L wide,
            |CASE WHEN id < 2 THEN NULL WHEN $value = 3 THEN ''
            |ELSE concat('桃', cast($value AS STRING)) END label,
            |'headABCtail' code FROM range($rows)""".stripMargin)
        }
        val reference = dimensions.map(name => query(name).collect().toList.sortBy(_.toString))
        val cpu = query()
        val expected = cpu.collect().toList.sortBy(_.toString)
        val mixedRows = query("mixed").collect().toList.sortBy(_.toString)
        assert(expected.exists(r => !r.isNullAt(3) && r.getLong(3) == -32769L))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = query()
        assert(gpu.schema == cpu.schema)
        assert(gpu.collect().toList.sortBy(_.toString) == expected)
        val plan = gpu.queryExecution.executedPlan
        val expanded = collect(plan) { case e: com.nvidia.spark.rapids.GpuExpandExec => e }
        assert(expanded.size == 1, plan)
        assert(expanded.head.reducePrefixes, plan)
        val keys = expanded.head.output.map(a => a.name -> a.dataType).toMap
        assert(keys.get("_compact_small").contains(org.apache.spark.sql.types.ByteType), plan)
        assert(keys.get("_compact_medium").contains(org.apache.spark.sql.types.ShortType), plan)
        assert(keys.get("wide").contains(LongType), plan)
        assert(keys.get("_dict_label").contains(org.apache.spark.sql.types.ByteType), plan)
        assert(keys.get("_compact_code").contains(StringType), plan)
        assert(!plan.toString.contains("GpuCpuBridgeExpression"))
        val mixed = query("mixed")
        assert(mixed.collect().toList.sortBy(_.toString) == mixedRows)
        val mixedPlan = mixed.queryExecution.executedPlan
        assert(!mixedPlan.toString.contains("_compact_code"), mixedPlan)
        assert(mixedPlan.toString.contains("_compact_small"), mixedPlan)
        dimensions.zip(reference).foreach { case (name, rows) =>
          val result = query(name)
          assert(result.collect().toList.sortBy(_.toString) == rows, name)
          val executed = result.queryExecution.executedPlan
          val limits = collect(executed) {
            case w: com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec => w
          }
          assert(limits.exists(_.output.exists(_.name == "_lookup_label")) ==
            (name == "uniqueLabels"), executed)
          assert(limits.exists(_.output.exists(_.name == "_dict_label")) ==
            (name == "bounded"), executed)
          assert(!executed.toString.contains("GpuCpuBridgeExpression"), executed)
        }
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

  test("A dense broadcast domain exposes exact keys to Parquet Bloom filters") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-in")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set(RapidsConf.ENABLE_BROADCAST_PARQUET_IN.key, "true")
    try {
      withCustomSession(conf) { spark =>
        import spark.implicits._
        val probePath = dir.resolve("probe").toString
        val buildPath = dir.resolve("build").toString
        // The CPU writer can emit Parquet Bloom filters. Enable the GPU for the query.
        spark.conf.set("spark.rapids.sql.enabled", "false")
        spark.range(-4, 68).write.option("parquet.bloom.filter.enabled#id", "true")
          .parquet(probePath)
        spark.range(0, 64).selectExpr("id % 32 AS k").write.parquet(buildPath)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val probe = spark.read.parquet(probePath)
        val build = spark.read.parquet(buildPath).hint("broadcast")
        val df = probe.join(build, $"id" === $"k", "left_semi")
        assert(df.collect().map(_.getLong(0)).sorted.toList == (0L until 32L).toList)
        val plan = df.queryExecution.executedPlan
        val predicates = collect(plan) { case s: GpuFileSourceScanExec => s.dataFilters }.flatten
        val keys = predicates.collect {
          case i: org.apache.spark.sql.catalyst.expressions.In =>
            i.list.collect { case Literal(v: Long, _) => v }
        }
        assert(keys.exists(_.sorted == (0L until 32L).toList), plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Merged scan ranges preserve nulls, gaps, residuals and long endpoints") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, GreaterThanOrEqual,
      LessThanOrEqual, Or}
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.compactScanRanges
    import org.apache.spark.sql.types.LongType

    val key = AttributeReference("k", LongType)()
    val other = AttributeReference("v", LongType)()
    def interval(l: Long, h: Long, attr: AttributeReference = key) =
      And(GreaterThanOrEqual(attr, Literal(l)), LessThanOrEqual(attr, Literal(h)))
    val left = interval(Long.MinValue, -1)
    val mid = interval(0, 3)
    val right = interval(4, Long.MaxValue)
    val union = Or(right, Or(And(IsNotNull(key), left), mid))
    val expected = And(IsNotNull(key), interval(Long.MinValue, Long.MaxValue))
    assert(compactScanRanges(union).contains((expected, true)))
    assert(compactScanRanges(And(IsNotNull(key), union)).contains((expected, true)))
    val extra = GreaterThan(other, Literal(0L))
    assert(compactScanRanges(And(extra, union)).contains((expected, false)))
    assert(compactScanRanges(Or(left, Or(mid, And(extra, right)))).contains((expected, false)))
    assert(compactScanRanges(Or(left, Or(mid, interval(5, 6)))).isEmpty)
    assert(compactScanRanges(Or(left, Or(mid, interval(4, 6, other)))).isEmpty)
    assert(compactScanRanges(Or(left, Or(mid, interval(4, 3)))).isEmpty)
    assert(compactScanRanges(Or(left, Or(mid, Not(right)))).isEmpty)
    assert(compactScanRanges(Or(left, mid)).isEmpty)
    assert(compactScanRanges(And(Not(extra), union)).isEmpty)
  }

  test("Merged scan ranges retain branch-specific filters on the GPU") {
    val dir = Files.createTempDirectory(tmpRoot, "merged-ranges")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set(RapidsConf.COMPACT_SCAN_RANGES.key, "true")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("values").toString
        spark.sql("SELECT * FROM VALUES (NULL, 0), (0, NULL), (0, 1), (2, 2), (4, 3), " +
          "(5, 2), (5, 3), (6, 3) AS t(k, v)").write.parquet(path)
        val input = spark.read.parquet(path)
        val selected = input.filter("(k BETWEEN 0 AND 1 AND v = 1) OR " +
          "(k BETWEEN 2 AND 3 AND v = 2) OR (k BETWEEN 4 AND 5 AND v = 3)")
        val result = selected.groupBy("v").count()
        assert(result.collect().sortBy(_.getInt(0)).toList ==
          List(Row(1, 1L), Row(2, 1L), Row(3, 2L)))
        val plan = result.queryExecution.executedPlan
        assert(collect(plan) {
          case f @ (_: com.nvidia.spark.rapids.GpuFilterExec |
                    _: com.nvidia.spark.rapids.GpuFilterProjectExec) => f
        }.size >= 2, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A sparse broadcast prunes scan ranges without a separate Bloom aggregate") {
    val dir = Files.createTempDirectory(tmpRoot, "sparse-broadcast")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val probe = dir.resolve("probe").toString
        val build = dir.resolve("build").toString
        spark.range(10000).write.parquet(probe)
        spark.range(100).selectExpr("if(id < 50, id, id + 9900) k").write.parquet(build)
        val df = spark.read.parquet(probe).join(
          spark.read.parquet(build).hint("broadcast"), org.apache.spark.sql.functions.col("id") ===
            org.apache.spark.sql.functions.col("k"))
        val expected = (0L until 50L) ++ (9950L until 10000L)
        assert(df.collect().map(_.getLong(0)).sorted.toSeq == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) {
          case f: GpuFileSourceScanExec if f.dataFilters.exists(
              _.isInstanceOf[org.apache.spark.sql.catalyst.expressions.Or]) => f
        }.nonEmpty, plan)
        assert(!plan.toString.contains("bloom_filter_agg"), plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Small broadcast scans coalesce once below the size bound and preserve duplicates") {
    import org.apache.spark.sql.execution.{CoalesceExec, FileSourceScanExec}
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
      .coalesceSmallBroadcastScan

    val dir = Files.createTempDirectory(tmpRoot, "small-build")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.files.minPartitionNum", "16")
      .set("spark.sql.files.openCostInBytes", "128")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("build").toString
        spark.range(0, 64, 1, 4).selectExpr("id % 16 AS k", "id AS v").write.parquet(path)
        val build = spark.read.parquet(path).filter("k < 4").selectExpr("k", "v + 1 AS x")
        val plan = build.queryExecution.sparkPlan
        assert(coalesceSmallBroadcastScan(plan) eq plan)
        spark.conf.set(RapidsConf.COALESCE_SMALL_BROADCAST_SCAN.key, "true")
        val collapsed = coalesceSmallBroadcastScan(plan)
        assert(collapsed == CoalesceExec(1, plan))
        assert(coalesceSmallBroadcastScan(collapsed) eq collapsed)
        val scan = plan.collectFirst { case f: FileSourceScanExec => f }.get
        assert(scan.getTagValue(GpuFileSourceScanExec.singleTaskBroadcast).isEmpty)
        assert(scan.inputRDD.getNumPartitions > 1)
        val fs = scan.relation
        for (bytes <- Seq(0L, 32L * 1024 * 1024)) {
          val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
            override def sizeInBytes: Long = bytes
          }
          val other = scan.copy(relation = fs.copy(location = index)(fs.sparkSession))
          assert(coalesceSmallBroadcastScan(other) eq other)
        }
        val probe = spark.range(16).selectExpr("id AS k")
        val joined = probe.join(build.hint("broadcast"), Seq("k"))
        val expected = (0L until 64).filter(_ % 16 < 4).map(i => Row(i % 16, i + 1))
        assert(joined.collect().sortBy(_.getLong(1)).toList == expected.toList)
        val executed = joined.queryExecution.executedPlan
        val reads = collect(executed) {
          case g: GpuFileSourceScanExec => g.inputRDD.getNumPartitions
        }
        assert(reads == Seq(1), executed)
        assert(collect(executed) {
          case c: com.nvidia.spark.rapids.GpuCoalesceExec => c
        }.nonEmpty, executed)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Hybrid scan prunes the gap between fragmented broadcast key clusters") {
    checkHybridPruning(Seq(100000L))
  }

  test("Hybrid scan prunes despite a broadcast outlier outside the probe range") {
    checkHybridPruning(Seq(1L << 40))
  }

  test("Hybrid scan prunes between two distant broadcast outliers") {
    checkHybridPruning(Seq(1L << 40, -(1L << 40)))
  }

  test("Hybrid scan prunes between clusters sharing a coarse broadcast prefix") {
    checkHybridPruning(Seq(1L << 40, -(1L << 40)), split = true)
  }

  test("Hybrid scan prunes between clusters with several distant outliers") {
    val far = 1L << 40
    checkHybridPruning(Seq(far, far - 1, -far, -far + 1), split = true)
  }

  test("Hybrid scan prunes inside a single Bloom prefix beyond the distinct key limit") {
    val far = 1L << 40
    checkHybridPruning(Seq(far, far - 1, -far, -far + 1), split = true, size = 6000)
  }

  test("Hybrid scan prunes between adjacent occupied Bloom prefixes") {
    val far = 1L << 22
    checkHybridPruning(Seq(far, far - 1, -far, -far + 1), split = true, size = 6000)
  }

  test("Hybrid scan prunes a gap obscured by a third cluster in the same prefix") {
    val far = 1L << 40
    checkHybridPruning(Seq(far, far - 1, -far, -far + 1, 262144L), split = true, size = 6000)
  }

  test("Hybrid scan prunes between long runs with multiple interior outliers") {
    val far = 1L << 40
    val edges = Seq(far, far - 1, -far, -far + 1, 262144L, 1048576L)
    checkHybridPruning(edges, split = true, size = 6000)
  }

  test("Hybrid scan prunes gaps without dropping overlapping broadcast matches") {
    val far = 1L << 40
    val edges = Seq(far, far - 1, -far, -far + 1, 262144L, 1048576L)
    checkHybridPruning(edges ++ (100L until 300L), split = true, size = 6000)
  }

  test("Hybrid scan prunes gaps when duplicate keys alternate between previous runs") {
    val far = 1L << 40
    val edges = Seq(far, far - 1, -far, -far + 1, 262144L, 1048576L)
    val repeats = Seq.fill(10)(Seq(100L, 98000L)).flatten
    checkHybridPruning(edges ++ repeats, split = true, size = 6000)
  }

  test("Hybrid scan prunes when later keys extend both earlier clusters") {
    val far = 1L << 40
    val edges = Seq(far, far - 1, -far, -far + 1, 262144L, 1048576L)
    val tails = (0L until 20L).flatMap(i => Seq(3000L + i, 96999L - i))
    checkHybridPruning(edges ++ tails, split = true, size = 6000)
  }

  private def checkHybridPruning(
      edges: Seq[Long],
      split: Boolean = false,
      size: Int = 160): Unit = {
    val dir = Files.createTempDirectory(tmpRoot, "hybrid-broadcast")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.cudf.sql.metrics.level", "DEBUG")
      .set("spark.cudf.sql.reader.chunked", "false")
      .set("spark.cudf.sql.format.parquet.reader.type", "PERFILE")
      .set("spark.cudf.sql.format.parquet.hybridScan.enabled", "true")
      .set("spark.cudf.sql.test.format.parquet.hybridScan.failOnFallback", "true")
    try {
      withCustomSession(conf) { spark =>
        val probe = dir.resolve("probe").toString
        val build = dir.resolve("build").toString
        spark.range(0, 100001, 1, 8).write.parquet(probe)
        import spark.implicits._
        val half = size / 2
        val clusters = (0L until size).map { i =>
          if (split) i + (i / half) * (100000 - size) else i / 10 * 1000 + i % 10
        }
        val buildKeys = clusters ++ edges
        buildKeys.toDF("k").write.parquet(build)
        val df = spark.sql(
          s"""SELECT /*+ BROADCAST(b) */ id FROM parquet.`$probe` p
             |JOIN parquet.`$build` b ON p.id = b.k""".stripMargin)
        val keys = buildKeys.filter(k => k >= 0 && k <= 100000L)
        assert(df.collect().map(_.getLong(0)).sorted.toSeq == keys.sorted)
        val plan = df.queryExecution.executedPlan
        val pruned = collect(plan) {
          case f: GpuFileSourceScanExec =>
            f.metrics(GpuMetric.ROW_GROUPS_PRUNED_BY_STATS).value
        }
        assert(pruned.sum > 0, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Sparse broadcast runs retain gaps at both long endpoints and bound predicate size") {
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.compactBroadcastRuns
    val lo = Long.MinValue
    val hi = Long.MaxValue
    assert(compactBroadcastRuns(Seq(hi, -1L, 0L, lo, lo, 2L, hi - 1L)) ==
      Seq((lo, lo), (-1L, 0L), (2L, 2L), (hi - 1L, hi)))
    assert(compactBroadcastRuns(Seq(0L, 2L, 4L, 6L, 8L)).isEmpty)
    assert(compactBroadcastRuns(Nil).isEmpty)
  }

  test("An exact broadcast filter preserves inner join multiplicity and semi membership") {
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
            duplicate: Boolean = true, size: Int = 64): Unit = {
          val path = dir.resolve(name).toString
          val values = spark.range(if (duplicate) size + 1L else size.toLong)
            .selectExpr(s"id % $size AS k")
          val data = if (gap) values.filter($"k" =!= 7L) else values
          data.write.parquet(path)
          val build = spark.read.parquet(path).hint("broadcast")
          val df = probe.join(build, $"id" === $"k", joinType).select("id")
          val domain = dense.take(size)
          val keys = (if (duplicate) 0L :: domain else domain).filterNot(k => gap && k == 7L)
          val expected = if (joinType == "left_semi") keys.distinct else keys
          assert(df.collect().map(_.getLong(0)).sorted.toList == expected.sorted)
          val plan = df.queryExecution.executedPlan
          val joins = collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }
          assert(joins.isEmpty == elided, s"$name:\n$plan")
          assert(collect(plan) { case f: com.nvidia.spark.rapids.GpuFilterExec => f }.nonEmpty)
        }
        check("duplicate", "inner", gap = false, elided = false)
        check("semi", "left_semi", gap = false, elided = true)
        check("gap", "left_semi", gap = true, elided = true)
        check("duplicateGap", "inner", gap = true, elided = false)
        check("small", "inner", gap = true, elided = true, duplicate = false, size = 16)
        check("smallDup", "inner", gap = true, elided = false, size = 16)
        check("unique", "inner", gap = false, elided = true, duplicate = false)
        check("missing", "inner", gap = true, elided = true, duplicate = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Exact broadcast membership survives a probe join with duplicate matches") {
    val dir = Files.createTempDirectory(tmpRoot, "broadcast-chain")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val probe = dir.resolve("probe").toString
        val payload = dir.resolve("payload").toString
        val keys = dir.resolve("keys").toString
        spark.range(100).selectExpr("id", "id % 4 AS k").write.parquet(probe)
        spark.range(8).selectExpr("id AS value", "id % 4 AS k").write.parquet(payload)
        spark.range(64).filter("id <> 17").write.parquet(keys)
        val df = spark.sql(
          s"""SELECT /*+ BROADCAST(d, b) */ p.id AS item, d.value
             |FROM parquet.`$probe` p
             |JOIN parquet.`$payload` d ON p.k = d.k
             |JOIN parquet.`$keys` b ON p.id = b.id""".stripMargin)
        val actual = df.collect().map(r => (r.getLong(0), r.getLong(1))).sorted.toList
        val expected = (0L until 64L).filterNot(_ == 17L).flatMap { id =>
          Seq((id, id % 4), (id, id % 4 + 4))
        }
        assert(actual == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case j: GpuBroadcastHashJoinExecBase => j }.size == 1, plan)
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

  test("Filtered global reductions restrict shared keys without dropping empty groups") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Max
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", IntegerType)()
    val input = LocalRelation(key, value)
    val first = EqualTo(key, Literal(1))
    val second = EqualTo(key, Literal(2))
    def peak(condition: Expression): Alias =
      Alias(Max(value).toAggregateExpression().copy(filter = Some(condition)), "peak")()
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)

    val agg = Aggregate(Nil, Seq(peak(first), peak(second), peak(first)), input)
    val expected = agg.copy(child = Filter(In(key, Seq(Literal(1), Literal(2))), input))
    assert(rewrite(agg) == expected)
    assert(rewrite(expected) == expected)
    val grouped = agg.copy(groupingExpressions = Seq(key))
    assert(rewrite(grouped) == grouped)

    val unfiltered = Alias(Max(value).toAggregateExpression(), "all")()
    val computed = Alias(Max(SparkPartitionID()).toAggregateExpression()
      .copy(filter = Some(second)), "partition")()
    Seq(unfiltered, computed, peak(EqualTo(value, Literal(1))), peak(IsNull(key)),
        peak(EqualTo(key, Literal.create(null, IntegerType)))).foreach { other =>
      val mixed = agg.copy(aggregateExpressions = Seq(peak(first), other))
      assert(rewrite(mixed) == mixed)
    }
  }

  test("Conditional global reductions prune only rows that contribute null to every result") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, CaseWhen, Expression, If}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max, Min}
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", IntegerType)()
    val input = LocalRelation(key, value)
    val first = EqualTo(key, Literal(1))
    val second = EqualTo(key, Literal(2))
    val missing = Literal.create(null, IntegerType)
    def peak(e: Expression): Alias = Alias(Max(e).toAggregateExpression(), "peak")()
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)

    val n = Alias(Count(Seq(CaseWhen(Seq(first -> Literal(1))))).toAggregateExpression(), "n")()
    val low = Alias(Min(If(second, value, missing)).toAggregateExpression(), "low")()
    val high = peak(CaseWhen(Seq(first -> value), Some(missing)))
    val filtered = Alias(Max(value).toAggregateExpression().copy(filter = Some(second)), "v")()
    val agg = Aggregate(Nil, Seq(n, low, high, filtered), input)
    val expected = agg.copy(child = Filter(In(key, Seq(Literal(1), Literal(2))), input))
    assert(rewrite(agg) == expected)
    assert(rewrite(expected) == expected)
    val grouped = agg.copy(groupingExpressions = Seq(key))
    assert(rewrite(grouped) == grouped)

    Seq(If(first, value, Literal(0)), CaseWhen(Seq(first -> value), Some(Literal(0))),
        CaseWhen(Seq(first -> value, second -> value)), If(first, SparkPartitionID(), missing),
        If(EqualTo(value, Literal(1)), key, missing), If(IsNull(key), value, missing)).foreach {
      arg =>
        val mixed = agg.copy(aggregateExpressions = Seq(n, peak(arg)))
        assert(rewrite(mixed) == mixed)
    }
  }

  test("Compound aggregate predicates require a key shared by every alternative") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, CaseWhen, Expression, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max}
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", IntegerType)()
    val input = LocalRelation(key, value)
    val first = EqualTo(key, Literal(1))
    val second = EqualTo(key, Literal(2))
    val positive = GreaterThan(value, Literal(0))
    val when = Or(And(EqualTo(value, Literal(3)), first), And(second, positive))
    val n = Alias(Count(Seq(CaseWhen(Seq(when -> value)))).toAggregateExpression(), "n")()
    def peak(cond: Expression): Alias =
      Alias(Max(value).toAggregateExpression().copy(filter = Some(cond)), "peak")()
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)

    val agg = Aggregate(Nil, Seq(n, peak(And(positive, first))), input)
    val expected = agg.copy(child = Filter(In(key, Seq(Literal(1), Literal(2))), input))
    assert(rewrite(agg) == expected)
    assert(rewrite(expected) == expected)
    val grouped = agg.copy(groupingExpressions = Seq(value))
    val having = GreaterThan(n.toAttribute, Literal(0L))
    assert(rewrite(grouped) == grouped)
    assert(rewrite(Filter(having, grouped)) ==
      Filter(having, grouped.copy(child = expected.child)))

    Seq(Or(first, positive), Or(first, EqualTo(value, Literal(3))),
        And(second, EqualTo(SparkPartitionID(), Literal(0)))).foreach { cond =>
      val mixed = agg.copy(aggregateExpressions = Seq(n, peak(cond)))
      assert(rewrite(mixed) == mixed)
    }
  }

  test("Grouped conditional reductions require HAVING to reject absent contributors") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, CaseWhen, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max}
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val group = AttributeReference("group", IntegerType)()
    val key = AttributeReference("key", IntegerType)()
    val value = AttributeReference("value", IntegerType)()
    val input = LocalRelation(group, key, value)
    val first = CaseWhen(Seq(EqualTo(key, Literal(1)) -> value))
    val count = Alias(Count(Seq(first)).toAggregateExpression(), "n")()
    val peak = Alias(Max(value).toAggregateExpression()
      .copy(filter = Some(EqualTo(key, Literal(2)))), "peak")()
    val agg = Aggregate(Seq(group), Seq(group, count, peak), input)
    val domain = In(key, Seq(Literal(1), Literal(2)))
    val positive = GreaterThan(count.toAttribute, Literal(0L))
    val present = IsNotNull(peak.toAttribute)
    val other = EqualTo(group, Literal(3))
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)

    Seq(positive, present, And(other, positive), Or(positive, present)).foreach { cond =>
      val expected = Filter(cond, agg.copy(child = Filter(domain, input)))
      assert(rewrite(Filter(cond, agg)) == expected)
      assert(rewrite(expected) == expected)
    }
    Seq(IsNotNull(count.toAttribute), IsNull(peak.toAttribute), Or(positive, other),
        GreaterThan(count.toAttribute, Literal(-1L))).foreach { cond =>
      val plan = Filter(cond, agg)
      assert(rewrite(plan) == plan)
    }
    val all = Alias(Max(value).toAggregateExpression(), "all")()
    val mixed = Filter(positive, agg.copy(aggregateExpressions = Seq(group, count, all)))
    assert(rewrite(mixed) == mixed)
    assert(rewrite(agg) == agg)
  }

  test("Grouped distinct count tests use extrema for single-column comparisons") {
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max, Min}

    val dir = Files.createTempDirectory(tmpRoot, "distinct")
    try {
      val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.sql("SELECT * FROM VALUES (1,1), (1,1), (1,NULL), (2,NULL), " +
          "(3,1), (3,2), (3,3), (NULL,-1), (NULL,0) AS t(k,v)").write.parquet(path)
        val input = spark.read.parquet(path).queryExecution.analyzed
        val Seq(k, v) = input.output
        val distinct = Count(Seq(v)).toAggregateExpression(isDistinct = true)
        val n = Alias(distinct, "n")()
        val agg = Aggregate(Seq(k), Seq(k, n), input)
        val one = EqualTo(n.toAttribute, Literal(1L))
        def rewrite(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)

        Seq(one, GreaterThan(n.toAttribute, Literal(1L)),
            GreaterThanOrEqual(n.toAttribute, Literal(2L))).foreach { cond =>
          val original = Project(Seq(k), Filter(cond, agg))
          val optimized = rewrite(original)
          assert(optimized.output == original.output && rewrite(optimized) == optimized)
          val Project(_, Filter(_, summary: Aggregate)) = optimized
          assert(summary.expressions.exists(_.exists(_.isInstanceOf[Min])))
          assert(summary.expressions.exists(_.exists(_.isInstanceOf[Max])))
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val cpu = frame(original).collect().toList.sortBy(_.toString)
          spark.conf.set("spark.cudf.sql.enabled", "true")
          val gpu = frame(optimized)
          assert(gpu.collect().toList.sortBy(_.toString) == cpu)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty, plan)
        }

        // Duplicates and nulls must still contribute to COUNT(*) even when the
        // distinct value test can be evaluated from the extrema.
        val rows = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "rows")()
        val low = Alias(Min(v).toAggregateExpression(), "low")()
        val high = Alias(Max(v).toAggregateExpression(), "high")()
        val mixed = agg.copy(aggregateExpressions = Seq(k, rows, n, low, high))
        val fields = Seq(k, high.toAttribute, rows.toAttribute, low.toAttribute)
        val report = Project(fields, Filter(one, mixed))
        val optimized = rewrite(report)
        assert(optimized.output == report.output && rewrite(optimized) == optimized)
        val Project(_, Filter(_, summary: Aggregate)) = optimized
        assert(!summary.outputSet.contains(n.toAttribute))
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val expected = frame(report).collect().toList
        spark.conf.set("spark.cudf.sql.enabled", "true")
        val gpu = frame(optimized)
        assert(gpu.collect().toList == expected)
        val plan = gpu.queryExecution.executedPlan
        assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty, plan)

        // A projected comparison must return false for the all-null group.
        Seq(EqualTo(distinct, Literal(1L)), GreaterThan(distinct, Literal(1L)),
            GreaterThanOrEqual(distinct, Literal(2L))).foreach { test =>
          val flag = Alias(test, "flag")()
          val flags = agg.copy(aggregateExpressions = Seq(k, flag, rows))
          val rewritten = rewrite(flags)
          assert(rewritten.output == flags.output && !rewritten.output(1).nullable)
          assert(rewrite(rewritten) == rewritten)
          assert(rewritten.expressions.exists(_.exists(_.isInstanceOf[Min])))
          assert(rewritten.expressions.exists(_.exists(_.isInstanceOf[Max])))
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val cpu = frame(flags).collect().toList.sortBy(_.toString)
          assert(cpu.contains(Row(2, false, 1L)))
          spark.conf.set("spark.cudf.sql.enabled", "true")
          val result = frame(rewritten)
          assert(result.collect().toList.sortBy(_.toString) == cpu)
          val executed = result.queryExecution.executedPlan
          assert(collect(executed) { case s: GpuFileSourceScanExec => s }.nonEmpty, executed)
          val exact = flags.copy(aggregateExpressions = Seq(k, flag, n))
          assert(rewrite(exact) == exact)
        }
        // Keep rows failing the condition in COUNT(*), including the group
        // whose null key makes the predicate unknown for every row.
        import org.apache.spark.sql.catalyst.expressions.{CaseWhen, If}
        val positive = GreaterThan(k, Literal(0))
        val missing = Literal.create(null, v.dataType)
        Seq(CaseWhen(Seq(positive -> v)), If(positive, v, missing)).foreach { x =>
          val conditional = Count(Seq(x)).toAggregateExpression(isDistinct = true)
          val varied = Alias(GreaterThan(conditional, Literal(1L)), "varied")()
          val flags = agg.copy(aggregateExpressions = Seq(k, varied, rows))
          val repeated = Count(Seq(x)).toAggregateExpression(isDistinct = true)
          val single = Alias(EqualTo(repeated, Literal(1L)), "single")()
          val paired = agg.copy(aggregateExpressions = Seq(k, varied, rows, single))
          val different = Alias(EqualTo(distinct, Literal(1L)), "other")()
          val mixedInputs = agg.copy(aggregateExpressions = Seq(k, varied, different))
          assert(rewrite(mixedInputs) == mixedInputs)
          val hidden = Alias(conditional, "n")(n.exprId)
          val having = Project(Seq(k, rows.toAttribute),
            Filter(one, agg.copy(aggregateExpressions = Seq(k, hidden, rows))))
          Seq(flags, paired, having).foreach { original =>
            val rewritten = rewrite(original)
            assert(rewritten != original && rewrite(rewritten) == rewritten)
            assert(rewritten.output == original.output)
            spark.conf.set("spark.cudf.sql.enabled", "false")
            val cpu = frame(original).collect().toList.sortBy(_.toString)
            spark.conf.set("spark.cudf.sql.enabled", "true")
            val result = frame(rewritten)
            assert(result.collect().toList.sortBy(_.toString) == cpu)
            val executed = result.queryExecution.executedPlan
            assert(collect(executed) {
              case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
            }.nonEmpty, executed)
          }
        }
        val unstable = If(EqualTo(SparkPartitionID(), Literal(0)), v, missing)
        Seq(unstable, If(positive, v, Literal(0))).foreach { x =>
          val count = Count(Seq(x)).toAggregateExpression(isDistinct = true)
          val flag = Alias(EqualTo(count, Literal(1L)), "flag")()
          val unchanged = agg.copy(aggregateExpressions = Seq(k, flag))
          assert(rewrite(unchanged) == unchanged)
        }

        val larger = Alias(GreaterThan(distinct, Literal(2L)), "larger")()
        val unsupported = agg.copy(aggregateExpressions = Seq(k, larger))
        assert(rewrite(unsupported) == unsupported)

        val second = Alias(Count(Seq(k)).toAggregateExpression(isDistinct = true), "m")()
        val multiple = agg.copy(aggregateExpressions = Seq(k, n, second))
        val both = Project(Seq(k, second.toAttribute), Filter(one, multiple))
        assert(rewrite(both) == both)
        val visible = Project(agg.output, Filter(one, agg))
        assert(rewrite(visible) == visible)
        val zero = Project(Seq(k), Filter(EqualTo(n.toAttribute, Literal(0L)), agg))
        assert(rewrite(zero) != zero)
        val visibleZero = Project(agg.output, Filter(EqualTo(n.toAttribute, Literal(0L)), agg))
        assert(rewrite(visibleZero) == visibleZero)
        Seq(distinct.copy(isDistinct = false), distinct.copy(filter = Some(IsNotNull(k))),
            distinct.copy(aggregateFunction = Count(Seq(k, v, k)))).foreach { other =>
          val changed = agg.copy(aggregateExpressions = Seq(k, Alias(other, "n")(n.exprId)))
          val original = Project(Seq(k), Filter(one, changed))
          assert(rewrite(original) == original)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped distinct counts ignore null predicates and incomplete pairs") {
    import org.apache.spark.sql.catalyst.expressions.aggregate.Count

    val dir = Files.createTempDirectory(tmpRoot, "distinct-pairs")
    try {
      withCustomSession(baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")) {
        spark =>
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val path = dir.resolve("input").toString
          spark.sql("SELECT * FROM VALUES (1,1,2), (1,1,2), (1,3,NULL), (1,NULL,4), " +
            "(2,NULL,1), (2,2,NULL), (3,1,2), (3,1,3), (4,1,NULL), " +
            "(NULL,1,2), (NULL,3,2) " +
            "AS t(k,x,y)").write.parquet(path)
          val input = spark.read.parquet(path).queryExecution.analyzed
          val Seq(k, x, y) = input.output
          val pairs = Count(Seq(x, y)).toAggregateExpression(isDistinct = true)
          val states = Count(Seq(EqualTo(y, Literal(2)))).toAggregateExpression(isDistinct = true)
          val n = Alias(pairs, "n")()
          val one = Alias(EqualTo(pairs, Literal(1L)), "one")()
          val many = Alias(GreaterThanOrEqual(pairs, Literal(2L)), "many")()
          val rows = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "rows")()
          val flags = Aggregate(Seq(k), Seq(k, one, many, rows), input)
          val summary = Aggregate(Seq(k), Seq(k, n, rows), input)
          val having = Project(Seq(k, rows.toAttribute),
            Filter(GreaterThan(n.toAttribute, Literal(1L)), summary))
          val empty = Alias(EqualTo(pairs, Literal(0L)), "empty")()
          val present = Alias(GreaterThan(pairs, Literal(0L)), "present")()
          val presence = Aggregate(Seq(k), Seq(k, empty, present, rows), input)
          val missing = Project(Seq(k, rows.toAttribute),
            Filter(EqualTo(n.toAttribute, Literal(0L)), summary))
          val exists = Project(Seq(k, rows.toAttribute),
            Filter(GreaterThanOrEqual(n.toAttribute, Literal(1L)), summary))
          def rewrite(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)
          assert(rewrite(summary) == summary)
          val exact = presence.copy(aggregateExpressions = Seq(k, empty, n))
          assert(rewrite(exact) == exact)
          val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
          def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
          val booleans = Aggregate(Seq(k), Seq(k, Alias(states, "states")(), rows), input)
          val mixed = booleans.copy(aggregateExpressions = booleans.aggregateExpressions :+ n)
          assert(rewrite(mixed) == mixed)
          Seq(flags, having, presence, missing, exists, booleans).foreach { original =>
            val optimized = rewrite(original)
            assert(optimized != original && rewrite(optimized) == optimized)
            assert(optimized.output == original.output)
            assert(!optimized.exists(_.expressions.exists(_.exists {
              case a: org.apache.spark.sql.catalyst.expressions.aggregate.AggregateExpression =>
                a.isDistinct
              case _ => false
            })))
            spark.conf.set("spark.cudf.sql.enabled", "false")
            val cpu = frame(original).collect().toList.sortBy(_.toString)
            spark.conf.set("spark.cudf.sql.enabled", "true")
            val result = frame(optimized)
            assert(result.collect().toList.sortBy(_.toString) == cpu)
            val plan = result.queryExecution.executedPlan
            assert(collect(plan) {
              case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
            }.nonEmpty, plan)
          }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped distinct counts avoid expansion for presence tests and Boolean inputs") {
    import org.apache.spark.sql.catalyst.plans.logical.Expand

    val dir = Files.createTempDirectory(tmpRoot, "distinct-flags")
    try {
      withCustomSession(baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")) {
        spark =>
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val path = dir.resolve("input").toString
          spark.sql("SELECT * FROM VALUES (1,1,2), (1,1,2), (1,2,2), (1,2,NULL), (2,NULL,3), " +
            "(3,NULL,NULL), (NULL,1,2), (NULL,1,3) AS t(k,x,y)").write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView("flags")
          val fields = "SELECT k, count(*) AS n, count(DISTINCT x = 1) AS a, " +
            "count(DISTINCT CASE WHEN x IS NOT NULL THEN y > 2 END) AS b"
          val from = " FROM flags GROUP BY k"
          val presence = "SELECT k, count(*) AS n, count(DISTINCT x, y) > 0 AS complete, " +
            "count(DISTINCT CASE WHEN y > 2 THEN x END) = 0L AS absent"
          def expanded(p: LogicalPlan): Boolean = p.exists(_.isInstanceOf[Expand])
          val mixed = presence + ", count(DISTINCT x = 1) AS states"
          val exact = ", count(DISTINCT y) AS cardinality"
          val filtered = ", count(DISTINCT y) FILTER (WHERE x = 1) AS accepted"
          val filteredFlags = "SELECT k, count(*) AS n, " +
            "count(DISTINCT x = 1) FILTER (WHERE y > 1) AS states, " +
            "count(DISTINCT x, y) FILTER (WHERE y > 2) = 0 AS absent"
          val tuple = ", count(DISTINCT y, k) FILTER (WHERE x = 1) AS accepted"
          val fixed = ", count(DISTINCT k) FILTER (WHERE x = 1) AS present"
          Seq(fields, presence, mixed, fields + exact, presence + exact, mixed + exact,
            "SELECT k, count(*) AS n" + fixed, filteredFlags + fixed,
            fields + fixed + exact, fields + ", count(DISTINCT k) AS known",
            fields + ", count(DISTINCT k, x) AS entries", filteredFlags + tuple,
            "SELECT k, count(*) AS n" + tuple,
            filteredFlags, filteredFlags + exact, filteredFlags + filtered,
            "SELECT k, count(*) AS n" + filtered).foreach {
            select =>
              val sql = select + from
              spark.conf.set("spark.cudf.sql.enabled", "false")
              val original = spark.sql(sql)
              assert(expanded(original.queryExecution.optimizedPlan))
              val cpu = original.collect().toList.sortBy(_.toString)
              spark.conf.set("spark.cudf.sql.enabled", "true")
              val result = spark.sql(sql)
              assert(result.schema == original.schema)
              assert(!expanded(result.queryExecution.optimizedPlan))
              assert(result.collect().toList.sortBy(_.toString) == cpu)
              assert(collect(result.queryExecution.executedPlan) {
                case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
              }.nonEmpty)
          }
          val varying = spark.sql(fields + ", count(DISTINCT x, y)" + from)
          assert(expanded(varying.queryExecution.optimizedPlan))
          val twoKeys = spark.sql(mixed + exact + ", count(DISTINCT x)" + from)
          assert(expanded(twoKeys.queryExecution.optimizedPlan))
          val twoFilters = spark.sql(fields + filtered +
            ", count(DISTINCT x) FILTER (WHERE y > 0)" + from)
          assert(expanded(twoFilters.queryExecution.optimizedPlan))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped conditional ranges preserve overlapping contributions and nulls") {
    import org.apache.spark.sql.catalyst.expressions.{CaseWhen, Expression, LessThan, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Min}

    val dir = Files.createTempDirectory(tmpRoot, "ranges")
    try {
      val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.sql("SELECT * FROM VALUES (1,1), (1,2), (1,3), (2,1), (3,NULL), " +
          "(NULL,4), (NULL,NULL) AS t(k,v)").write.parquet(path)
        val input = spark.read.parquet(path).queryExecution.analyzed
        val Seq(k, v) = input.output
        val high = GreaterThanOrEqual(v, Literal(2))
        val n = Alias(Count(Seq(Literal(1))).toAggregateExpression()
          .copy(filter = Some(high)), "n")()
        val having = GreaterThan(n.toAttribute, Literal(0L))
        def summary(low: Expression) = {
          val first = Alias(Min(CaseWhen(Seq(low -> v))).toAggregateExpression(), "first")()
          Aggregate(Seq(k), Seq(k, n, first), input)
        }
        def rewrite(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)

        Seq(LessThan(v, Literal(3)), LessThan(v, Literal(1)), high).foreach { low =>
          val agg = summary(low)
          val original = Filter(having, agg)
          val keep = if (high == low) high else Or(high, low)
          val expected = Filter(having, agg.copy(child = Filter(keep, input)))
          assert(rewrite(original) == expected && rewrite(expected) == expected)
          assert(rewrite(agg) == agg)
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val cpu = frame(original).collect().toList.sortBy(_.toString)
          spark.conf.set("spark.cudf.sql.enabled", "true")
          val gpu = frame(expected)
          assert(gpu.collect().toList.sortBy(_.toString) == cpu)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty, plan)
        }
        Seq(LessThan(k, Literal(3)), LessThan(SparkPartitionID(), Literal(3))).foreach { low =>
          val original = Filter(having, summary(low))
          assert(rewrite(original) == original)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped conditional extrema push only bounds that preserve the winning row") {
    import org.apache.spark.sql.catalyst.expressions.{LessThan, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Max, Min}

    val dir = Files.createTempDirectory(tmpRoot, "extrema")
    try {
      // AQE can replace the executed scan with EmptyRelation for the last bound.
      val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.conf.set("spark.cudf.sql.enabled", "false")
        spark.sql("SELECT * FROM VALUES (1,1), (1,3), (1,3), (2,2), (3,NULL), " +
          "(NULL,4), (NULL,NULL) AS t(k,v)").write.parquet(path)
        val input = spark.read.parquet(path).queryExecution.analyzed
        val Seq(k, v) = input.output
        val high = Alias(Max(v).toAggregateExpression(), "high")()
        val low = Alias(Min(v).toAggregateExpression(), "low")()
        val upper = Aggregate(Seq(k), Seq(k, high), input)
        val lower = Aggregate(Seq(k), Seq(k, low), input)
        val both = Aggregate(Seq(k), Seq(k, high, low), input)
        val ge = GreaterThanOrEqual(high.toAttribute, Literal(3))
        val lt = LessThan(low.toAttribute, Literal(2))
        // The two winning values occur on separate rows. The null key group
        // passes only the upper-tail test and must still fail HAVING.
        val bounds = And(And(IsNotNull(low.toAttribute), lt), ge)
        val keep = Or(GreaterThanOrEqual(v, Literal(3)), LessThan(v, Literal(2)))
        def rewrite(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)

        Seq(Filter(And(IsNotNull(high.toAttribute), ge), upper) ->
          upper.copy(child = Filter(GreaterThanOrEqual(v, Literal(3)), input)),
          Filter(bounds, both) -> Filter(bounds, both.copy(child = Filter(keep, input))),
          Filter(lt, lower) -> lower.copy(child = Filter(LessThan(v, Literal(2)), input)),
          Filter(GreaterThan(high.toAttribute, Literal(4)), upper) ->
            upper.copy(child = Filter(GreaterThan(v, Literal(4)), input))
        ).foreach { case (original, expected) =>
          val rewritten = rewrite(original)
          assert(rewritten == expected && rewrite(rewritten) == rewritten)
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val cpu = frame(original).collect().toList.sortBy(_.toString)
          spark.conf.set("spark.cudf.sql.enabled", "true")
          val gpu = frame(rewritten)
          assert(gpu.collect().toList.sortBy(_.toString) == cpu)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case s: GpuFileSourceScanExec => s }.nonEmpty, plan)
        }

        Seq(Filter(LessThanOrEqual(high.toAttribute, Literal(3)), upper),
          Filter(GreaterThan(low.toAttribute, Literal(1)), lower),
          Filter(And(IsNotNull(k), ge), upper),
          Filter(ge, both),
          Filter(Or(ge, lt), both),
          Filter(And(ge, GreaterThan(low.toAttribute, Literal(1))), both),
          Filter(ge, Aggregate(Nil, Seq(high), input))).foreach { p =>
          assert(rewrite(p) == p)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("HAVING alternatives restrict only a common grouping key and retain residual tests") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Max
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", IntegerType)()
    val id = AttributeReference("id", IntegerType)()
    val fk = AttributeReference("fk", IntegerType)()
    val dimension = Filter(IsNotNull(id), LocalRelation(id, key))
    val joined = Join(LocalRelation(fk, value), dimension, Inner, Some(EqualTo(fk, id)),
      JoinHint.NONE)
    val input = Project(Seq(key, value), joined)
    val peak = Alias(Max(value).toAggregateExpression(), "peak")()
    val agg = Aggregate(Seq(key), Seq(key, peak), input)
    val high = GreaterThan(peak.toAttribute, Literal(3))
    val first = And(EqualTo(key, Literal(1)), high)
    val second = EqualTo(key, Literal(2))
    val condition = Or(first, second)
    val original = Filter(condition, agg)
    val domain = In(key, Seq(Literal(1), Literal(2)))
    val filtered = dimension.copy(condition = And(dimension.condition, domain))
    val expected = original.copy(child = agg.copy(child =
      input.copy(child = joined.copy(right = filtered))))
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.pruneAggregateKeys(p)

    assert(rewrite(original) == expected)
    assert(rewrite(expected) == expected)
    Seq(Or(first, high), Or(first, IsNull(key)), Or(first, EqualTo(peak.toAttribute, Literal(2))),
      Or(first, And(second, EqualTo(SparkPartitionID(), Literal(0))))).foreach { predicate =>
      val plan = Filter(predicate, agg)
      assert(rewrite(plan) == plan)
    }
    val total = Alias(Sum(value).toAggregateExpression(), "total")()
    val unsafe = original.copy(child = agg.copy(aggregateExpressions = Seq(key, peak, total)))
    assert(rewrite(unsafe) == unsafe)
  }

  test("Disjoint union scans preserve duplicate rows and require matching keys and outputs") {
    val dir = Files.createTempDirectory(tmpRoot, "disjoint-scans")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("input").toString
        spark.sql("SELECT *, 9 AS spare FROM VALUES (1,2), (1,2), (2,1), (3,NULL), " +
          "(NULL,2), (4,2) AS t(k,v)")
          .write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        val first = "SELECT v FROM facts WHERE k = 1"
        val second = "SELECT v FROM facts WHERE k = 2"
        val low = "SELECT v AS x FROM facts WHERE k >= 1 AND k < 3"
        val high = "SELECT v AS y FROM facts WHERE k BETWEEN 3 AND 5"
        val earlier = "SELECT 'early' AS period, v, 7 AS id FROM facts WHERE k BETWEEN 1 AND 2"
        val later = "SELECT 'late' AS tag, v, 4 AS n FROM facts WHERE k = 3"
        val otherPath = dir.resolve("other").toString
        spark.sql("SELECT * FROM VALUES (1,8), (2,9), (3,7) AS t(k,v)").write.parquet(otherPath)
        spark.read.parquet(otherPath).createOrReplaceTempView("others")
        val otherLow = "SELECT v FROM others WHERE k = 1"
        val otherHigh = "SELECT v FROM others WHERE k = 2"
        val residual = "SELECT v FROM facts WHERE k = 2 AND v > 1"
        val middle = "SELECT 'mid', v, 5 FROM facts WHERE k BETWEEN 2 AND 3"
        val last = "SELECT 'end', v, 6 FROM facts WHERE k BETWEEN 3 AND 4"
        def grouped(label: Int, range: String, measure: String = "MAX(k)"): String =
          s"SELECT v, $label AS band, COUNT(*), MIN(k), $measure FROM facts " +
            s"WHERE k BETWEEN $range GROUP BY v"
        val left = grouped(5, "1 AND 2")
        val right = grouped(3, "3 AND 4")
        val byValue = "SELECT v AS amount FROM facts WHERE k = 3"
        val byKey = "SELECT k AS metric FROM facts WHERE k = 1"
        val cases = Seq(
          // All four ranges overlap on k, but only two overlap on v. Keep
          // the different k filters even when v selects the branch label.
          (Seq("SELECT 'b' AS band, k AS x FROM facts WHERE k BETWEEN 1 AND 4 AND v = 2",
            "SELECT 'a', v AS y FROM facts WHERE v BETWEEN 1 AND 2 AND k BETWEEN 1 AND 3",
            "SELECT 'c', spare AS y FROM facts WHERE k BETWEEN 1 AND 2 AND v = 1",
            "SELECT 'd', k AS y FROM facts WHERE k BETWEEN 1 AND 4 AND v = 3"), 2),
          // Out-of-order windows overlap at their endpoints. Preserve all copies
          // and use the first branch's names even when it goes in the second scan.
          (Seq("SELECT 'b' AS band, v AS amount FROM facts WHERE k BETWEEN 2 AND 3",
            "SELECT 'a', k AS x FROM facts WHERE k BETWEEN 1 AND 2 AND v = 2",
            "SELECT 'c', spare AS x FROM facts WHERE k BETWEEN 4 AND 5 AND v > 0",
            "SELECT 'd', v AS x FROM facts WHERE k BETWEEN 4 AND 6"), 2),
          (Seq(first, first, first, "SELECT v FROM facts WHERE k = 3",
            "SELECT v FROM facts WHERE k = 3"), 3),
          (Seq("SELECT 'a', v AS x FROM facts WHERE k BETWEEN 1 AND 3 AND v = 2",
            "SELECT 'b', spare AS x FROM facts WHERE v = 1 AND k BETWEEN 1 AND 3",
            "SELECT 'c', k AS x FROM facts WHERE k = 4 AND v = 2"), 1),
          (Seq(first + " AND v BETWEEN 1 AND 2", first + " AND v BETWEEN 2 AND 3"), 2),
          (Seq(first + " AND v = 2", first + " AND spare = 9"), 2),
          (Seq(byValue, byKey, "SELECT spare AS x FROM facts WHERE k = 4"), 1),
          (Seq(byKey, "SELECT v AS x FROM facts WHERE k = 1"), 2),
          (Seq(byKey, "SELECT v FROM facts WHERE k = 2"), 2),
          (Seq(byValue, "SELECT k + 1 AS x FROM facts WHERE k = 2"), 2),
          (Seq("SELECT v AS a, spare AS b, 'hi' AS tag FROM facts WHERE k >= 3 AND k < 5",
            "SELECT spare AS x, k AS y, 'lo' AS label FROM facts WHERE " +
              "k BETWEEN 1 AND 2 AND v > 1"), 1),
          (Seq(first + " AND v > 1", residual), 1),
          (Seq(first + " AND v > 0", residual), 1),
          (Seq(first + " AND v > 2", second + " AND spare > 1"), 1),
          (Seq(later + " AND v > 0", earlier + " AND spare = 9"), 1),
          (Seq(last + " AND v > 0", earlier + " AND v < 2"), 1),
          (Seq(first + " AND v > 0", first + " AND spare = 9"), 2),
          ((1 to 9).map(i => s"SELECT v FROM facts WHERE k = $i AND v > $i"), 9),
          (Seq(earlier + " AND v > 0", later + " AND v > 0"), 1),
          (Seq(high + " AND v IS NOT NULL", low + " AND v IS NOT NULL"), 1),
          (Seq(low + " AND v > 0", low + " AND v > 0"), 2),
          (Seq(first + " AND v + 1 > 1", second + " AND v + 1 > 1"), 2),
          (Seq(last, middle, earlier), 2),
          (Seq(earlier, earlier, last, last), 2),
          (Seq(middle, earlier, last), 2),
          (Seq(low, high, otherLow, otherHigh), 2),
          (Seq(otherLow, first, second, otherHigh), 3),
          (Seq(first, first, otherLow, otherHigh), 3),
          (Seq(first, second, residual, high, low), 3),
          (Seq(residual, low, high), 2),
          (Seq(later, earlier, "SELECT 'x', k, 8 FROM facts WHERE k = 1"), 2),
          (Seq(first, second, "SELECT k FROM facts WHERE v = 1",
            "SELECT k FROM facts WHERE v = 2"), 2),
          (Seq(later, earlier), 1),
          (Seq(later, "SELECT 'first', v, 1 FROM facts WHERE k = 1"), 1),
          (Seq(earlier, "SELECT 'other', v, 2 FROM facts WHERE k = 2"), 2),
          (Seq(later, "SELECT 'first', 1, v FROM facts WHERE k = 1"), 2),
          (Seq(later, "SELECT 'first', v, CAST(NULL AS INT) FROM facts WHERE k = 1"), 2),
          (Seq(high, low), 1),
          (Seq(low, "SELECT v FROM facts WHERE k = 3"), 1),
          (Seq(low, "SELECT v FROM facts WHERE k BETWEEN 2 AND 3"), 2),
          (Seq(low, "SELECT v FROM facts WHERE k BETWEEN 4 AND 5"), 1),
          (Seq(last, "SELECT 'first', v, 1 FROM facts WHERE k = 1"), 1),
          (Seq(last, "SELECT 'first', v, 1 FROM facts WHERE k BETWEEN -2 AND 0",
            "SELECT 'next', v, 2 FROM facts WHERE k = 1"), 1),
          ((0 until 9).map(i => s"SELECT v FROM facts WHERE k BETWEEN ${3 * i} AND ${3 * i + 1}"),
            9),
          (Seq(low, "SELECT v FROM facts WHERE k >= 3 AND v < 5"), 2),
          (Seq(low, high + " AND v = 1"), 1),
          (Seq(first, second, "SELECT v FROM facts WHERE k = 3"), 1),
          (Seq(first, second, first), 2),
          (Seq(first, "SELECT v FROM facts WHERE v = 2"), 2),
          (Seq(first, "SELECT k FROM facts WHERE k = 2"), 2),
          (Seq(first, "SELECT v FROM facts WHERE k >= 1"), 2),
          (Seq(first, residual), 1))
        def check(branches: Seq[String], scans: Int): LogicalPlan = {
          def query = spark.sql(branches.mkString(" UNION ALL "))
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val cpu = query
          val expected = cpu.collect().toList.sortBy(_.toString)
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val gpu = query
          assert(gpu.schema == cpu.schema)
          assert(gpu.collect().toList.sortBy(_.toString) == expected)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case f: GpuFileSourceScanExec => f }.size == scans, plan)
          gpu.queryExecution.optimizedPlan
        }
        cases.foreach { case (branches, scans) => check(branches, scans) }
        // The hidden key can match several labels, even for an all-null measure.
        def window(id: Int, lo: Int, hi: Int): String =
          s"SELECT $id AS band, COUNT(*), MIN(v), MAX(v) FROM facts " +
            s"WHERE k BETWEEN $lo AND $hi GROUP BY k"
        val windows = check(Seq(window(2, 2, 4), window(1, 1, 3), window(3, 1, 2)), 1)
        assert(windows.exists(_.isInstanceOf[Expand]), windows)
        def measureCount(plan: LogicalPlan): Int = plan.collect {
          case a: Aggregate => a.aggregateExpressions.count(_.exists(
            _.isInstanceOf[AggregateExpression]))
        }.sum
        assert(measureCount(windows) == 3, windows)
        val visible = check(Seq(
          "SELECT k, 1 AS band, COUNT(v) FROM facts WHERE k BETWEEN 1 AND 3 GROUP BY k",
          "SELECT k, 2 AS band, COUNT(v) FROM facts WHERE k IS NOT NULL GROUP BY k"), 1)
        assert(measureCount(visible) == 1, visible)
        // A common row filter must run before grouping, even for hidden keys.
        val common = check(Seq(
          window(1, 1, 3).replace("WHERE", "WHERE v > 1 AND"),
          window(2, 2, 4).replace("GROUP BY", "AND v > 1 GROUP BY")), 1)
        assert(measureCount(common) == 3, common)
        // A branch without key tests also includes the null key.
        val unbounded = check(Seq(
          "SELECT 1 AS band, COUNT(*), MIN(v), MAX(v) FROM facts WHERE v > 1 GROUP BY k",
          window(2, 2, 4).replace("WHERE", "WHERE v > 1 AND")), 1)
        assert(measureCount(unbounded) == 3, unbounded)
        // Different cutoffs on the same column must not share buffers.
        val different = check(Seq(
          window(1, 1, 3).replace("WHERE", "WHERE v > 0 AND"),
          window(2, 2, 4).replace("WHERE", "WHERE v > 1 AND")), 1)
        assert(measureCount(different) > 3, different)
        // A condition on the measure can split a group. Retain separate buffers.
        val split = check(Seq(window(1, 1, 3), window(2, 2, 4).replace(
          "GROUP BY", "AND v > 1 GROUP BY")), 1)
        assert(measureCount(split) > 3, split)
        val shared = check(Seq(right, left, grouped(4, "7 AND 8")), 1)
        assert(!shared.exists(_.isInstanceOf[Expand]), shared)
        val filtered = check(Seq(grouped(3, "3 AND 4 AND v > 1"),
          grouped(5, "1 AND 2 AND v > 0")), 1)
        assert(!filtered.exists(_.isInstanceOf[Expand]), filtered)
        // The existing filtered aggregate path can still share the scan,
        // but must expand the result when grouping by label would lose rows.
        Seq(
          Seq(left, grouped(5, "3 AND 4")),
          Seq(left, grouped(3, "2 AND 4")),
          Seq(left, grouped(3, "3 AND 4", "MIN(k)")),
          Seq(left, grouped(3, "3 AND 4", "MAX(v)")),
          Seq("SELECT 1, COUNT(*) FROM facts WHERE k = 1",
            "SELECT 2, COUNT(*) FROM facts WHERE k = 8")).foreach { branches =>
          val expanded = check(branches, 1)
          assert(expanded.exists(_.isInstanceOf[Expand]), expanded)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Rank membership requires the same key and matching input predicates") {
    val dir = Files.createTempDirectory(tmpRoot, "rank-membership")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.sql.optimizer.runtime.bloomFilter.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("facts", "SELECT * FROM VALUES (1, 5), (1, -1), (2, 4), (3, 8) f(k, v)")
        input("dim", "SELECT * FROM VALUES (1, 7), (1, 7), (2, 9), (3, NULL) d(id, x)")
        val sql =
          """SELECT x, sum(v) FROM facts JOIN dim ON k = id
            |WHERE x IN (SELECT label FROM (
            |  SELECT x AS label, rank() OVER (PARTITION BY x ORDER BY sum(v)) AS r
            |  FROM dim JOIN facts ON id = k GROUP BY x) WHERE r <= 3)
            |GROUP BY x ORDER BY x""".stripMargin
        val cases = Seq(sql, sql.replace("GROUP BY x)", "WHERE v > 4 GROUP BY x)"),
          sql.replace("PARTITION BY x ", "").replace("r <= 3", "r <= 1"),
          sql.replace("r <= 3", "r >= 2"))
        val expected = cases.map(q => spark.sql(q).collect().toList)
        assertResult(List(Row(7, 8L), Row(9, 4L)))(expected.head)
        assertResult(List(Row(7, 8L)))(expected(1))
        assert(expected.last.isEmpty)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        cases.zip(expected).foreach { case (q, rows) =>
          val df = spark.sql(q)
          val plan = df.queryExecution.optimizedPlan
          val scans = plan.collect { case r: LogicalRelation => r }
          assertResult(if (q == sql) 2 else 4, plan)(scans.size)
          assertResult(rows)(df.collect().toList)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Lookup totals preserve duplicates, missing keys and empty matches") {
    import org.apache.spark.sql.execution.exchange.FuseScalarAggregates

    val dir = Files.createTempDirectory(tmpRoot, "lookup-totals")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.sql.optimizer.runtime.bloomFilter.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("facts", """SELECT * FROM VALUES
          |(1, 5L), (1, -2L), (1, NULL), (2, 4L), (3, 9L), (NULL, 1L) f(k, v)""".stripMargin)
        input("dim", "SELECT * FROM VALUES (1,1), (1,1), (2,0), (NULL,1) d(x,flag)")
        val detail = "SELECT sum(v) s FROM facts JOIN dim ON k = x WHERE flag = 1"
        val total = "SELECT sum(v) t FROM facts"
        def pair(a: String, b: String): String = s"SELECT * FROM ($a) CROSS JOIN ($b)"
        val query = pair(detail, total)
        val decimal = query.replace("sum(v)", "sum(cast(v as decimal(7,2)))")
        val cases = Seq(query, pair(total, detail), query.replace("flag = 1", "flag = 2"))
        val expected = (cases :+ decimal).map(sql => spark.sql(sql).collect().toList)
        assertResult(List(Row(6L, 17L)))(expected.head)
        assertResult(List(Row(null, 17L)))(expected(2))
        cases.foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          val merged = FuseScalarAggregates(plan)
          assert(merged.resolved && merged != plan, merged)
          assertResult(plan.output)(merged.output)
          assertResult(merged)(FuseScalarAggregates(merged))
        }
        Seq(pair(detail, total + " WHERE k > 1"), query.replace("k = x", "k <=> x"),
          query.replace("sum(v)", "sum(DISTINCT v)")).foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assertResult(plan)(FuseScalarAggregates(plan))
        }
        spark.conf.set("spark.rapids.sql.enabled", "true")
        (cases :+ decimal).zip(expected).foreach { case (sql, rows) =>
          assertResult(rows)(spark.sql(sql).collect().toList)
        }
        spark.conf.set("spark.sql.ansi.enabled", "true")
        val ansi = spark.sql(query).queryExecution.optimizedPlan
        assertResult(ansi)(FuseScalarAggregates(ansi))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Adjacent rank joins preserve null sums and partition boundaries") {
    import org.apache.spark.sql.execution.exchange.FoldRankJoins

    val dir = Files.createTempDirectory(tmpRoot, "rank-joins")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.ansi.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("facts").toString
        spark.sql("""SELECT * FROM VALUES (1, 1, NULL), (1, 2, 2), (1, 2, 3),
          |(1, 4, 7), (2, 1, 9), (NULL, 1, 2), (NULL, 2, 3), (NULL, 3, 4)
          |AS data(k, t, v)""".stripMargin).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        val query = """WITH ranked AS (SELECT k, t, sum(v) s,
          |rank() OVER (PARTITION BY k ORDER BY t) r FROM facts GROUP BY k, t)
          |SELECT a.k, a.t, a.s, b.s AS prev, c.s AS following_value FROM ranked a
          |JOIN ranked b ON a.k = b.k AND a.r = b.r + 1
          |JOIN ranked c ON a.k = c.k AND a.r = c.r - 1 WHERE a.t = 2""".stripMargin
        val original = spark.sql(query).queryExecution.optimizedPlan
        val updated = FoldRankJoins(original)
        assert(updated.resolved)
        assertResult(original.output)(updated.output)
        assert(updated.collect { case j: Join => j }.isEmpty, updated)
        assertResult(updated)(FoldRankJoins(updated))
        Seq(query.replace("GROUP BY k, t", "GROUP BY k, t, v"),
          query.replace("a.k =", "a.k <=>"),
          query.replace("a.r = b.r + 1", "a.r = b.r + 1 AND a.s > b.s"),
          query.replace(" + 1", " + 2").replace(" - 1", " - 2"),
          query.replace("sum(v)", "first(v)")).foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assertResult(plan)(FoldRankJoins(plan))
        }
        val expected = spark.sql(query).collect().toList
        assertResult(List(Row(1, 2, 5L, null, 7L)))(expected)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val actual = spark.sql(query)
        assertResult(expected)(spark.sql(query.replace(" WHERE a.t = 2", "")).collect().toList)
        assertResult(expected)(actual.collect().toList)
        assert(actual.queryExecution.optimizedPlan.collect { case j: Join => j }.isEmpty)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary uses the detail membership only on a shared grouping key") {
    val dir = Files.createTempDirectory(tmpRoot, "grouped-summary")
    val conf = baseGpuConf("local[2]").set("spark.sql.autoBroadcastJoinThreshold", "4k")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).coalesce(1).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("facts", "SELECT id % 5 k, id v, id % 7 amt, id unused FROM range(20000)")
        input("dim", "SELECT * FROM VALUES (1L,1), (1L,1), (2L,0), (NULL,1) d(x,flag)")
        val query = """SELECT a.k, count(*) FROM
          |(SELECT k, v, sum(amt) qty FROM facts LEFT SEMI JOIN
          | (SELECT x FROM dim WHERE flag = 1) d ON k = x GROUP BY k, v) a
          |JOIN (SELECT sk, avg(total) threshold FROM
          | (SELECT k sk, sum(amt) total FROM facts GROUP BY k, v) t GROUP BY sk) b
          |ON a.k = b.sk AND a.qty > b.threshold GROUP BY a.k""".stripMargin
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.restrictGroupedSummary(p)
        val original = spark.sql(query).queryExecution.optimizedPlan
        val updated = rewrite(original)
        assert(updated.resolved)
        assertResult(original.output)(updated.output)
        assertResult(2)(updated.collect { case j: Join if j.joinType == LeftSemi => j }.size)
        assertResult(updated)(rewrite(updated))
        Seq(query.replace("a.k = b.sk", "a.k <=> b.sk"),
          query.replace("ON k = x", "ON v = x"),
          query.replace("JOIN (SELECT sk", "LEFT JOIN (SELECT sk"),
          query.replace("flag = 1", "flag = 1 LIMIT 1")).foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assertResult(plan)(rewrite(plan))
        }
        val expected = spark.sql(query).collect().toList
        assert(expected.size == 1 && expected.head.getLong(0) == 1L)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        assertResult(expected)(spark.sql(query).collect().toList)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary retains null keys when sharing a filtered detail shuffle") {
    val dir = Files.createTempDirectory(tmpRoot, "grouped-input")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("facts").toString
        spark.sql("""SELECT * FROM VALUES (NULL,1), (NULL,1), (NULL,1),
          |(1,1), (2,1), (2,1), (3,2) t(k,g)""".stripMargin).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        val query = """SELECT a.*, b.peak FROM
          |(SELECT k AS id, g, count(*) n FROM facts WHERE k >= 2 GROUP BY k,g) a
          |CROSS JOIN (SELECT max(n) peak FROM
          | (SELECT count(*) n FROM facts GROUP BY k,g) t) b ORDER BY id""".stripMargin
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.shareGroupedInputs(p)
        val original = spark.sql(query).queryExecution.optimizedPlan
        val updated = rewrite(original)
        assert(updated.resolved && updated != original, updated.toString)
        assertResult(original.output)(updated.output)
        assertResult(updated)(rewrite(updated))
        spark.conf.set("spark.sql.exchange.reuse", "false")
        assertResult(original)(rewrite(original))
        spark.conf.set("spark.sql.exchange.reuse", "true")
        Seq(query.replace("SELECT count(*)", "SELECT count(k)"),
          query.replace("WHERE k >= 2", "WHERE k >= 2 AND g = 1"),
          query.replace("GROUP BY k,g) t", "GROUP BY g,k) t")).foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assertResult(plan)(rewrite(plan))
        }
        val expected = spark.sql(query).collect().toList
        assertResult(List(Row(2, 1, 2L, 3L), Row(3, 2, 1L, 3L)))(expected)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = spark.sql(query)
        assertResult(expected)(gpu.collect().toList)
        assert(collect(gpu.queryExecution.executedPlan) {
          case reused: ReusedExchangeExec => reused
        }.nonEmpty, gpu.queryExecution.executedPlan.toString)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary shares a shuffle with filters on hidden grouping columns") {
    val dir = Files.createTempDirectory(tmpRoot, "hidden-keys")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("facts").toString
        spark.sql("""SELECT * FROM VALUES (NULL,1,1), (NULL,1,1), (NULL,1,1),
          |(1,1,1), (2,1,1), (2,1,0), (3,1,1), (4,2,1), (5,NULL,1) t(k,g,v)"""
          .stripMargin).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        val query = """SELECT a.*, b.peak FROM
          |(SELECT count(*) n FROM facts WHERE v > 0 AND k >= 2 AND g < 2 GROUP BY k,g) a
          |CROSS JOIN (SELECT max(n) peak FROM
          | (SELECT count(*) n FROM facts WHERE v > 0 GROUP BY k,g) t) b""".stripMargin
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.shareGroupedInputs(p)
        val original = spark.sql(query).queryExecution.optimizedPlan
        val updated = rewrite(original)
        assert(updated.resolved && updated != original, updated.toString)
        assertResult(original.output)(updated.output)
        assertResult(updated)(rewrite(updated))
        // A row filter on a non-key column must remain identical on both sides.
        val different = spark.sql(query.replace("v > 0 GROUP", "v > 1 GROUP"))
          .queryExecution.optimizedPlan
        assertResult(different)(rewrite(different))
        val expected = spark.sql(query).collect().toList
        assertResult(List(Row(1L, 3L), Row(1L, 3L)))(expected)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = spark.sql(query)
        assertResult(expected)(gpu.collect().toList)
        val plan = gpu.queryExecution.executedPlan
        assert(collect(plan) { case f: GpuFileSourceScanExec => f }.size == 1, plan)
        assert(collect(plan) { case r: ReusedExchangeExec => r }.nonEmpty, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary shares a shuffle when both branches filter grouping keys") {
    val dir = Files.createTempDirectory(tmpRoot, "filtered-groups")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("facts").toString
        spark.sql("""SELECT * FROM VALUES (NULL,1,1), (NULL,1,1), (NULL,1,1),
          |(1,1,1), (1,1,1), (2,1,1), (2,1,0), (3,1,1), (4,2,1) t(k,g,v)"""
          .stripMargin).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        val query = """SELECT a.*, b.peak FROM
          |(SELECT count(*) n FROM facts WHERE v > 0 AND k >= 2 AND g < 2 GROUP BY k,g) a
          |CROSS JOIN (SELECT max(n) peak FROM
          | (SELECT count(*) n FROM facts WHERE v > 0 AND k <= 2 GROUP BY k,g) t) b"""
          .stripMargin
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.shareGroupedInputs(p)
        Seq(query.replace("v > 0 AND k <=", "v > 1 AND k <="),
          query.replace("GROUP BY k,g) t", "GROUP BY g,k) t"),
          query.replace("k <= 2", "k >= 2 AND g < 2")).foreach { sql =>
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assertResult(plan)(rewrite(plan))
        }
        Seq(query, query.replace("k <= 2", "k < 2")).foreach { sql =>
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val cpu = spark.sql(sql)
          val original = cpu.queryExecution.optimizedPlan
          val updated = rewrite(original)
          assert(updated.resolved && updated != original, updated.toString)
          assertResult(original.output)(updated.output)
          assertResult(updated)(rewrite(updated))
          val expected = cpu.collect().toList
          assertResult(List(Row(1L, 2L), Row(1L, 2L)))(expected)
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val gpu = spark.sql(sql)
          assertResult(expected)(gpu.collect().toList)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case f: GpuFileSourceScanExec => f }.size == 1, plan)
          assert(collect(plan) { case r: ReusedExchangeExec => r }.nonEmpty, plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary shares one shuffle across three filtered consumers") {
    val dir = Files.createTempDirectory(tmpRoot, "three-group-filters")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("facts").toString
        spark.sql("""SELECT * FROM VALUES (NULL,1), (1,1), (1,1), (2,1), (3,1),
          |(4,2), (4,2), (4,2), (4,2) t(k,g)""".stripMargin).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("facts")
        def branches(count: Int): LogicalPlan = {
          val sql = (1 to count).map { limit =>
            s"SELECT count(*) n FROM facts WHERE k < $limit GROUP BY k,g"
          }.mkString(" UNION ALL ")
          spark.sql(sql).queryExecution.optimizedPlan
        }
        val shared = RapidsPipelinedExchangeUtils.shareGroupedInputs(branches(8))
        assert(shared.resolved && shared.collect { case e: Expand => e }.size == 8)
        val large = branches(9)
        assertResult(large)(RapidsPipelinedExchangeUtils.shareGroupedInputs(large))

        def query(last: String): String =
          s"""SELECT a.n, b.peak, c.total FROM
             |(SELECT count(*) n FROM facts WHERE k >= 2 AND g < 2 GROUP BY k,g) a
             |CROSS JOIN (SELECT max(n) peak FROM
             | (SELECT count(*) n FROM facts WHERE k <= 2 GROUP BY k,g) t) b
             |CROSS JOIN (SELECT sum(n) total FROM
             | (SELECT count(*) n FROM facts WHERE $last GROUP BY k,g) t) c""".stripMargin
        Seq("k > 3" -> 4L, "k >= 2 AND g < 2" -> 2L).foreach { case (last, total) =>
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val cpu = spark.sql(query(last))
          val original = cpu.queryExecution.optimizedPlan
          val updated = RapidsPipelinedExchangeUtils.shareGroupedInputs(original)
          assert(updated.resolved && updated != original, updated.toString)
          assertResult(original.output)(updated.output)
          assertResult(updated)(RapidsPipelinedExchangeUtils.shareGroupedInputs(updated))
          val expected = cpu.collect().toList
          assertResult(List.fill(2)(Row(1L, 2L, total)))(expected)
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val gpu = spark.sql(query(last))
          assertResult(expected)(gpu.collect().toList)
          val plan = gpu.queryExecution.executedPlan
          assert(collect(plan) { case f: GpuFileSourceScanExec => f }.size == 1, plan)
          assert(collect(plan) { case r: ReusedExchangeExec => r }.size >= 2, plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouped summary shares decimal sums through a non-unique inner join") {
    import org.apache.spark.sql.catalyst.optimizer.DecimalAggregates

    val dir = Files.createTempDirectory(tmpRoot, "grouped-join")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.ansi.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def table(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        table("facts", """SELECT * FROM VALUES (NULL,1,9.25), (2,1,1.50),
          |(2,1,NULL), (3,2,0.50), (4,3,20.00) t(k,g,v)""".stripMargin)
        table("dim", "SELECT * FROM VALUES (1,7), (1,7), (2,8) t(id,bucket)")
        val query = """SELECT a.*, b.peak FROM
          |(SELECT k, bucket, sum(v) total FROM facts JOIN dim ON g=id
          | WHERE k >= 2 GROUP BY k,bucket) a
          |CROSS JOIN (SELECT max(total) peak FROM
          | (SELECT sum(v) total FROM facts JOIN dim ON g=id GROUP BY k,bucket) t) b
          |ORDER BY k""".stripMargin
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.shareGroupedInputs(p)
        // Model the pre-CBO boundary where only the subquery has been optimized.
        val rule = DecimalAggregates.ruleName
        spark.conf.set("spark.sql.optimizer.excludedRules", rule)
        val mixed = spark.sql(query).queryExecution.optimizedPlan.transformUp {
          case a: Aggregate if a.groupingExpressions.size == 2 && a.output.size == 1 =>
            DecimalAggregates(a)
        }
        spark.conf.unset("spark.sql.optimizer.excludedRules")
        val sums = mixed.collect { case a: Aggregate =>
          a.aggregateExpressions.flatMap(_.collect { case s: Sum => s.child })
        }.flatten
        assert(sums.size == 2 && sums.count(_.isInstanceOf[Attribute]) == 1, mixed.toString)
        val updated = rewrite(mixed)
        assert(updated.resolved && updated != mixed, mixed.toString)
        assertResult(mixed.output)(updated.output)
        assertResult(updated)(rewrite(updated))
        val different = spark.sql(query.replace("g=id GROUP", "g=bucket GROUP"))
          .queryExecution.optimizedPlan
        assertResult(different)(rewrite(different))
        val expected = spark.sql(query).collect().toList
        val peak = new java.math.BigDecimal("18.50")
        assertResult(List(Row(2, 7, new java.math.BigDecimal("3.00"), peak),
          Row(3, 8, new java.math.BigDecimal("0.50"), peak)))(expected)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val gpu = spark.sql(query)
        assertResult(expected)(gpu.collect().toList)
        val plan = gpu.queryExecution.executedPlan
        assert(collect(plan) {
          case f: GpuFileSourceScanExec if f.output.exists(_.name == "v") => f
        }.size == 1, plan)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Unmatched rows use an anti join across null-preserving integral casts") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Cast, EvalMode}
    import org.apache.spark.sql.catalyst.plans.LeftAnti
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation

    val x = AttributeReference("x", LongType)()
    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", IntegerType)()
    val join = Join(LocalRelation(x), LocalRelation(a, b), LeftOuter,
      Some(EqualTo(x, a)), JoinHint.NONE)
    def check(j: Join, test: IsNull, allowed: Boolean): Unit = {
      val original = Project(Seq(x), Filter(test, j))
      val expected = if (allowed) Project(Seq(x), j.copy(joinType = LeftAnti)) else original
      assertResult(expected)(RapidsPipelinedExchangeUtils.simplifyUnmatchedRows(original))
    }

    Seq(EvalMode.LEGACY, EvalMode.ANSI, EvalMode.TRY).foreach { mode =>
      val wide = Cast(b, LongType, evalMode = mode)
      check(join.copy(condition = Some(EqualTo(x, wide))), IsNull(b), allowed = true)
      val probe = Cast(x, IntegerType, evalMode = mode)
      val key = Cast(a, IntegerType, evalMode = mode)
      val narrow = join.copy(condition = Some(EqualTo(probe, key)))
      check(narrow, IsNull(a), mode == EvalMode.LEGACY)
      check(join, IsNull(key), mode == EvalMode.LEGACY)
      check(narrow.copy(condition = Some(EqualNullSafe(probe, key))), IsNull(a), allowed = false)
    }
  }

  test("Unmatched rows use an anti join for a build column guaranteed non-null on matches") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeReference, BitwiseAnd, BitwiseOr, BitwiseXor, Coalesce, Expression, IntegralDivide, Or, Pmod, Remainder}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, RightOuter}
    import org.apache.spark.sql.catalyst.plans.logical.LocalRelation
    import org.apache.spark.sql.internal.SQLConf

    val x = AttributeReference("x", LongType)()
    val y = AttributeReference("y", LongType)()
    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", LongType)()
    val eq = EqualTo(x, a)
    val other = EqualTo(b, y)
    val join = Join(LocalRelation(x, y), LocalRelation(a, b), LeftOuter,
      Some(And(eq, other)), JoinHint.NONE)
    def rewrite(p: LogicalPlan): LogicalPlan = RapidsPipelinedExchangeUtils.simplifyUnmatchedRows(p)

    Seq(a, b).foreach { key =>
      val original = Project(Seq(y, x), Filter(IsNull(key), join))
      val rewritten = rewrite(original)
      assertResult(Project(Seq(y, x), join.copy(joinType = LeftAnti)))(rewritten)
      assertResult(original.output)(rewritten.output)
      assertResult(rewritten)(rewrite(rewritten))
    }
    val single = join.copy(condition = Some(eq))
    val probe = Project(Seq(x), Filter(IsNull(a), single))
    val disabled = new SQLConf
    disabled.setConfString("spark.sql.autoBroadcastJoinThreshold", "-1")
    SQLConf.withExistingConf(disabled) {
      assertResult(probe)(rewrite(probe))
    }
    val value = Alias(Coalesce(Seq(b, y)), "v")()
    val projected = probe.copy(projectList = Seq(x, b, value))
    val restored = rewrite(projected)
    val Project(outputs, Project(columns, anti: Join)) = restored
    assertResult(single.copy(joinType = LeftAnti))(anti)
    assertResult(Seq(x, y, Alias(Literal.create(null, LongType), b.name)(
      exprId = b.exprId, explicitMetadata = Some(b.metadata))))(columns)
    assertResult(projected.projectList)(outputs)
    assert(restored.resolved && restored.output == projected.output)
    assertResult(restored)(rewrite(restored))

    val mirrored = single.copy(left = single.right, right = single.left, joinType = RightOuter)
    assertResult(restored)(rewrite(projected.copy(child = Filter(IsNull(a), mirrored))))
    Seq(x, b).foreach { attr =>
      val unchanged = projected.copy(child = Filter(IsNull(attr), mirrored))
      assertResult(unchanged)(rewrite(unchanged))
    }

    val bothNull = And(IsNull(b), IsNull(a))
    val eitherNull = Or(IsNull(a), IsNull(b))
    val mixed = join.copy(condition = Some(And(eq, EqualNullSafe(b, y))))
    val antiMixed = Project(columns, mixed.copy(joinType = LeftAnti))
    Seq(IsNull(a), bothNull).foreach { test =>
      assertResult(projected.copy(child = antiMixed))(
        rewrite(projected.copy(child = Filter(test, mixed))))
    }
    Seq(IsNull(b), eitherNull).foreach { test =>
      val unchanged = projected.copy(child = Filter(test, mixed))
      assertResult(unchanged)(rewrite(unchanged))
    }
    // A null-safe key can witness a match when its probe is never null.
    val filteredProbe = mixed.copy(left = Filter(IsNotNull(y), mixed.left))
    val filled = single.copy(condition = Some(EqualNullSafe(Coalesce(Seq(y, Literal(0L))), b)))
    Seq(filteredProbe, filled).foreach { lookup =>
      val missing = Project(Seq(x), Filter(IsNull(b), lookup))
      assertResult(Project(Seq(x), lookup.copy(joinType = LeftAnti)))(rewrite(missing))
    }
    val nullableProbe = single.copy(condition = Some(EqualNullSafe(Coalesce(Seq(y, x)), b)))
    val keepNullPairs = Project(Seq(x), Filter(IsNull(b), nullableProbe))
    assertResult(keepNullPairs)(rewrite(keepNullPairs))

    val defaulted = join.copy(condition = Some(And(eq, EqualTo(
      Coalesce(Seq(y, Literal(1L))), Coalesce(Seq(b, Literal(1L)))))))
    assertResult(Project(Seq(x), defaulted.copy(joinType = LeftAnti)))(
      rewrite(Project(Seq(x), Filter(IsNull(a), defaulted))))
    val nullableDefault = Project(Seq(x), Filter(IsNull(b), defaulted))
    assertResult(nullableDefault)(rewrite(nullableDefault))
    val fallbackKeys = join.copy(condition = Some(And(eq, EqualTo(
      Coalesce(Seq(b, a)), Coalesce(Seq(y, x, Literal(0L)))))))
    assertResult(Project(Seq(x), fallbackKeys.copy(joinType = LeftAnti)))(
      rewrite(Project(Seq(x), Filter(IsNull(a), fallbackKeys))))

    // Neither nullable fallback input alone proves that a match was impossible.
    val fallbackKey = Coalesce(Seq(b, a))
    val key = Remainder(fallbackKey, Literal(5L))
    val bucketJoin = join.copy(condition = Some(EqualTo(y, key)))
    val alternatives = Coalesce(Seq(Pmod(a, Literal(3L)), IntegralDivide(b, Literal(2L))))
    Seq(IsNull(fallbackKey), bothNull, IsNull(key), IsNull(alternatives)).foreach { test =>
      val original = Project(Seq(x), Filter(test, bucketJoin))
      assertResult(Project(Seq(x), bucketJoin.copy(joinType = LeftAnti)))(rewrite(original))
    }
    Seq(IsNull(b), IsNull(a), eitherNull, IsNull(Pmod(b, Literal(3L))),
        IsNull(Coalesce(Seq(key, Literal(0L)))), IsNull(Remainder(key, x)),
        IsNull(IntegralDivide(key, Literal(-1L))), IsNull(Pmod(key, Literal(0L)))).foreach { test =>
      val original = Project(Seq(x), Filter(test, bucketJoin))
      assertResult(original)(rewrite(original))
    }
    Seq(EqualNullSafe(y, key), EqualTo(y, Coalesce(Seq(key, Literal(0L))))).foreach { cond =>
      Seq(bothNull, IsNull(key)).foreach { test =>
        val original = Project(Seq(x), Filter(test, join.copy(condition = Some(cond))))
        assertResult(original)(rewrite(original))
      }
    }

    Seq(Coalesce(Seq(b, x)), Coalesce(Seq(b, Remainder(a, Literal(0L)))),
        Literal(1L)).foreach { unsupported =>
      val unsafe = join.copy(condition = Some(And(eq, EqualTo(y, unsupported))))
      val original = Project(Seq(x), Filter(IsNull(a), unsafe))
      assertResult(original)(rewrite(original))
    }
    import org.apache.spark.sql.catalyst.expressions.{Add, EvalMode, Multiply, NumericEvalContext, Subtract}
    Seq(EvalMode.ANSI, EvalMode.TRY).foreach { mode =>
      val sum = Add(a, Literal(1L), NumericEvalContext(mode))
      val unsafe = join.copy(condition = Some(EqualTo(sum, x)))
      Seq(Filter(IsNull(a), unsafe), Filter(IsNull(sum), single)).foreach { filter =>
        val original = Project(Seq(x), filter)
        assertResult(original)(rewrite(original))
      }
    }
    val legacy = NumericEvalContext(EvalMode.LEGACY)
    val strictBinary = Seq[(Expression, Expression) => Expression](
      BitwiseAnd(_, _), BitwiseOr(_, _), BitwiseXor(_, _),
      Add(_, _, legacy), Subtract(_, _, legacy), Multiply(_, _, legacy))
    strictBinary.foreach { op =>
      // Both operands are required by separate equalities. A null-safe
      // equality on either operand would allow a null result on a match.
      val combinedTest = IsNull(op(a, b))
      val excluded = Project(Seq(x), Filter(combinedTest, join))
      assertResult(Project(Seq(x), join.copy(joinType = LeftAnti)))(rewrite(excluded))
      val optionalKey = Project(Seq(x), Filter(combinedTest, mixed))
      assertResult(optionalKey)(rewrite(optionalKey))
      val nestedTest = IsNull(Pmod(op(a, b), Literal(3L)))
      assertResult(rewrite(excluded))(rewrite(Project(Seq(x), Filter(nestedTest, join))))

      val masked = op(Literal(15L), fallbackKey)
      val lookup = join.copy(condition = Some(EqualTo(op(x, Literal(7L)), masked)))
      Seq(IsNull(masked), IsNull(op(fallbackKey, Literal(3L))), bothNull).foreach { test =>
        val original = Project(Seq(x), Filter(test, lookup))
        assertResult(Project(Seq(x), lookup.copy(joinType = LeftAnti)))(rewrite(original))
      }
      val combined = join.copy(condition = Some(EqualTo(y, op(a, b))))
      val missing = Project(Seq(x), Filter(IsNull(b), combined))
      assertResult(Project(Seq(x), combined.copy(joinType = LeftAnti)))(rewrite(missing))
      // Neither input alone is known to be null, but the complete key is
      // required for an ordinary equality match.
      val maskedPair = BitwiseAnd(op(a, b), Literal(15L))
      val pair = join.copy(condition = Some(EqualTo(maskedPair, y)))
      val missingPair = Project(Seq(x), Filter(IsNull(maskedPair), pair))
      assertResult(Project(Seq(x), pair.copy(joinType = LeftAnti)))(rewrite(missingPair))
      // Testing the inner expression also rules out the masked key. For
      // COALESCE we need evidence that every alternative is null.
      val inner = IsNull(op(a, b))
      assertResult(Project(Seq(x), pair.copy(joinType = LeftAnti)))(
        rewrite(Project(Seq(x), Filter(inner, pair))))
      val alt = AttributeReference("alt", LongType)()
      val choice = pair.copy(right = LocalRelation(a, b, alt),
        condition = Some(EqualTo(Coalesce(Seq(maskedPair, alt)), y)))
      val partial = Project(Seq(x), Filter(inner, choice))
      assertResult(partial)(rewrite(partial))
      assertResult(Project(Seq(x), choice.copy(joinType = LeftAnti)))(
        rewrite(Project(Seq(x), Filter(And(inner, IsNull(alt)), choice))))
      val ambiguous = Project(Seq(x), Filter(And(IsNull(maskedPair), IsNull(x)), pair))
      assertResult(ambiguous)(rewrite(ambiguous))
      val safe = pair.copy(condition = Some(EqualNullSafe(maskedPair, y)))
      val nullableInner = Project(Seq(x), Filter(inner, safe))
      assertResult(nullableInner)(rewrite(nullableInner))
      val nullable = Project(Seq(x), Filter(IsNull(maskedPair), safe))
      assertResult(nullable)(rewrite(nullable))
      val fallback = Coalesce(Seq(maskedPair, Literal(0L)))
      val defaultKey = pair.copy(condition = Some(EqualTo(fallback, y)))
      val padded = Project(Seq(x), Filter(IsNull(fallback), defaultKey))
      assertResult(padded)(rewrite(padded))
      Seq(op(a, b), op(a, x), op(a, Literal.create(null, LongType))).foreach { expr =>
        val original = Project(Seq(x), Filter(IsNull(expr), single))
        assertResult(original)(rewrite(original))
      }
    }
    val buckets = Seq[(Expression, Expression) => Expression](
      IntegralDivide(_, _), Remainder(_, _), Pmod(_, _))
    buckets.foreach { bucket =>
      def bucketed(width: Expression): Join = join.copy(condition = Some(And(eq,
        EqualTo(bucket(y, Literal(5L)), bucket(b, width)))))
      val bands = bucketed(Literal(5L))
      assertResult(Project(Seq(x), bands.copy(joinType = LeftAnti)))(
        rewrite(Project(Seq(x), Filter(IsNull(a), bands))))
      Seq(Literal(0L), Literal(-1L), x, a).foreach { divisor =>
        val original = Project(Seq(x), Filter(IsNull(a), bucketed(divisor)))
        assertResult(original)(rewrite(original))
        val nested = join.copy(condition = Some(And(eq, EqualTo(y,
          Coalesce(Seq(bucket(b, divisor), Literal(0L)))))))
        val invalid = Project(Seq(x), Filter(IsNull(a), nested))
        assertResult(invalid)(rewrite(invalid))
      }
    }
    val composite = projected.copy(child = Filter(eitherNull, join))
    assertResult(projected.copy(child = Project(columns, join.copy(joinType = LeftAnti))))(
      rewrite(composite))
    val filtered = Filter(IsNotNull(b), single.right)
    val nullSafe = single.copy(right = filtered, condition = Some(EqualNullSafe(x, a)))
    val witnessed = projected.copy(child = Filter(IsNull(b), nullSafe))
    assertResult(projected.copy(child = Project(columns, nullSafe.copy(joinType = LeftAnti))))(
      rewrite(witnessed))
    val ambiguous = projected.copy(child = Filter(IsNull(a), nullSafe))
    assertResult(ambiguous)(rewrite(ambiguous))
    val expected = Project(columns, single.copy(right = filtered, joinType = LeftAnti))
    Seq(single.copy(right = filtered), mirrored.copy(left = filtered)).foreach { outer =>
      Seq(IsNull(b), eitherNull).foreach { test =>
        assertResult(projected.copy(child = expected))(
          rewrite(projected.copy(child = Filter(test, outer))))
      }
    }
    val c = AttributeReference("c", LongType)()
    val wide = single.copy(right = Filter(IsNotNull(b), LocalRelation(a, b, c)))
    val fallback = Filter(IsNull(Coalesce(Seq(c, b))), wide)
    assertResult(Project(Seq(x), wide.copy(joinType = LeftAnti)))(
      rewrite(Project(Seq(x), fallback)))
    val guard = Or(IsNotNull(b), EqualTo(a, Literal(3L)))
    val optional = single.copy(right = Filter(guard, single.right))
    val nullable = projected.copy(child = Filter(IsNull(b), optional))
    assertResult(nullable)(rewrite(nullable))
    Seq(single, mirrored).foreach { outer =>
      assertResult(restored)(rewrite(projected.copy(child = Filter(bothNull, outer))))
      val coalesced = IsNull(Coalesce(Seq(b, a)))
      assertResult(restored)(rewrite(projected.copy(child = Filter(coalesced, outer))))
      val nested = And(IsNull(a), Or(IsNull(b), IsNull(a)))
      assertResult(restored)(rewrite(projected.copy(child = Filter(nested, outer))))
      Seq(And(IsNull(a), IsNull(y)), And(IsNull(a), IsNotNull(b)),
        eitherNull, Or(bothNull, IsNull(b)), And(IsNull(a), Or(IsNull(b), IsNull(y))),
        IsNull(Coalesce(Seq(a, y))), IsNull(Coalesce(Seq(a, Literal(0L)))),
        Or(coalesced, IsNull(b)), And(IsNull(a), IsNull(Coalesce(Seq(b, y))))
      ).foreach { test =>
        val unchanged = projected.copy(child = Filter(test, outer))
        assertResult(unchanged)(rewrite(unchanged))
      }
    }

    Seq(probe.copy(child = Filter(IsNull(b), single)),
      probe.copy(child = Filter(IsNull(x), single)),
      probe.copy(child = Filter(IsNull(a), join.copy(joinType = Inner))),
      probe.copy(child = Filter(IsNull(a), join.copy(condition = Some(Or(eq, other))))),
      probe.copy(child = Filter(IsNull(a), join.copy(condition = Some(EqualNullSafe(x, a)))))
    ).foreach { p =>
      assertResult(p)(rewrite(p))
    }
  }

  test("Unmatched rows use distinct build keys only when they fit a broadcast") {
    import org.apache.spark.sql.catalyst.expressions.{AttributeMap, AttributeReference}
    import org.apache.spark.sql.catalyst.plans.LeftAnti
    import org.apache.spark.sql.catalyst.plans.logical.{ColumnStat, LocalRelation, Statistics}
    import org.apache.spark.sql.internal.SQLConf

    val x = AttributeReference("x", LongType)()
    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", LongType)()
    val left = LocalRelation(Seq(x), Seq.fill(100)(InternalRow(1L)))
    val c = AttributeReference("c", LongType)()
    val right = new LocalRelation(Seq(a, b, c)) {
      override def computeStats(): Statistics = {
        val keyStats = ColumnStat(distinctCount = Some(2), nullCount = Some(0))
        val span = ColumnStat(min = Some(-8L), max = Some(5L))
        Statistics(3200, Some(100), AttributeMap(Seq(a -> keyStats, b -> span)))
      }
    }
    val join = Join(left, right, LeftOuter, Some(EqualTo(x, a)), JoinHint.NONE)
    val probe = Project(Seq(x), Filter(IsNull(a), join))
    val conf = new SQLConf
    conf.setConfString("spark.sql.cbo.enabled", "true")
    conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "64")
    SQLConf.withExistingConf(conf) {
      def rewrite(p: LogicalPlan): LogicalPlan =
        RapidsPipelinedExchangeUtils.simplifyUnmatchedRows(p)
      val keys = Aggregate(Seq(a), Seq(a), right)
      val expected = Project(Seq(x), join.copy(right = keys, joinType = LeftAnti))
      assertResult(expected)(rewrite(probe))
      assertResult(expected)(rewrite(expected))
      val payload = probe.copy(child = Filter(IsNull(b), join))
      assertResult(payload)(rewrite(payload))

      def ranged(test: org.apache.spark.sql.catalyst.expressions.Expression): Project =
        probe.copy(child = Filter(IsNull(a), join.copy(
          condition = Some(And(test, EqualTo(x, a))))))

      import org.apache.spark.sql.catalyst.expressions.LessThan
      import org.apache.spark.sql.catalyst.expressions.aggregate.{Max, Min}

      Seq(GreaterThan(b, x) -> Max(b), LessThanOrEqual(x, b) -> Max(b),
        LessThan(b, x) -> Min(b), GreaterThanOrEqual(x, b) -> Min(b)).foreach {
        case (test, bound) =>
          val result = rewrite(ranged(test))
          val Project(_, Join(_, agg: Aggregate, LeftAnti, Some(condition), _)) = result
          assert(result.resolved && result.output == probe.output)
          assert(agg.groupingExpressions == Seq(a))
          val Alias(expr: AggregateExpression, _) = agg.aggregateExpressions.last
          assert(expr.aggregateFunction == bound)
          val comparison = test.transform { case attr: Attribute if attr == b => agg.output.last }
          assert(condition == And(EqualTo(x, a), comparison))
          assertResult(result)(rewrite(result))
      }
      val interval = ranged(And(GreaterThan(b, x), LessThan(a, x)))
      val local = ranged(LessThan(a, b))
      Seq(interval, local).foreach(p => assertResult(p)(rewrite(p)))

      import org.apache.spark.sql.catalyst.expressions.{Add, EvalMode, NumericEvalContext, Subtract}
      val legacy = NumericEvalContext(EvalMode.LEGACY)
      Seq(LeftSemi, LeftAnti).foreach { kind =>
        val membership = join.copy(joinType = kind)
        assertResult(membership.copy(right = keys))(rewrite(membership))
        val test = GreaterThan(b, x)
        val range = membership.copy(condition = Some(And(EqualTo(x, a), test)))
        val result = rewrite(range)
        val Join(_, agg: Aggregate, actual, condition, _) = result
        assert(actual == kind && result.resolved && result.output == left.output)
        assert(condition.contains(And(EqualTo(x, a), GreaterThan(agg.output.last, x))))
        assertResult(result)(rewrite(result))

        import org.apache.spark.sql.catalyst.expressions.Or
        Seq(EqualTo(x, b), EqualTo(b, x)).foreach { comparison =>
          val different = membership.copy(condition = Some(And(EqualTo(x, a), Not(comparison))))
          val rewritten = rewrite(different)
          val Join(_, bounds: Aggregate, polarity, predicate, _) = rewritten
          assert(polarity == kind && rewritten.resolved && rewritten.output == left.output)
          assert(bounds.groupingExpressions == Seq(a))
          val functions = bounds.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
          assertResult(Seq(Min(b), Max(b)))(functions)
          assert(predicate.contains(And(EqualTo(x, a),
            Or(LessThan(bounds.output(1), x), GreaterThan(bounds.output(2), x)))))
          assertResult(rewritten)(rewrite(rewritten))
        }
        val y = AttributeReference("y", LongType)()
        val probes = LocalRelation(Seq(x, y), Seq.fill(100)(InternalRow(1L, 2L)))
        def paired(test: org.apache.spark.sql.catalyst.expressions.Expression): Join =
          membership.copy(left = probes, condition = Some(And(EqualTo(x, a), test)))

        val measure = Subtract(Literal(100L), b, legacy)
        val threshold = Add(y, Literal(1L), legacy)
        val computed = paired(And(LessThan(measure, threshold), GreaterThanOrEqual(x, measure)))
        val reducedRange = rewrite(computed)
        val Join(_, extrema: Aggregate, mode, Some(predicate), _) = reducedRange
        assert(reducedRange.resolved && mode == kind && reducedRange.output == probes.output)
        val Seq(_, Alias(minimum: AggregateExpression, _)) = extrema.aggregateExpressions
        assert(minimum.aggregateFunction == Min(measure))
        assert(predicate == And(EqualTo(x, a), And(LessThan(extrema.output.last, threshold),
          GreaterThanOrEqual(x, extrema.output.last))))
        assertResult(reducedRange)(rewrite(reducedRange))

        val different = Not(EqualTo(threshold, measure))
        val required = GreaterThan(c, Literal(2L))
        val reducedDiff = rewrite(paired(And(required, different)))
        val Join(_, diffBounds: Aggregate, diffKind, Some(checkDiff), _) = reducedDiff
        assert(reducedDiff.resolved && diffKind == kind && reducedDiff.output == probes.output)
        val input = org.apache.spark.sql.catalyst.expressions.If(
          required, measure, Literal.create(null, LongType))
        assertResult(Seq(Min(input), Max(input))) {
          diffBounds.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
        }
        assert(checkDiff == And(EqualTo(x, a), Or(LessThan(diffBounds.output(1), threshold),
          GreaterThan(diffBounds.output(2), threshold))))
        assertResult(reducedDiff)(rewrite(reducedDiff))

        // Two bounds fit the original budget. A third aggregate for a
        // presence flag requires a larger threshold.
        def rewriteWithFlag(original: Join): LogicalPlan = {
          assertResult(original)(rewrite(original))
          conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "80")
          try {
            rewrite(original)
          } finally {
            conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "64")
          }
        }

        locally {
          val mismatch = Not(EqualNullSafe(measure, threshold))
          val reduced = rewriteWithFlag(paired(And(required, mismatch)))
          val Join(_, summary: Aggregate, polarity, Some(check), _) = reduced
          assert(reduced.resolved && polarity == kind && reduced.output == probes.output)
          val hasNull = org.apache.spark.sql.catalyst.expressions.If(
            And(IsNull(measure), required), Literal(1), Literal(0))
          assertResult(Seq(Min(input), Max(input), Max(hasNull))) {
            summary.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          val Seq(_, low, high, flag) = summary.output
          assert(check == And(EqualTo(x, a),
            Or(Or(LessThan(low, threshold), GreaterThan(high, threshold)),
              Or(And(IsNull(threshold), IsNotNull(low)),
                And(IsNotNull(threshold), EqualTo(flag, Literal(1)))))))
        }

        val unsafe = Add(b, Literal(1L), NumericEvalContext(EvalMode.ANSI))
        Seq(Not(EqualTo(unsafe, y)), Not(EqualTo(Add(b, x, legacy), y)),
          And(different, Not(EqualTo(c, x))), Not(EqualTo(b, c)),
          LessThan(unsafe, y), LessThan(Add(b, x, legacy), y),
          And(LessThan(measure, y), LessThan(b, x))).foreach { test =>
          assertResult(paired(test))(rewrite(paired(test)))
        }

        Seq(And(LessThan(b, x), GreaterThanOrEqual(y, b)) -> Min(b),
          And(GreaterThan(b, y), LessThanOrEqual(x, b)) -> Max(b)).foreach {
          case (predicate, fn) =>
            val plan = rewrite(paired(predicate))
            val Join(_, summary: Aggregate, actualKind, condition, _) = plan
            assert(plan.resolved && actualKind == kind && plan.output == probes.output)
            val Seq(_, Alias(e: AggregateExpression, _)) = summary.aggregateExpressions
            assert(e.aggregateFunction == fn)
            val expectedTest = predicate.transform {
              case attr: Attribute if attr == b => summary.output.last
            }
            assert(condition.contains(And(EqualTo(x, a), expectedTest)))
            assertResult(plan)(rewrite(plan))
        }
        // Different rows can satisfy the two tests without any row satisfying both.
        Seq(And(LessThan(b, x), GreaterThan(b, y)),
          And(LessThan(b, x), LessThan(c, y))).foreach { predicate =>
          assertResult(paired(predicate))(rewrite(paired(predicate)))
        }

        val outside = Or(LessThan(b, x), LessThanOrEqual(x, c))
        val either = membership.copy(condition = Some(And(EqualTo(x, a), outside)))
        val Join(_, limits: Aggregate, actualKind, testEither, _) = rewrite(either)
        assert(actualKind == kind && limits.groupingExpressions == Seq(a))
        assertResult(Seq(Min(b), Max(c)))(limits.aggregateExpressions.collect {
          case Alias(e: AggregateExpression, _) => e.aggregateFunction
        })
        assert(testEither.contains(And(EqualTo(x, a),
          Or(LessThan(limits.output(1), x), LessThanOrEqual(x, limits.output(2))))))

        // A different subset of build rows supplies each bound.
        import org.apache.spark.sql.catalyst.expressions.If
        val first = GreaterThan(c, Literal(4L))
        val second = EqualTo(Literal(2L), c)
        locally {
          import org.apache.spark.sql.catalyst.expressions.{Greatest, Least}
          val complete = And(IsNotNull(b), IsNotNull(c))
          val absent = Literal.create(null, LongType)
          val upper = paired(And(LessThan(b, y), GreaterThan(y, c)))
          val lower = paired(And(GreaterThanOrEqual(b, y), LessThanOrEqual(y, c)))
          Seq(upper -> Min(If(complete, Greatest(Seq(b, c)), absent)),
              lower -> Max(If(complete, Least(Seq(b, c)), absent))).foreach {
            case (original, expected) =>
              val result = rewrite(original)
              val Join(_, summary: Aggregate, `kind`, Some(condition), _) = result
              assert(result.resolved && result.output == probes.output)
              val Seq(_, Alias(fn: AggregateExpression, _)) = summary.aggregateExpressions
              assert(fn.aggregateFunction == expected)
              val bound = summary.output.last
              val test = if (original == upper) LessThan(bound, y) else GreaterThanOrEqual(bound, y)
              assert(condition == And(EqualTo(x, a), test))
              assertResult(result)(rewrite(result))
          }
          val mixed = paired(And(LessThan(b, y), LessThanOrEqual(c, y)))
          val split = rewrite(mixed)
          val Join(_, summary: Aggregate, `kind`, Some(condition), _) = split
          val useStrict = GreaterThanOrEqual(b, c)
          assertResult(Seq(Min(If(And(complete, useStrict), b, absent)),
              Min(If(And(complete, Not(useStrict)), c, absent)))) {
            summary.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          assert(condition == And(EqualTo(x, a),
            Or(LessThan(summary.output(1), y), LessThanOrEqual(summary.output(2), y))))
          assertResult(split)(rewrite(split))
          val optionalB = Or(IsNull(b), LessThan(b, y))
          val optionalC = Or(GreaterThan(y, c), IsNull(c))
          val optional = rewrite(paired(And(optionalB, optionalC)))
          val Join(_, limits: Aggregate, `kind`, Some(matches), _) = optional
          val unbounded = And(IsNull(b), IsNull(c))
          assertResult(Seq(Min(Greatest(Seq(b, c))),
              Max(If(unbounded, Literal(1), Literal(0))))) {
            limits.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          assert(matches == And(EqualTo(x, a), Or(LessThan(limits.output(1), y),
            EqualTo(limits.output(2), Literal(1)))))
          assert(optional.resolved && optional.output == probes.output)
          assertResult(optional)(rewrite(optional))
          val inclusiveC = LessThanOrEqual(c, y)
          val mixedOptional = rewriteWithFlag(paired(And(optionalB, Or(IsNull(c), inclusiveC))))
          val Join(_, both: Aggregate, `kind`, Some(matchEither), _) = mixedOptional
          assertResult(Seq(Min(If(Or(IsNull(c), useStrict), b, absent)),
              Min(If(Or(IsNull(b), Not(useStrict)), c, absent)),
              Max(If(unbounded, Literal(1), Literal(0))))) {
            both.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          assert(matchEither == And(EqualTo(x, a),
            Or(Or(LessThan(both.output(1), y), LessThanOrEqual(both.output(2), y)),
              EqualTo(both.output(3), Literal(1)))))
          assert(mixedOptional.resolved && mixedOptional.output == probes.output)
          assertResult(mixedOptional)(rewrite(mixedOptional))

          // A missing required limit must reject the row, even if b is present.
          val required = rewrite(paired(And(optionalB, LessThan(c, y))))
          val Join(_, one: Aggregate, `kind`, Some(matchOne), _) = required
          val Seq(_, Alias(bound: AggregateExpression, _)) = one.aggregateExpressions
          assert(bound.aggregateFunction == Min(If(IsNotNull(c), Greatest(Seq(b, c)), absent)))
          assert(matchOne == And(EqualTo(x, a), LessThan(one.output(1), y)))
          assertResult(required)(rewrite(required))
          Seq(Or(IsNull(c), LessThan(c, x)), Or(IsNull(c), GreaterThan(c, y)),
            Or(IsNull(b), LessThan(c, y))).foreach { other =>
            val incompatible = paired(And(optionalB, other))
            assertResult(incompatible)(rewrite(incompatible))
          }
          val unrelated = paired(And(LessThan(b, y), LessThanOrEqual(c, x)))
          assertResult(unrelated)(rewrite(unrelated))
        }
        val guarded = paired(Or(And(first, GreaterThan(b, x)), And(LessThan(b, y), second)))
        val optimized = rewrite(guarded)
        val Join(_, grouped: Aggregate, polarity, check, _) = optimized
        assert(optimized.resolved && polarity == kind && optimized.output == probes.output)
        val missing = Literal.create(null, LongType)
        assertResult(Seq(Max(If(first, b, missing)), Min(If(second, b, missing)))) {
          grouped.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
        }
        assert(check.contains(And(EqualTo(x, a),
          Or(GreaterThan(grouped.output(1), x), LessThan(grouped.output(2), y)))))
        assertResult(optimized)(rewrite(optimized))
        // Every test in a build guard must hold on the same row. Probe tests
        // must stay in their own alternative, including for anti joins.
        val build = And(first, LessThan(b, Literal(8L)))
        val guard = GreaterThan(y, Literal(4L))
        val flags = rewrite(paired(Or(And(guard, build), second)))
        val Join(_, summary: Aggregate, flagKind, flagTest, _) = flags
        assert(flags.resolved && flags.output == probes.output && flagKind == kind)
        assertResult(Seq(build, second).map(g => Max(If(g, Literal(1), Literal(0))))) {
          summary.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
        }
        assert(flagTest.contains(And(EqualTo(x, a),
          Or(And(EqualTo(summary.output(1), Literal(1)), guard),
            EqualTo(summary.output(2), Literal(1))))))
        assertResult(flags)(rewrite(flags))
        val mixedRange = rewrite(paired(Or(first, LessThan(b, x))))
        assert(mixedRange.resolved && mixedRange.children.last.isInstanceOf[Aggregate])
        val guardedRange = paired(Or(And(guard, And(first, LessThan(b, x))),
          And(GreaterThan(b, y), LessThan(x, Literal(9L)))))
        val reduced = rewrite(guardedRange)
        val Join(_, limitsByKey: Aggregate, reducedKind, reducedTest, _) = reduced
        assert(reduced.resolved && reduced.output == probes.output && reducedKind == kind)
        assertResult(Seq(Min(If(first, b, missing)), Max(b))) {
          limitsByKey.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
        }
        assert(reducedTest.contains(And(EqualTo(x, a),
          Or(And(LessThan(limitsByKey.output(1), x), guard),
            And(GreaterThan(limitsByKey.output(2), y), LessThan(x, Literal(9L)))))))
        assertResult(reduced)(rewrite(reduced))

        // A common build guard must mask both extrema. A common probe guard
        // must not discard an unmatched probe from an anti join.
        locally {
          val choices = Or(LessThan(b, x), GreaterThan(b, y))
          val common = And(first, guard)
          val original = paired(And(common, choices))
          val result = rewrite(original)
          val Join(_, bounds: Aggregate, actual, Some(predicate), _) = result
          assert(result.resolved && result.output == probes.output && actual == kind)
          assertResult(Seq(Min(If(first, b, missing)), Max(If(first, b, missing)))) {
            bounds.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          val Seq(_, low, high) = bounds.output
          assert(predicate == And(EqualTo(x, a),
            Or(And(LessThan(low, x), guard), And(GreaterThan(high, y), guard))))
          assertResult(result)(rewrite(result))

          // Overlapping choices on one side form a single mask. Keep the
          // probe mask on the join even when the build mask admits no rows.
          val eligible = Or(build, LessThan(c, Literal(7L)))
          val probe = Or(guard, IsNull(y))
          val filtered = rewrite(paired(And(And(eligible, probe), choices)))
          val Join(_, masked: Aggregate, `kind`, Some(condition), _) = filtered
          assert(filtered.resolved && filtered.output == probes.output)
          assertResult(Seq(Min(If(eligible, b, missing)), Max(If(eligible, b, missing)))) {
            masked.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          val Seq(_, minimum, maximum) = masked.output
          assert(condition == And(EqualTo(x, a), Or(And(LessThan(minimum, x), probe),
            And(GreaterThan(maximum, y), probe))))
          assertResult(filtered)(rewrite(filtered))

          // Null list entries can make a miss unknown. Preserve the original
          // membership expressions on both sides of the join.
          import org.apache.spark.sql.catalyst.expressions.InSet
          val members = InSet(c, Set[Any](2L, 5L, null))
          val allowed = In(y, Seq(Literal(3L), missing))
          val selected = rewrite(paired(And(And(members, allowed), choices)))
          val Join(_, groups: Aggregate, `kind`, Some(checkMembers), _) = selected
          assert(selected.resolved && selected.output == probes.output)
          assertResult(Seq(Min(If(members, b, missing)), Max(If(members, b, missing)))) {
            groups.aggregateExpressions.collect {
              case Alias(e: AggregateExpression, _) => e.aggregateFunction
            }
          }
          val Seq(_, lo, hi) = groups.output
          assert(checkMembers == And(EqualTo(x, a), Or(And(LessThan(lo, x), allowed),
            And(GreaterThan(hi, y), allowed))))
          assertResult(selected)(rewrite(selected))
          val correlated = paired(And(In(c, Seq(x, Literal(1L))), choices))
          assertResult(correlated)(rewrite(correlated))

          // Keep the first matching branch, including a null result. The
          // probe expression must be evaluated against the grouped bound.
          locally {
            import org.apache.spark.sql.catalyst.expressions.CaseWhen
            val value = CaseWhen(Seq(first -> b, eligible -> c))
            val threshold = If(guard, x, y)
            val original = paired(LessThan(value, threshold))
            val result = rewrite(original)
            val Join(_, summary: Aggregate, `kind`, Some(condition), _) = result
            assert(result.resolved && result.output == probes.output)
            val Seq(_, Alias(fn: AggregateExpression, _)) = summary.aggregateExpressions
            assert(fn.aggregateFunction == Min(value))
            assert(condition == And(EqualTo(x, a), LessThan(summary.output.last, threshold)))
            assertResult(result)(rewrite(result))

            Seq(If(guard, b, c), If(first, b, y), value.copy(elseValue = Some(x))).foreach {
              mixed =>
                val unsafe = paired(LessThan(mixed, y))
                assertResult(unsafe)(rewrite(unsafe))
            }
          }

          val nested = paired(Or(And(first, choices), IsNull(y)))
          assert(rewrite(nested).children.last.isInstanceOf[Aggregate])
          val unsupported = paired(And(first, Or(LessThan(b, x), EqualTo(b, y))))
          val multiple = paired(And(common, And(choices, Or(IsNull(c), IsNull(y)))))
          Seq(unsupported, multiple).foreach(p => assertResult(p)(rewrite(p)))
        }

        // A probe-only alternative needs a matching key but no build measure.
        val optional = And(GreaterThan(x, Literal(4L)), IsNull(y))
        val withNull = paired(Or(optional, Or(IsNull(b), LessThan(b, y))))
        val compact = rewrite(withNull)
        val Join(_, lookup: Aggregate, joinKind, tests, _) = compact
        assert(compact.resolved && joinKind == kind && compact.output == probes.output)
        assertResult(Seq(Max(If(IsNull(b), Literal(1), Literal(0))), Min(b))) {
          lookup.aggregateExpressions.collect {
            case Alias(e: AggregateExpression, _) => e.aggregateFunction
          }
        }
        assert(tests.contains(And(EqualTo(x, a), Or(Or(optional,
          EqualTo(lookup.output(1), Literal(1))), LessThan(lookup.output(2), y)))))
        assertResult(compact)(rewrite(compact))
        val onlyProbe = paired(Or(guard, IsNull(y)))
        assertResult(onlyProbe.copy(right = keys))(rewrite(onlyProbe))
        val flagOrProbe = rewrite(paired(Or(guard, first)))
        assert(flagOrProbe.resolved && flagOrProbe.children.last.output.size == 2)
        val intervalTest = And(LessThan(b, x), GreaterThan(b, y))
        Seq(And(guard, intervalTest), Or(guard, intervalTest)).foreach { p =>
          assertResult(paired(p))(rewrite(paired(p)))
        }

        val mixed = membership.copy(condition = Some(And(EqualTo(x, a),
          Or(LessThan(b, x), EqualTo(x, b)))))
        assertResult(mixed)(rewrite(mixed))

        val nullSafe = membership.copy(condition = Some(And(EqualTo(x, a),
          Not(EqualNullSafe(x, b)))))
        assertResult(nullSafe)(rewrite(nullSafe))
        val nullableKeys = membership.copy(condition = Some(EqualNullSafe(x, a)))
        assertResult(nullableKeys.copy(right = keys))(rewrite(nullableKeys))
        Seq(test, And(range.condition.get, LessThan(b, x))).foreach { c =>
          val unsupported = membership.copy(condition = Some(c))
          assertResult(unsupported)(rewrite(unsupported))
        }
      }

      import org.apache.spark.sql.catalyst.expressions.{BitwiseAnd, Coalesce, IntegralDivide, Pmod, Remainder}
      val bound = GreaterThan(c, x)
      def bucketJoin(key: org.apache.spark.sql.catalyst.expressions.Expression): Join =
        join.copy(condition = Some(And(And(EqualTo(x, a), EqualTo(x, key)), bound)))

      // Three groups for a, including null, at 32 bytes per summary row.
      // With divisor 3, pmod has three values and % has five, plus null.
      val mask = BitwiseAnd(b, Literal(5L))
      // DIV truncates [-8, 5] to [-2, 1], giving four values plus null.
      Seq(mask -> 5, Pmod(b, Literal(3L)) -> 4, Remainder(b, Literal(3L)) -> 6,
        Coalesce(Seq(mask, Literal(-1L))) -> 6,
        Coalesce(Seq(Pmod(b, Literal(3L)), mask)) -> 8,
        Coalesce(Seq(mask, a)) -> 7,
        IntegralDivide(b, Literal(3L)) -> 5,
        IntegralDivide(Subtract(b, Literal(2L), legacy), Literal(3L)) -> 6,
        IntegralDivide(Subtract(Literal(2L), b, legacy), Literal(3L)) -> 6,
        IntegralDivide(Add(b, Literal(2L), legacy), Literal(3L)) -> 6).foreach {
        case (key, buckets) =>
          val missing = Project(Seq(x), Filter(IsNull(a), bucketJoin(key)))
          val budget = 3 * buckets * 32
          conf.setConfString("spark.sql.autoBroadcastJoinThreshold", (budget - 1).toString)
          assertResult(missing)(rewrite(missing))
          conf.setConfString("spark.sql.autoBroadcastJoinThreshold", budget.toString)
          val reduced = rewrite(missing)
          val Project(_, Join(_, summary: Aggregate, LeftAnti, Some(test), _)) = reduced
          assert(summary.groupingExpressions == Seq(a, key))
          assert(test == And(And(EqualTo(x, a), EqualTo(x, summary.output(1))),
            GreaterThan(summary.output.last, x)))
          assert(reduced.resolved && reduced.output == missing.output)
          assertResult(reduced)(rewrite(reduced))

          // Equality-only membership needs just the two keys, including a
          // null bucket for null-safe equality, and no extremum column.
          val condition = And(EqualTo(x, a), EqualNullSafe(key, x))
          val keyBudget = 3 * buckets * 24
          Seq(LeftSemi, LeftAnti).foreach { kind =>
            val lookup = join.copy(joinType = kind, condition = Some(condition))
            conf.setConfString("spark.sql.autoBroadcastJoinThreshold", (keyBudget - 1).toString)
            assertResult(lookup)(rewrite(lookup))
            conf.setConfString("spark.sql.autoBroadcastJoinThreshold", keyBudget.toString)
            val result = rewrite(lookup)
            val Join(_, grouped: Aggregate, `kind`, Some(predicate), hint) = result
            import org.apache.spark.sql.catalyst.plans.logical.BROADCAST
            assert(hint == JoinHint(None, Some(HintInfo(strategy = Some(BROADCAST)))))
            assert(grouped.groupingExpressions == Seq(a, key) && grouped.output.size == 2)
            assert(predicate == And(EqualTo(x, a), EqualNullSafe(grouped.output.last, x)))
            assert(result.resolved && result.output == lookup.output)
            assertResult(result)(rewrite(result))
          }
      }
      val hugeDivisor = Project(Seq(x), Filter(IsNull(a), bucketJoin(Remainder(b,
        Literal(Long.MaxValue)))))
      assertResult(hugeDivisor)(rewrite(hugeDivisor))
      val unbounded = bucketJoin(IntegralDivide(c, Literal(3L))).copy(joinType = LeftSemi)
      assertResult(unbounded)(rewrite(unbounded))
      // Even if the final offset cancels, the intermediate sum can wrap.
      val offset = Literal(Long.MaxValue)
      val wrapped = Subtract(Add(b, offset, legacy), offset, legacy)
      val unsafe = bucketJoin(IntegralDivide(wrapped, offset)).copy(joinType = LeftSemi)
      assertResult(unsafe)(rewrite(unsafe))
      val fallback = bucketJoin(Coalesce(Seq(mask, c))).copy(joinType = LeftSemi)
      assertResult(fallback)(rewrite(fallback))
      val masked = bucketJoin(mask)
      val unknown = masked.copy(condition = Some(And(And(EqualTo(x, c), EqualTo(x, mask)),
        bound)))
      val unchanged = Project(Seq(x), Filter(IsNull(c), unknown))
      assertResult(unchanged)(rewrite(unchanged))

      conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "1")
      assertResult(probe)(rewrite(probe))
      val medium = new LocalRelation(Seq(x)) {
        override def computeStats(): Statistics = Statistics(2000, Some(125))
      }
      val outer = join.copy(left = medium)
      val narrow = Project(Seq(a), right)
      assert(right.stats.sizeInBytes > medium.stats.sizeInBytes)
      assert(narrow.stats.sizeInBytes < medium.stats.sizeInBytes)
      assertResult(Project(Seq(x), outer.copy(right = narrow, joinType = LeftAnti)))(
        rewrite(Project(Seq(x), Filter(IsNull(a), outer))))
      val large = ranged(GreaterThan(b, x))
      assertResult(large)(rewrite(large))

      // Neither side can broadcast. Keep the original build and both equality
      // keys when the probe is larger, without materializing matched pairs.
      val y = AttributeReference("y", LongType)()
      val probes = LocalRelation(Seq(x, y), Seq.fill(200)(InternalRow(1L, 2L)))
      val pair = join.copy(left = probes, condition = Some(And(EqualTo(x, a), EqualTo(b, y))))
      val anti = pair.copy(joinType = LeftAnti)
      Seq(a, b).foreach { key =>
        val original = Project(Seq(y, x), Filter(IsNull(key), pair))
        val rewritten = rewrite(original)
        assertResult(Project(Seq(y, x), anti))(rewritten)
        assert(rewritten.resolved && rewritten.output == original.output)
        assertResult(rewritten)(rewrite(rewritten))
      }
      val nonKey = Project(Seq(x), Filter(IsNull(c), pair))
      assertResult(nonKey)(rewrite(nonKey))
      val residual = Project(Seq(x), Filter(IsNull(a), pair.copy(
        condition = Some(And(EqualTo(x, a), GreaterThan(b, y))))))
      assertResult(residual)(rewrite(residual))

      conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "256")
      val lookup = new LocalRelation(Seq(a, b)) {
        override def computeStats(): Statistics = {
          val stats = ColumnStat(distinctCount = Some(2), nullCount = Some(1))
          Statistics(2400, Some(100), AttributeMap(Seq(a -> stats, b -> stats)))
        }
      }
      val mixed = pair.copy(right = lookup, condition = Some(And(EqualTo(x, a),
        EqualNullSafe(y, b))))
      val grouped = Aggregate(Seq(a, b), Seq(a, b), lookup)
      assertResult(Project(Seq(x), mixed.copy(right = grouped, joinType = LeftAnti)))(
        rewrite(Project(Seq(x), Filter(IsNull(a), mixed))))

      conf.setConfString("spark.sql.autoBroadcastJoinThreshold", "64")
      conf.setConfString("spark.sql.cbo.enabled", "false")
      assertResult(probe)(rewrite(probe))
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
        // Exceed both the 32-value IN limit and the three-run limit. Otherwise AQE
        // can replace the pushed semi join with an exact predicate on the probe.
        val oddKeys = (1 to 65 by 2).map(i => s"($i)").mkString(", ")
        val dim = input("dim", s"(1), (NULL), $oddKeys AS t(d)")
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
        spark.conf.set(RapidsConf.SQL_ENABLED.key, "false")
        assert(strategy(semi).isEmpty)
        spark.conf.unset(RapidsConf.SQL_ENABLED.key)
        spark.conf.set(RapidsConf.SQL_MODE.key, "explainOnly")
        assert(strategy(semi).isEmpty)
        spark.conf.unset(RapidsConf.SQL_MODE.key)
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
    import org.apache.spark.sql.catalyst.expressions.{Coalesce, Or, ScalarSubquery}
    import org.apache.spark.sql.catalyst.plans.LeftAnti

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
          "(1,1,7), (2,1,7), (2,1,7), (2,2,8), (3,1,9), (NULL,1,7), " +
            "(3,1,9), (4,1,NULL) AS t(id,i,d)")
        val build = input("build",
          "(1,1,NULL), (1,1,1), (2,2,2), (NULL,1,0) AS t(k,j,v)")
        val dim = input("dim",
          "(7,2), (7,2), (7,3), (7,10), (8,3), (NULL,4), (7,NULL) AS t(day,ref)")
        def unmatched = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j"), "left_outer").where("k IS NULL")
        def withPayload = unmatched.selectExpr("id", "v", "coalesce(v, d) AS result")
        val expectedPayload = withPayload.collect().toList.sortBy(_.toString)
        def byValue = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j") && build("v") > 1, "left_outer")
          .where("v IS NULL").selectExpr("id", "v", "coalesce(v, d) AS result")
        val expectedByValue = byValue.collect().toList.sortBy(_.toString)
        assert(expectedByValue.contains(Row(1, null, 7)))
        val nullable = input("nullable", "(1,NULL), (2,NULL), (2,2), (NULL,0) AS t(x,y)")
        def mixedKeys = nullable.join(build, nullable("x") === build("k") &&
          (nullable("y") <=> build("v")), "left_outer")
          .where("k IS NULL").select("x", "y")
        val expectedMixed = mixedKeys.collect().toList.sortBy(_.toString)
        assert(expectedMixed == List(Row(2, null), Row(null, 0)))
        def defaultedKeys = nullable.join(build, nullable("x") === build("k") &&
          org.apache.spark.sql.functions.expr("coalesce(y, 2) = coalesce(v, 1)"), "left_outer")
          .where("k IS NULL").select("x", "y")
        val expectedDefaulted = defaultedKeys.collect().toList.sortBy(_.toString)
        assert(expectedDefaulted == List(Row(1, null), Row(null, 0)))
        val quantities = input("quantities",
          "(1, 4L, 0L), (1, -4L, 1L), (2, 6L, 0L), (2, NULL, 4L) AS t(x, qty, alt)")
        val returns = input("returns", "(1, 1L), (1, 3L), (2, 4L) AS t(k, units)")
        def bucketedKeys(test: String) = quantities.join(returns,
          quantities("x") === returns("k") && org.apache.spark.sql.functions.expr(test),
          "left_outer").where("k IS NULL").select("x", "qty")
        val bucketTests = Seq("qty DIV 5 = units DIV 5", "qty % 5L = units % 5L",
          "pmod(qty, 5L) = pmod(units, 5L)",
          "coalesce(qty, 9L) % 5L = coalesce(units, 9L) % 5L",
          "coalesce(pmod(qty, 5L), 9L) = coalesce(pmod(units, 5L), 9L)",
          "coalesce(qty, alt) % 5L = units % 5L")
        val expectedBuckets = bucketTests.map(bucketedKeys(_).collect().toList.sortBy(_.toString))
        val missingQty = List(Row(2, 6L), Row(2, null))
        val byRemainder = Row(1, -4L) :: Row(1, 4L) :: missingQty
        val byPmod = Row(1, 4L) :: missingQty
        // A default of 9 maps to bucket 4 before modulo and stays 9 after it.
        assertResult(Seq(missingQty, byRemainder, byPmod,
          byRemainder.filterNot(_.isNullAt(1)), byPmod,
          byRemainder.filterNot(_.isNullAt(1))))(expectedBuckets)
        def nullSafeKeys = nullable.join(build, (nullable("x") <=> build("k")) &&
          (nullable("y") <=> build("v")) && build("j").isNotNull, "left_outer")
          .where("j IS NULL").select("x", "y")
        val expectedNullSafe = nullSafeKeys.collect().toList
        assert(expectedNullSafe == List(Row(2, null)))
        val missing = unmatched.select("id", "d")
        def expectedRows(kind: String): List[Row] =
          missing.join(dim, missing("d") === dim("day"), kind)
            .collect().toList.sortBy(_.toString)
        val expected = expectedRows("left_semi")
        val excluded = expectedRows("left_anti")
        def expectedPairs(kind: String): List[Row] =
          missing.join(dim, missing("d") === dim("day") && dim("ref") === missing("id"), kind)
            .collect().toList.sortBy(_.toString)
        val pairs = expectedPairs("left_semi")
        val others = expectedPairs("left_anti")
        def expectedRange(kind: String): List[Row] =
          missing.join(dim, missing("d") === dim("day") && dim("ref") > missing("id"), kind)
            .collect().toList.sortBy(_.toString)
        val inRange = expectedRange("left_semi")
        val outOfRange = expectedRange("left_anti")
        def expectedAlternative(kind: String): List[Row] =
          missing.join(dim, missing("d") === dim("day") &&
            (dim("ref") === missing("id") || dim("ref") > missing("d")), kind)
            .collect().toList.sortBy(_.toString)
        val included = expectedAlternative("left_semi")
        val rejected = expectedAlternative("left_anti")
        assert(included == List(Row(2, 7), Row(2, 7), Row(null, 7)))
        assert(rejected == List(Row(3, 9), Row(3, 9), Row(4, null)))
        assert(pairs == List(Row(2, 7), Row(2, 7)))
        assert(excluded == List(Row(3, 9), Row(3, 9), Row(4, null)))
        assert(expected == List(Row(2, 7), Row(2, 7), Row(null, 7)))
        def optionalRows(kind: String, predicate: String = "k IS NULL OR j = 1",
            lookup: DataFrame = dim): List[Row] = {
          val optional = probe.join(build, probe("id") === build("k") &&
            probe("i") === build("j"), "left_outer")
            .where(predicate).select("id", "d", "j")
          optional.join(lookup, optional("d") === lookup("day") &&
            lookup("ref") > optional("id"), kind)
            .collect().toList.sortBy(_.toString)
        }
        val optionalSemi = optionalRows("left_semi")
        val optionalAnti = optionalRows("left_anti")
        assert(optionalSemi.count(_ == Row(1, 7, 1)) == 2)
        assert(!optionalSemi.exists(_.get(1) == 8))
        val defaultSemi = optionalRows("left_semi", "coalesce(v, 0) <= 1")
        val defaultAnti = optionalRows("left_anti", "1 >= coalesce(v, 0)")
        val bands = "(coalesce(v, 0) >= 0 AND coalesce(v, 0) < 1) OR coalesce(v, 0) > 1"
        val bandSemi = optionalRows("left_semi", bands)
        val bandAnti = optionalRows("left_anti", bands)
        val grouped = dim.groupBy("day").max("ref").toDF("day", "ref")
        val bandInner = optionalRows("inner", bands, grouped)
        val allSemi = optionalRows("left_semi", "true")
        val allAnti = optionalRows("left_anti", "true")
        val allInner = optionalRows("inner", "true", grouped)
        assert(allInner.count(_ == Row(1, 7, 1, 7, 10)) == 2)
        assert(allInner.contains(Row(2, 8, 2, 8, 3)))
        assert(bandInner.contains(Row(1, 7, 1, 7, 10)))
        assert(bandInner.count(_ == Row(2, 7, null, 7, 10)) == 2)
        assert(bandSemi.count(_ == Row(1, 7, 1)) == 1)
        assert(bandSemi.contains(Row(2, 8, 2)))
        assert(defaultSemi == optionalSemi && defaultAnti == optionalAnti)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val left = probe.queryExecution.analyzed
        val right = build.queryExecution.analyzed
        val dates = dim.queryExecution.analyzed
        val Seq(id, item, date) = left.output
        val Seq(key, other, value) = right.output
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
        // The small composite build lets simplifyUnmatchedRows replace the
        // outer join and null test with a second membership test during planning.
        def checkUnmatchedJoin(result: DataFrame, keyCount: Int = 2): Unit = {
          val plan = result.queryExecution.executedPlan
          assert(collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftAnti &&
                j.leftKeys.size == keyCount => j
          }.nonEmpty, plan)
        }
        checkUnmatchedJoin(df)
        val withNulls = withPayload
        assertResult(expectedPayload)(withNulls.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(withNulls)
        val mirrored = build.join(probe, build("k") === probe("id") &&
          build("j") === probe("i"), "right_outer").where("j IS NULL")
          .selectExpr("id", "v", "coalesce(v, d) AS result")
        assertResult(expectedPayload)(mirrored.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(mirrored)
        val multi = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j"), "left_outer")
          .where("v IS NULL AND k IS NULL AND j IS NULL")
          .selectExpr("id", "v", "coalesce(v, d) AS result")
        assertResult(expectedPayload)(multi.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(multi)
        val alternatives = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j"), "left_outer")
          .where("k IS NULL OR (v IS NULL AND j IS NULL)")
          .selectExpr("id", "v", "coalesce(v, d) AS result")
        assertResult(expectedPayload)(alternatives.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(alternatives)
        val coalesced = probe.join(build, probe("id") === build("k") &&
          probe("i") === build("j"), "left_outer")
          .where("coalesce(v, k, j) IS NULL")
          .selectExpr("id", "v", "coalesce(v, d) AS result")
        assertResult(expectedPayload)(coalesced.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(coalesced)
        val byPayload = byValue
        assertResult(expectedByValue)(byPayload.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(byPayload)
        val mixedResult = mixedKeys
        assertResult(expectedMixed)(mixedResult.collect().toList.sortBy(_.toString))
        // Spark expands null-safe equality into a value and a null indicator.
        checkUnmatchedJoin(mixedResult, keyCount = 3)
        val defaultedResult = defaultedKeys
        assertResult(expectedDefaulted)(defaultedResult.collect().toList.sortBy(_.toString))
        checkUnmatchedJoin(defaultedResult)
        bucketTests.zip(expectedBuckets).foreach { case (test, expected) =>
          val result = bucketedKeys(test)
          assertResult(expected)(result.collect().toList.sortBy(_.toString))
          checkUnmatchedJoin(result)
        }
        val nullSafeResult = nullSafeKeys
        assertResult(expectedNullSafe)(nullSafeResult.collect().toList)
        checkUnmatchedJoin(nullSafeResult, keyCount = 4)
        val anti = semi.copy(joinType = LeftAnti)
        val pushed = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(anti)
        assert(pushed == project.copy(child = Filter(IsNull(key),
          outer.copy(left = anti.copy(left = left)))))
        assert(pushed.output == anti.output)
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(pushed) == pushed)
        val filtered = org.apache.spark.sql.classic.Dataset.ofRows(session, pushed)
        assert(filtered.collect().toList.sortBy(_.toString) == excluded)
        checkUnmatchedJoin(filtered)

        val keys = And(EqualTo(date, dates.output.head), EqualTo(dates.output.last, id))
        Seq(semi -> pairs, anti -> others).foreach { case (join, rows) =>
          val composite = join.copy(condition = Some(keys))
          val early = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(composite)
          assert(early == project.copy(child = Filter(IsNull(key),
            outer.copy(left = composite.copy(left = left)))))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(early) == early)
          val result = org.apache.spark.sql.classic.Dataset.ofRows(session, early)
          assert(result.collect().toList.sortBy(_.toString) == rows)
          val plan = result.queryExecution.executedPlan
          assert(collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == join.joinType &&
                j.leftKeys.size == 2 => j
          }.size == (if (join.joinType == LeftAnti) 2 else 1), plan)
        }
        val range = GreaterThan(dates.output.last, id)
        Seq(semi -> inRange, anti -> outOfRange).foreach { case (join, rows) =>
          val ranged = join.copy(condition = Some(And(range, keys.left)))
          val early = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(ranged)
          assert(early == project.copy(child = Filter(IsNull(key),
            outer.copy(left = ranged.copy(left = left)))))
          val result = org.apache.spark.sql.classic.Dataset.ofRows(session, early)
          assert(result.collect().toList.sortBy(_.toString) == rows)
          val plan = result.queryExecution.executedPlan
          assert(collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == join.joinType &&
                j.leftKeys.size == 1 => j
          }.nonEmpty, plan)
        }
        val alternative = Or(keys.right, GreaterThan(dates.output.last, date))
        Seq(semi -> included, anti -> rejected).foreach { case (join, rows) =>
          val lookup = join.copy(condition = Some(And(alternative, keys.left)))
          val early = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(lookup)
          assert(early == project.copy(child = Filter(IsNull(key),
            outer.copy(left = lookup.copy(left = left)))))
          val result = org.apache.spark.sql.classic.Dataset.ofRows(session, early)
          assert(result.collect().toList.sortBy(_.toString) == rows)
          val plan = result.queryExecution.executedPlan
          assert(collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == join.joinType &&
                j.leftKeys.size == 1 => j
          }.nonEmpty, plan)
        }
        Seq(range, alternative, And(range, alternative), And(keys.left, GreaterThan(date, id)),
          And(keys.left, Or(range, EqualTo(date, id)))).foreach { condition =>
          val keep = semi.copy(condition = Some(condition))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(keep) == keep)
        }
        val mixed = semi.copy(condition =
          Some(And(keys.left, EqualNullSafe(id, dates.output.last))))
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(mixed) == mixed)
        val nullSafe = anti.copy(condition = Some(EqualNullSafe(date, dates.output.head)))
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(nullSafe) == nullSafe)
        Seq(outer.copy(condition = Some(EqualNullSafe(id, key))),
          outer.copy(condition = Some(EqualTo(item, other)))).foreach { unsafe =>
          val keep = semi.copy(left = project.copy(child = Filter(IsNull(key), unsafe)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(keep) == keep)
        }
        val withBuild = project.copy(projectList = Seq(id, date, other))
        // The lookup can depend on the probe even if the output includes a
        // nullable build column. A rejected match must not reappear as missing.
        val selected = EqualTo(other, Literal(1))
        val defaulted = Coalesce(Seq(value, Literal(0)))
        val outside = Or(And(GreaterThanOrEqual(defaulted, Literal(0)),
          GreaterThan(Literal(1), defaulted)), GreaterThan(defaulted, Literal(1)))
        Seq(
          (semi, outside, bandSemi),
          (anti, outside, bandAnti),
          (semi, Or(IsNull(key), selected), optionalSemi),
          (anti, Or(selected, IsNull(key)), optionalAnti),
          (semi, LessThanOrEqual(defaulted, Literal(1)), defaultSemi),
          (anti, GreaterThanOrEqual(Literal(1), defaulted), defaultAnti)
        ).foreach { case (join, test, rows) =>
          val optional = withBuild.copy(child = Filter(test, outer))
          // A residual keeps the lookup from collapsing into a scan range.
          val lookup = join.copy(left = optional, condition = Some(And(range, keys.left)))
          val early = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(lookup)
          assert(early == optional.copy(child = Filter(test,
            outer.copy(left = lookup.copy(left = left)))))
          assert(early.output == lookup.output)
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(early) == early)
          val result = org.apache.spark.sql.classic.Dataset.ofRows(session, early)
          assert(result.collect().toList.sortBy(_.toString) == rows)
          assert(collect(result.queryExecution.executedPlan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == join.joinType => j
          }.nonEmpty, result.queryExecution.executedPlan)
          val onBuild = lookup.copy(condition = Some(EqualTo(other, dates.output.head)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(onBuild) == onBuild)
        }
        val unique = grouped.queryExecution.optimizedPlan
        val inner = Join(withBuild.copy(child = Filter(outside, outer)), unique, Inner,
          Some(And(EqualTo(unique.output.head, date), GreaterThan(unique.output.last, id))),
          JoinHint.NONE)
        val earlyInner = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(inner)
        assert(earlyInner.output == inner.output)
        assert(earlyInner.collect { case j: Join => j.joinType } == Seq(LeftOuter, Inner))
        val joined = org.apache.spark.sql.classic.Dataset.ofRows(session, earlyInner)
        assert(joined.collect().toList.sortBy(_.toString) == bandInner)
        assert(collect(joined.queryExecution.executedPlan) {
          case j: GpuBroadcastHashJoinExecBase if j.joinType == Inner => j
        }.nonEmpty)
        // Without a post-join filter both matches and null-extended rows survive.
        Seq(semi -> allSemi, anti -> allAnti, inner -> allInner).foreach { case (join, rows) =>
          val direct = join.copy(left = withBuild.copy(child = outer),
            condition = Some(And(EqualTo(date, join.right.output.head),
              GreaterThan(join.right.output.last, id))))
          val early = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(direct)
          assert(early.output == direct.output)
          assert(early.collect { case j: Join => j.joinType } == Seq(LeftOuter, join.joinType))
          val result = org.apache.spark.sql.classic.Dataset.ofRows(session, early)
          assert(result.collect().toList.sortBy(_.toString) == rows)
          assert(collect(result.queryExecution.executedPlan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == join.joinType => j
          }.nonEmpty)
          val onBuild = direct.copy(condition = Some(EqualTo(other, join.right.output.head)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(onBuild) == onBuild)

          val renamed = Project(Seq(Alias(id, "probe")(), Alias(date, "dayKey")(),
            Alias(other, "optional")()), outer)
          val Seq(probeId, dayKey, optional) = renamed.output
          def lookupOn(bound: Attribute): Join = direct.copy(left = renamed,
            condition = Some(And(EqualTo(dayKey, join.right.output.head),
              GreaterThan(join.right.output.last, bound))))
          val aliased = lookupOn(probeId)
          val moved = RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(aliased)
          assert(moved.resolved && moved.output == aliased.output)
          assert(moved.collect { case j: Join => j.joinType } == Seq(LeftOuter, join.joinType))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(moved) == moved)
          val actual = org.apache.spark.sql.classic.Dataset.ofRows(session, moved)
          assert(actual.collect().toList.sortBy(_.toString) == rows)
          val unsafe = lookupOn(optional)
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(unsafe) == unsafe)
        }
        // A key inside OR cannot complete a composite uniqueness proof.
        val uniquePairs = Aggregate(dates.output, dates.output, dates)
        Seq(dates, uniquePairs).foreach { buildSide =>
          val many = inner.copy(right = buildSide, condition = Some(And(keys.left, alternative)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(many) == many)
        }
        val scalar = ScalarSubquery(Project(Seq(dates.output.last), dates))
        Seq(SparkPartitionID(), scalar).foreach { expr =>
          val unsafe = Or(IsNull(key), EqualTo(other, expr))
          val keep = semi.copy(left = withBuild.copy(child = Filter(unsafe, outer)))
          assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(keep) == keep)
          val dynamic = EqualTo(Coalesce(Seq(value, expr)), Literal(1))
          Seq(dynamic, And(outside, dynamic), Or(dynamic, outside)).foreach { test =>
            val keep = semi.copy(left = withBuild.copy(child = Filter(test, outer)))
            assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(keep) == keep)
          }
        }
        val buildKey = semi.copy(left = withBuild,
          condition = Some(EqualTo(other, dates.output.head)))
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(buildKey) == buildKey)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(semi) == semi)
        assert(RapidsPipelinedExchangeUtils.filterProbeBeforeOuterJoin(anti) == anti)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Grouping key pruning verifies Parquet keys only for unused dependent expressions") {
    import com.nvidia.spark.rapids.PruneFunctionallyDependentGroupingKeysRule

    val dir = Files.createTempDirectory(tmpRoot, "dependent-keys")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("keys").toString
        spark.range(64).selectExpr("id", "id % 4 AS bucket").write.parquet(path)
        val lr = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
          case rel: LogicalRelation => rel
        }.get
        val fs = lr.relation.asInstanceOf[HadoopFsRelation]
        var listings = 0
        val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
          override def inputFiles: Array[String] = {
            listings += 1
            super.inputFiles
          }
        }
        val child = lr.copy(relation = fs.copy(location = index)(fs.sparkSession))
        val keys = child.output
        val both = Aggregate(keys, keys, child)
        listings = 0
        assert(PruneFunctionallyDependentGroupingKeysRule(both) == both)
        assert(listings == 0)

        // A unique id determines the bucket, but the bucket cannot determine the id.
        val byId = both.copy(aggregateExpressions = Seq(keys.head))
        assert(PruneFunctionallyDependentGroupingKeysRule(byId) ==
          byId.copy(groupingExpressions = Seq(keys.head)))
        assert(listings > 0)
        val byBucket = both.copy(aggregateExpressions = Seq(keys.last))
        assert(PruneFunctionallyDependentGroupingKeysRule(byBucket) == byBucket)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Parallel Parquet key verification checks both halves across file boundaries") {
    val dir = Files.createTempDirectory(tmpRoot, "unique-keys")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("keys").toString
        // Leave one row in the final key page. The two distinct strings below hash
        // to the last slot with the same tag, forcing a probe across the wraparound.
        spark.range(0, 32769, 1, 8).selectExpr(
          "format_string('%016x', id) as suffix",
          "format_string('%08x00000000', id) as prefix",
          "case id when 0 then '01095230xxx0xxxx' when 32768 then '01095232xxx4xxxx' " +
            "else format_string('%016x', id) end as collision",
          // Same wraparound with a shared first word and two different suffixes.
          "case id when 0 then '123456780006209e' when 32768 then '123456780018765e' " +
            "else format_string('12345678%08x', id) end as shared_prefix",
          // Each file has a constant prefix, but the suffix repeats across files.
          "format_string('%08x%08x', spark_partition_id(), id % 4097) as per_file",
          "format_string('%016x', id % 32768) as repeated",
          "if(id = 0, 'x', format_string('%016x', id)) as mixed",
          "if(id = 0, null, format_string('%016x', id)) as missing").write.parquet(path)
        val fs = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
          case lr: LogicalRelation => lr.relation.asInstanceOf[HadoopFsRelation]
        }.get
        assert(fs.location.inputFiles.length == 8)
        def unique(column: String): Boolean =
          ParquetFooterStatsRule.lookupVerifiedUniqueColumn(fs, column)
        assert(unique("suffix"))
        assert(unique("prefix"))
        assert(unique("collision"))
        assert(unique("shared_prefix"))
        assert(unique("per_file"))
        assert(!unique("repeated"))
        assert(!unique("mixed"))
        assert(!unique("missing"))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Parallel Parquet key verification handles plain pages and reader fallback") {
    val dir = Files.createTempDirectory(tmpRoot, "plain-keys")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val widths = Seq(7, 8, 9, 16, 17)
        val columns = widths.map(n => s"format_string('%0${n}x', id) as k$n") ++ Seq(
          // The shorter and longer values cancel out in the total payload size.
          "case id when 1 then '1234567' when 2 then '123456789' " +
            "else format_string('%08x', id) end as mixed",
          "cast(id - 2048 as int) as signed_key",
          "if(id >= 0, 4294967296L - id, null) as wide_key",
          // Preserve the exact span while duplicating a key across the page boundary.
          "if(id = 4094, 1, id) as duplicate_key",
          "if(id = 2000, null, id) as nullable_key",
          "format_string('%08x', id % 4095) as repeated")
        val keys = spark.range(0, 4096, 1, 1).selectExpr(columns: _*)
        for ((version, pageSize) <- Seq(("v1", 1048576), ("v1", 1024), ("v2", 1048576))) {
          val path = dir.resolve(s"$version-$pageSize").toString
          keys.write.option("parquet.writer.version", version)
            .option("parquet.enable.dictionary", "false")
            .option("parquet.page.size", pageSize).parquet(path)
          val fs = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
            case lr: LogicalRelation => lr.relation.asInstanceOf[HadoopFsRelation]
          }.get
          def unique(name: String): Boolean =
            ParquetFooterStatsRule.lookupVerifiedUniqueColumn(fs, name)
          widths.foreach(n => assert(unique(s"k$n") == (n <= 16)))
          assert(!unique("mixed"))
          assert(!unique("repeated"))

          def dense(name: String): Option[(Long, Long)] =
            ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, name)
          assert(dense("signed_key").contains((-2048L, 2047L)))
          assert(dense("wide_key").contains((4294963201L, 4294967296L)))
          assert(dense("duplicate_key").isEmpty)
          assert(dense("nullable_key").isEmpty)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Verified dimension lookup preserves pre-join surrogate key aggregation") {
    import com.nvidia.spark.rapids.EliminateBijectionKeyJoinSpineRule

    val dir = Files.createTempDirectory(tmpRoot, "verified-lookup")
    val conf = baseGpuConf("local[2]").set("spark.rapids.sql.enabled", "false")
      .set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("dim").toString
        spark.range(8).selectExpr("id", "format_string('%04d', id) as code",
          "if(id = 0, null, id + 1) as payload").write.parquet(path)
        val fact = dir.resolve("fact").toString
        spark.range(-1, 10).selectExpr("if(id = 9, null, id) as fk", "id + 2 as v")
          .unionAll(spark.range(2).selectExpr("id", "id + 5")).write.parquet(fact)
        def scan(p: String): LogicalRelation =
          spark.read.parquet(p).queryExecution.analyzed.collectFirst {
            case lr: LogicalRelation => lr
          }.get
        def branch(): Aggregate = {
          val dim = scan(path)
          val sales = scan(fact)
          val joined = Join(sales, dim, Inner,
            Some(EqualTo(sales.output.head, dim.output.head)), JoinHint.NONE)
          val total = Alias(Sum(sales.output.last).toAggregateExpression(), "total")()
          Aggregate(dim.output.tail, dim.output.tail :+ total, joined)
        }
        val a = branch()
        val b = branch()
        val original = Project(Seq(a.output(1), a.output.last, b.output.last),
          Join(a, b, Inner, Some(EqualTo(a.output.head, b.output.head)), JoinHint.NONE))
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def evaluate(plan: LogicalPlan): DataFrame =
          org.apache.spark.sql.classic.Dataset.ofRows(session, plan)
        val expected = evaluate(original).collect().toList.sortBy(_.toString)
        assert(expected.length == 8 && expected.contains(Row(null, 7L, 7L)))
        val rewritten = EliminateBijectionKeyJoinSpineRule(original)
        assert(rewritten.resolved && rewritten.output == original.output)
        assert(rewritten.collect { case j: Join => j.joinType } == Seq(LeftOuter, Inner))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        val df = evaluate(rewritten)
        assert(df.collect().toList.sortBy(_.toString) == expected)
        val executed = df.queryExecution.executedPlan
        assert(collect(executed) {
          case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftOuter => j
        }.nonEmpty, executed)
        assert(collect(executed) {
          case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
        }.nonEmpty, executed)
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

  private def scanWithSize(
      spark: SparkSession, path: String, bytes: Long): LogicalRelation = {
    val lr = spark.read.parquet(path).queryExecution.analyzed.collectFirst {
      case rel: LogicalRelation => rel
    }.get
    val fs = lr.relation.asInstanceOf[HadoopFsRelation]
    // Exercise the planner's size thresholds without a multi-GiB test dataset.
    val index = new InMemoryFileIndex(spark, fs.location.rootPaths, fs.options, None) {
      override def sizeInBytes: Long = bytes
    }
    lr.copy(relation = fs.copy(location = index)(fs.sparkSession))
  }

  test("Late membership filters both inputs of a composite inner join") {
    import org.apache.spark.sql.catalyst.plans.LeftAnti
    import org.apache.spark.sql.internal.SQLConf

    val dir = Files.createTempDirectory(tmpRoot, "late-membership")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val a = input("a", "(1,2), (1,3), (2,1), (NULL,1), (1,NULL) AS t(i,j)", 3L << 30)
        val b = input("b", "(1,2), (1,2), (1,NULL), (2,1), (NULL,1) AS t(k,l)", 3L << 30)
        val dim = input("dim", "(1,1), (1,1), (2,0), (NULL,1) AS t(id,flag)", 1L << 20)
        val Seq(i, j) = a.output
        val Seq(k, l) = b.output
        val Seq(id, flag) = dim.output
        val keys = Project(Seq(id), Filter(EqualTo(flag, Literal(1)), dim))
        val distinct = Aggregate(Seq(id), Seq(id), keys)
        val joined = Join(a, b, Inner, Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE)
        val rows = Project(Seq(i, j, l), joined)
        def member(input: LogicalPlan, key: Attribute) =
          Join(input, distinct, LeftSemi, Some(EqualTo(key, id)), JoinHint.NONE)
        val original = member(rows, i)
        val expected = rows.copy(child = joined.copy(
          left = member(a, i).copy(right = keys), right = member(b, k).copy(right = keys)))
        Seq(false, true).foreach { late =>
          def rewrite(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneJoinInputs(p, late)
          assert(rewrite(original) == expected)
          assert(rewrite(expected) == expected)
          val reversed = original.copy(condition = Some(EqualTo(id, i)))
          assert(rewrite(reversed) == expected)
          val anti = original.copy(joinType = LeftAnti)
          assert(rewrite(anti) == anti)
          val optional = member(rows.copy(child = joined.copy(joinType = LeftOuter)), i)
          assert(rewrite(optional) == optional)
          val unrelated = member(rows.copy(child = joined.copy(
            condition = Some(EqualTo(j, l)))), i)
          assert(rewrite(unrelated) == unrelated)
          Seq("spark.sql.autoBroadcastJoinThreshold" -> "-1",
            "spark.sql.exchange.reuse" -> "false").foreach { case (name, value) =>
            val conf = new SQLConf
            conf.setConfString(name, value)
            SQLConf.withExistingConf(conf) {
              assert(rewrite(original) == original)
            }
          }
        }
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def collectRows(plan: LogicalPlan) =
          org.apache.spark.sql.classic.Dataset.ofRows(session, plan).collect().toList
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val cpu = collectRows(original)
        assert(cpu == List.fill(2)(Row(1, 2, 2)))
        spark.conf.set("spark.cudf.sql.enabled", "true")
        assert(collectRows(expected) == cpu)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Late membership reuses the keys that survive HAVING before a composite shuffle") {
    import org.apache.spark.sql.catalyst.expressions.aggregate.Max
    import org.apache.spark.sql.catalyst.plans.logical.BROADCAST
    import org.apache.spark.sql.execution.LocalTableScanExec
    import org.apache.spark.sql.execution.adaptive.LogicalQueryStage
    import org.apache.spark.sql.internal.SQLConf

    val dir = Files.createTempDirectory(tmpRoot, "grouped-membership")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val a = input("a", "(1,2), (1,3), (2,1), (NULL,1) AS t(i,j)", 3L << 30)
        val b = input("b", "(1,2), (1,2), (2,1), (NULL,1) AS t(k,l)", 3L << 30)
        // Both groups contain a 1, but only the first group has a maximum of 1.
        val dim = input("dim", "(1,1), (1,1), (2,1), (2,2), (NULL,1) AS t(id,flag)", 1L << 20)
        val Seq(i, j) = a.output
        val Seq(k, l) = b.output
        val Seq(id, flag) = dim.output
        val peak = Alias(Max(flag).toAggregateExpression(), "peak")()
        val flags = Aggregate(Seq(id), Seq(id, peak), dim)
        val keys = Project(Seq(id), Filter(EqualTo(peak.toAttribute, Literal(1)), flags))
        val broadcast = JoinHint(None, Some(HintInfo(strategy = Some(BROADCAST))))
        def facts(build: LogicalPlan, hint: JoinHint) = {
          val probe = Join(a, build, Inner, Some(EqualTo(id, i)), hint)
          Join(Project(a.output, probe), b, Inner,
            Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE)
        }
        def prune(plan: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneJoinInputs(plan)
        val original = facts(keys, JoinHint.NONE)
        val semi = Join(b, keys, LeftSemi, Some(EqualTo(k, id)), JoinHint.NONE)
        val expected = original.copy(right = semi)
        assert(prune(original) == expected)
        assert(prune(expected) == expected)
        val stage = LogicalQueryStage(keys, LocalTableScanExec(keys.output, Nil, None))
        val staged = facts(stage, broadcast)
        assert(RapidsPipelinedExchangeUtils.pruneJoinInputs(staged, hintedOnly = true) ==
          staged.copy(right = semi.copy(right = stage, hint = broadcast)))
        // A lookup after the fact join can filter both inputs. Keep the
        // original join because its key may appear in the result.
        val joined = original.copy(left = a)
        val rows = Project(joined.output, joined)
        val late = Join(rows, keys, Inner, Some(EqualTo(id, i)), JoinHint.NONE)
        val reduced = rows.copy(child = joined.copy(
          left = semi.copy(left = a, condition = Some(EqualTo(i, id))), right = semi))
        val filtered = late.copy(left = reduced)
        assert(prune(late) == filtered)
        assert(prune(filtered) == filtered)
        val reversed = late.copy(condition = Some(EqualTo(k, id)))
        assert(prune(reversed) == reversed.copy(left = reduced))
        val lookupFirst = late.copy(left = keys, right = rows)
        val prunedRight = lookupFirst.copy(right = reduced)
        assert(prune(lookupFirst) == prunedRight)
        assert(prunedRight.resolved && prunedRight.output == lookupFirst.output)
        assert(prune(prunedRight) == prunedRight)
        val flipped = lookupFirst.copy(condition = reversed.condition)
        assert(prune(flipped) == flipped.copy(right = reduced))
        val buildLeft = lookupFirst.copy(hint = JoinHint(broadcast.rightHint, None))
        assert(prune(buildLeft) == buildLeft)
        val hinted = late.copy(hint = broadcast)
        assert(prune(hinted) == hinted)
        val broad = Project(Seq(id), Filter(GreaterThan(peak.toAttribute, Literal(0)), flags))
        Seq(broad, Project(Seq(id), flags)).foreach { build =>
          val plan = facts(build, JoinHint.NONE)
          assert(prune(plan) == plan)
          val member = late.copy(right = build)
          assert(prune(member) == member)
          val first = lookupFirst.copy(left = build)
          assert(prune(first) == first)
        }
        Seq("spark.sql.autoBroadcastJoinThreshold" -> "-1",
          "spark.sql.exchange.reuse" -> "false").foreach { case (name, value) =>
          val conf = new SQLConf
          conf.setConfString(name, value)
          SQLConf.withExistingConf(conf) {
            assert(prune(original) == original)
            assert(prune(late) == late)
            assert(prune(lookupFirst) == lookupFirst)
          }
        }
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def collectRows(plan: LogicalPlan) =
          org.apache.spark.sql.classic.Dataset.ofRows(session, plan).collect().toList
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val cpu = collectRows(original)
        assert(cpu == List.fill(2)(Row(1, 2, 1, 2)))
        val lateCpu = collectRows(late)
        assert(lateCpu == List.fill(2)(Row(1, 2, 1, 2, 1)))
        val firstCpu = collectRows(lookupFirst)
        assert(firstCpu == List.fill(2)(Row(1, 1, 2, 1, 2)))
        spark.conf.set("spark.cudf.sql.enabled", "true")
        assert(collectRows(expected) == cpu)
        assert(collectRows(filtered) == lateCpu)
        assert(collectRows(prunedRight) == firstCpu)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Selective composite join keys prune the opposite shuffle without multiplying rows") {
    import org.apache.spark.sql.catalyst.expressions.{Add, Expression, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max}
    import org.apache.spark.sql.catalyst.plans.{FullOuter, LeftAnti, RightOuter}
    import org.apache.spark.sql.catalyst.plans.logical.{BROADCAST, Union}
    import org.apache.spark.sql.execution.LocalTableScanExec
    import org.apache.spark.sql.execution.adaptive.LogicalQueryStage
    import org.apache.spark.sql.internal.SQLConf

    val dir = Files.createTempDirectory(tmpRoot, "composite-keys")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val a = input("a", "(1,2), (1,3), (2,1), (NULL,1), (1,NULL) AS t(i,j)", 3L << 30)
        val b = input("b", "(1,2), (1,2), (1,NULL), (2,1), (NULL,1) AS t(k,l)", 3L << 30)
        val dim = input("dim",
          "(1,1,7), (1,1,8), (2,0,9), (NULL,1,0) AS t(id,flag,v)", 1L << 20)
        val Seq(i, j) = a.output
        val Seq(k, l) = b.output
        val Seq(id, flag, v) = dim.output
        val keys = Project(Seq(id), Filter(EqualTo(flag, Literal(1)), dim))
        val probe = Join(keys, a, Inner, Some(EqualTo(id, i)), JoinHint.NONE)
        val facts = Join(Project(a.output, probe), b, Inner,
          Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE)
        val semi = Join(b, keys, LeftSemi, Some(EqualTo(k, id)), JoinHint.NONE)
        def prune(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneJoinInputs(p)
        val result = prune(facts)
        assert(result == facts.copy(right = semi))
        assert(prune(result) == result)
        // A late broadcast hint can supply the same key set to both fact inputs.
        // Keep the original lookup for duplicate matches, even above the size limit.
        def late(p: LogicalPlan) =
          RapidsPipelinedExchangeUtils.pruneJoinInputs(p, hintedOnly = true)
        val bc = Some(HintInfo(strategy = Some(BROADCAST)))
        val buildLeft = JoinHint(bc, None)
        val buildRight = JoinHint(None, bc)
        def hinted(j: Join) = facts.copy(left = Project(a.output, j))
        val selected = hinted(probe.copy(hint = buildLeft))
        val mirrored = hinted(probe.copy(left = a, right = keys, hint = buildRight))
        val hintedSemi = semi.copy(hint = buildRight)
        val noAuto = new SQLConf
        noAuto.setConfString("spark.sql.autoBroadcastJoinThreshold", "-1")
        SQLConf.withExistingConf(noAuto) {
          assert(late(selected) == selected.copy(right = hintedSemi))
          assert(late(mirrored) == mirrored.copy(right = hintedSemi))
          assert(late(late(selected)) == late(selected))
        }
        val stage = LogicalQueryStage(keys, LocalTableScanExec(keys.output, Nil, None))
        val replanned = hinted(probe.copy(left = stage, hint = buildLeft))
        assert(late(replanned) == replanned.copy(right = hintedSemi.copy(right = stage)))
        // Deduplicating the lookup must not deduplicate either fact input.
        val distinct = Aggregate(Seq(id), Seq(id), keys)
        val distinctProbe = probe.copy(left = distinct, hint = buildLeft)
        val distinctFacts = hinted(distinctProbe)
        val staged = LogicalQueryStage(distinct, LocalTableScanExec(distinct.output, Nil, None))
        Seq(distinct, staged).foreach { build =>
          val plan = hinted(distinctProbe.copy(left = build))
          assert(late(plan) == plan.copy(right = hintedSemi.copy(right = build)))
          assert(late(late(plan)) == late(plan))
        }
        val maximumId = Alias(Max(id).toAggregateExpression(), "maximum")()
        val global = Aggregate(Nil, Seq(maximumId), keys)
        val byMaximum = hinted(distinctProbe.copy(left = global,
          condition = Some(EqualTo(maximumId.toAttribute, i))))
        assert(late(byMaximum) == byMaximum)
        val unhintedDistinct = hinted(probe.copy(left = distinct))
        assert(late(unhintedDistinct) == unhintedDistinct)
        val autoDistinct = unhintedDistinct.copy(right = semi.copy(right = distinct))
        assert(prune(unhintedDistinct) == autoDistinct)
        assert(prune(autoDistinct) == autoDistinct)
        val groupSize = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "n")()
        val sizes = Aggregate(Seq(id), Seq(id, groupSize), keys)
        def bySize(n: Long) = Project(Seq(id),
          Filter(EqualTo(groupSize.toAttribute, Literal(n)), sizes))
        val keptKeys = bySize(2L)
        val repeatedFacts = hinted(probe.copy(left = keptKeys))
        val uniqueFacts = hinted(probe.copy(left = bySize(1L)))
        assert(prune(repeatedFacts) == repeatedFacts.copy(right = semi.copy(right = keptKeys)))
        val lateRepeated = hinted(probe.copy(left = keptKeys, hint = buildLeft))
        assert(late(lateRepeated) == lateRepeated.copy(right = hintedSemi.copy(right = keptKeys)))
        val autoMaximum = hinted(probe.copy(left = global,
          condition = Some(EqualTo(maximumId.toAttribute, i))))
        assert(prune(autoMaximum) == autoMaximum)
        val noReuse = new SQLConf
        noReuse.setConfString("spark.sql.exchange.reuse", "false")
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(unhintedDistinct) == unhintedDistinct)
            assert(prune(repeatedFacts) == repeatedFacts)
          }
        }
        assert(late(facts) == facts)
        assert(late(hinted(probe.copy(hint = buildRight))) ==
          hinted(probe.copy(hint = buildRight)))
        // Preserve the lookup payload for the original join. The semi join must
        // compare the actual key even when the first column is another integer.
        val payload = Project(Seq(v, id), keys.child)
        val wider = facts.copy(left = Project(a.output :+ v,
          probe.copy(left = payload, hint = buildLeft)))
        assert(late(wider) == wider.copy(right = hintedSemi.copy(right = payload)))
        assert(late(late(wider)) == late(wider))
        // The second fact can join on the dimension key itself. The broadcast
        // still hashes on id, even if the projection puts v before it.
        val direct = wider.copy(left = Project(Seq(j, v, id),
          probe.copy(left = payload, hint = buildLeft)),
          condition = Some(And(EqualTo(j, l), EqualTo(id, k))))
        val directRight = direct.copy(left = Project(Seq(j, v, id),
          Join(a, payload, Inner, Some(EqualTo(i, id)), buildRight)))
        Seq(direct, directRight).foreach { plan =>
          assert(late(plan) == plan.copy(right = hintedSemi.copy(right = payload)))
          assert(late(late(plan)) == late(plan))
          val nonKey = plan.copy(condition = Some(And(EqualTo(j, l), EqualTo(v, k))))
          assert(late(nonKey) == nonKey)
        }
        // Without hints, the second join can still use the dimension key
        // from either side of an inner join. Keep all duplicate build rows.
        val fromBuild = facts.copy(left = Project(Seq(id, j), probe),
          condition = Some(And(EqualTo(j, l), EqualTo(k, id))))
        val fromRight = fromBuild.copy(left = Project(Seq(id, j),
          Join(a, keys, Inner, Some(EqualTo(i, id)), JoinHint.NONE)))
        Seq(fromBuild, fromRight).foreach { plan =>
          assert(prune(plan) == plan.copy(right = semi))
          assert(prune(prune(plan)) == prune(plan))
          Seq(noAuto, noReuse).foreach { conf =>
            SQLConf.withExistingConf(conf) {
              assert(prune(plan) == plan)
            }
          }
        }
        val wideBuild = fromBuild.copy(left = Project(Seq(id, j), probe.copy(left = payload)))
        assert(prune(wideBuild) == wideBuild)
        val preservedLookup = fromBuild.copy(left = Project(Seq(id, j),
          probe.copy(joinType = LeftOuter)))
        assert(prune(preservedLookup) == preservedLookup)
        // A second dimension lookup on another attribute can sit between the
        // selective broadcast and the fact join. Trace id through the probe only.
        val extra = dim.newInstance()
        val extraKey = extra.output.head
        val chain = Join(direct.left, extra, Inner, Some(EqualTo(j, extraKey)), buildRight)
        val chained = direct.copy(left = Project(direct.left.output, chain))
        val chainSemi = hintedSemi.copy(right = payload)
        // With one equality, rows with different or null secondary keys also match.
        val oneKey = direct.copy(condition = Some(EqualTo(k, id)))
        val flipped = oneKey.copy(left = b, right = direct.left)
        assert(late(oneKey) == oneKey.copy(right = chainSemi))
        assert(late(flipped) == flipped.copy(left = chainSemi))
        assert(late(late(oneKey)) == late(oneKey))
        assert(prune(oneKey) == oneKey)
        // The second branch has distinct attribute IDs and overlaps the first.
        val other = a.newInstance()
        val combined = Union(Seq(b, other))
        val unionJoin = oneKey.copy(right = combined, joinType = LeftOuter)
        assert(late(unionJoin) == unionJoin.copy(right = chainSemi.copy(left = combined)))
        assert(late(late(unionJoin)) == late(unionJoin))
        val limitedBranch = unionJoin.copy(right = Union(Seq(b, LocalLimit(Literal(1), other))))
        assert(late(limitedBranch) == limitedBranch)
        val unhintedUnion = facts.copy(right = combined)
        // One membership test above the union keeps both copies of overlapping
        // rows, even though the second branch uses different attribute IDs.
        val prunedUnion = unhintedUnion.copy(right = semi.copy(left = combined))
        assert(prune(unhintedUnion) == prunedUnion)
        assert(prune(prunedUnion) == prunedUnion)
        val limitedUnion = unhintedUnion.copy(right = limitedBranch.right)
        assert(prune(limitedUnion) == limitedUnion)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(unhintedUnion) == unhintedUnion)
          }
        }
        // On the probe side, all branches must imply membership in the same
        // broadcast column, even when both build columns have the same type.
        val Seq(otherId, otherFlag, otherValue) = extra.output
        // On the build side, use all branches together. The second branch
        // contributes both a new key and another copy of the first key.
        val moreKeys = Project(Seq(otherId), Filter(
          In(otherValue, Seq(Literal(7), Literal(9))),
          extra))
        val keyUnion = Union(Seq(keys, moreKeys))
        val unionBuild = hinted(probe.copy(left = keyUnion))
        val reducedBuild = unionBuild.copy(right = semi.copy(right = keyUnion))
        assert(prune(unionBuild) == reducedBuild)
        assert(prune(reducedBuild) == reducedBuild)
        val mixedBuild = hinted(probe.copy(left = Union(Seq(keys, Project(Seq(otherId), extra)))))
        assert(prune(mixedBuild) == mixedBuild)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(unionBuild) == unionBuild)
          }
        }

        def branch(value: Int, key: Attribute, staged: Boolean = false) = {
          val lookup = Project(Seq(otherValue, otherId),
            Filter(EqualTo(otherFlag, Literal(value)), extra))
          val build = if (staged) {
            LogicalQueryStage(lookup, LocalTableScanExec(lookup.output, Nil, None))
          } else {
            lookup
          }
          Project(Seq(other.output.last, otherValue, key),
            Join(build, other, Inner, Some(EqualTo(key, other.output.head)), buildLeft))
        }
        def unionProbe(second: LogicalPlan) =
          oneKey.copy(left = Union(Seq(direct.left, second)))
        val shared = unionProbe(branch(1, otherId))
        assert(late(shared) == shared.copy(right = chainSemi))
        assert(late(late(shared)) == late(shared))
        val stagedBranch = unionProbe(branch(1, otherId, staged = true))
        assert(late(stagedBranch) == stagedBranch.copy(right = chainSemi))
        val differentFilter = unionProbe(branch(0, otherId))
        assert(late(differentFilter) == differentFilter)
        val differentKey = unionProbe(branch(1, otherValue))
        assert(late(differentKey) == differentKey)
        // Independently resolved branches can share an automatic broadcast.
        // A different predicate or key position invalidates the implication.
        def autoUnion(value: Int, reversed: Boolean = false) = {
          val lookup = Project(Seq(otherId), Filter(EqualTo(otherFlag, Literal(value)), extra))
          val second = Project(if (reversed) other.output.reverse else other.output,
            Join(other, lookup, Inner, Some(EqualTo(other.output.head, otherId)), JoinHint.NONE))
          facts.copy(left = Union(Seq(facts.left, second)))
        }
        val branches = autoUnion(1)
        val reducedBranches = branches.copy(right = semi)
        assert(prune(branches) == reducedBranches)
        assert(prune(reducedBranches) == reducedBranches)
        Seq(autoUnion(0), autoUnion(1, reversed = true)).foreach(p => assert(prune(p) == p))
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(branches) == branches)
          }
        }
        // Reuse only the equality key. The residual must still reject equal
        // values and unknown comparisons, including for unmatched outer rows.
        val range = GreaterThan(j, l)
        val rangedKey = oneKey.copy(condition = Some(And(range, EqualTo(k, id))))
        assert(late(rangedKey) == rangedKey.copy(right = chainSemi))
        assert(late(late(rangedKey)) == late(rangedKey))
        val unhintedRange = facts.copy(condition = Some(And(EqualTo(k, i), range)))
        val raw = facts.copy(condition = Some(EqualTo(k, i)))
        // Test membership before enriching the second fact. Duplicate lookup
        // rows must still multiply the surviving rows in both join orders.
        val enrich = Join(b, extra, Inner, Some(EqualTo(k, otherId)), JoinHint.NONE)
        def enriched(join: Join) = raw.copy(right = Project(Seq(k, l, otherValue), join))
        val enrichLeft = enrich.copy(left = extra, right = b)
        val enrichedPlans = Seq(enriched(enrich), enriched(enrichLeft))
        assert(prune(enrichedPlans.head) == enriched(enrich.copy(left = semi)))
        assert(prune(enrichedPlans.last) == enriched(enrichLeft.copy(right = semi)))
        // The selective key is the second equality. Keep the first one on
        // the fact join, including when it references a dimension payload.
        val compositePlans = enrichedPlans.map(_.copy(condition = facts.condition))
        val compositeResult = enriched(enrich.copy(left = semi)).copy(condition = facts.condition)
        assert(prune(compositePlans.head) == compositeResult)
        assert(prune(compositePlans.last) ==
          enriched(enrichLeft.copy(right = semi)).copy(condition = facts.condition))
        val byPayload = Some(And(EqualTo(j, otherValue), EqualTo(k, i)))
        assert(prune(enriched(enrich).copy(condition = byPayload)) ==
          compositeResult.copy(condition = byPayload))
        // A missing dimension row must still leave the fact row with a null
        // payload. Only push through the preserved side of the lookup.
        val optional = enrich.copy(joinType = LeftOuter, condition = Some(EqualTo(l, otherId)))
        val optionalRight = optional.copy(left = extra, right = b, joinType = RightOuter)
        val optionalPlans = Seq(enriched(optional), enriched(optionalRight))
        assert(prune(optionalPlans.head) == enriched(optional.copy(left = semi)))
        assert(prune(optionalPlans.last) == enriched(optionalRight.copy(right = semi)))
        // Keep both lookups, including duplicate matches in the second one.
        // A key from the first lookup cannot be used to filter the fact scan.
        val nextDim = dim.newInstance()
        def twoLookups(first: Join, second: Join) = {
          val link = second.copy(left = enriched(first).right, right = nextDim,
            condition = Some(EqualTo(k, nextDim.output.head)))
          raw.copy(right = Project(Seq(k, l, otherValue, nextDim.output.last), link))
        }
        val lookupChains = Seq(twoLookups(optional, optional), twoLookups(optionalRight, enrich))
        assert(prune(lookupChains.head) == twoLookups(optional.copy(left = semi), optional))
        assert(prune(lookupChains.last) == twoLookups(optionalRight.copy(right = semi), enrich))
        val fromLookup = lookupChains.head.copy(condition = Some(EqualTo(otherValue, i)))
        assert(prune(fromLookup) == fromLookup)
        val unpreserved = twoLookups(optional.copy(joinType = RightOuter), optional)
        assert(prune(unpreserved) == unpreserved)
        (enrichedPlans ++ compositePlans ++ optionalPlans ++ lookupChains).foreach { plan =>
          assert(prune(prune(plan)) == prune(plan))
          Seq(noAuto, noReuse).foreach { conf =>
            SQLConf.withExistingConf(conf) {
              assert(prune(plan) == plan)
            }
          }
        }
        val lookupValue = enriched(enrich).copy(condition = Some(EqualTo(otherValue, i)))
        val hintedLookup = enriched(enrich.copy(hint = buildRight))
        Seq(lookupValue, hintedLookup, enriched(optional.copy(joinType = RightOuter)),
          enriched(optionalRight.copy(joinType = LeftOuter)),
          enriched(optional.copy(joinType = FullOuter)),
          enriched(optional).copy(condition = lookupValue.condition)).foreach { plan =>
          assert(prune(plan) == plan)
        }
        val rawPlans = Seq(raw, unhintedRange).flatMap { join =>
          Seq(Inner, LeftOuter, LeftSemi, LeftAnti).map(kind => join.copy(joinType = kind))
        }
        rawPlans.foreach { plan =>
          assert(prune(plan) == plan.copy(right = semi))
          assert(prune(prune(plan)) == prune(plan))
        }
        // Restrict the dimension by value, then reuse its IDs on the other
        // fact. The two qualifying rows share an ID but have different values.
        val values = Project(Seq(extra.output(2)), Filter(EqualTo(extraKey, Literal(1)), extra))
        val candidates = Project(Seq(id, v), Filter(IsNotNull(id), dim))
        val selectedIds = Project(Seq(id), Join(candidates, values, LeftSemi,
          Some(EqualTo(v, extra.output(2))), JoinHint.NONE))
        val snowflake = raw.copy(left = Project(a.output, probe.copy(left = selectedIds)))
        val prunedSnowflake = snowflake.copy(right = semi.copy(right = selectedIds))
        assert(prune(snowflake) == prunedSnowflake)
        assert(prune(prunedSnowflake) == prunedSnowflake)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(snowflake) == snowflake)
          }
        }
        val limitedIds = selectedIds.copy(child = LocalLimit(Literal(1), selectedIds.child))
        val limitedKeys = raw.copy(left = Project(a.output, probe.copy(left = limitedIds)))
        assert(prune(limitedKeys) == limitedKeys)
        val unsafeRawRange = raw.copy(condition =
          Some(And(EqualTo(k, i), GreaterThan(SparkPartitionID(), l))))
        assert(prune(unsafeRawRange) == unsafeRawRange)
        // The preserved side of a left outer join cannot be broadcast even
        // when a selective lookup makes it small enough for an inner join.
        val tinyProbe = a.copy(relation =
          scanWithSize(spark, dir.resolve("a").toString, 1L << 20).relation)
        val filteredProbe = Join(tinyProbe, keys, LeftSemi, Some(EqualTo(i, id)), JoinHint.NONE)
        val smallInner = raw.copy(left = filteredProbe)
        val smallOuter = smallInner.copy(joinType = LeftOuter)
        assert(prune(smallInner) == smallInner)
        assert(prune(smallOuter) == smallOuter.copy(right = semi))
        val rawRight = raw.copy(left = b, right = raw.left, joinType = RightOuter)
        assert(prune(rawRight) == rawRight.copy(left = semi))
        val rangeRight = rawRight.copy(condition = unhintedRange.condition)
        assert(prune(rangeRight) == rangeRight.copy(left = semi))
        val rawPreserved = raw.copy(joinType = RightOuter)
        assert(prune(rawPreserved) == rawPreserved)
        val rawWide = raw.copy(left = Project(a.output, probe.copy(left = payload)))
        assert(prune(rawWide) == rawWide)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(raw) == raw)
            assert(prune(unhintedRange) == unhintedRange)
          }
        }
        val inequalities = oneKey.copy(condition = Some(And(range, GreaterThan(k, id))))
        assert(late(inequalities) == inequalities)
        val unsafeKey = oneKey.copy(condition =
          Some(And(EqualTo(k, id), GreaterThan(SparkPartitionID(), l))))
        assert(late(unsafeKey) == unsafeKey)
        // Only the side supplying possible matches may be filtered.
        Seq(LeftOuter, LeftSemi, LeftAnti).foreach { kind =>
          val plan = oneKey.copy(joinType = kind)
          assert(late(plan) == plan.copy(right = chainSemi))
          assert(late(late(plan)) == late(plan))
          val preserved = flipped.copy(joinType = kind)
          assert(late(preserved) == preserved)
        }
        val rightOuter = flipped.copy(joinType = RightOuter)
        assert(late(rightOuter) == rightOuter.copy(left = chainSemi))
        Seq(RightOuter, FullOuter).foreach { kind =>
          val preserved = oneKey.copy(joinType = kind)
          assert(late(preserved) == preserved)
        }
        val small = oneKey.copy(right = scanWithSize(spark, dir.resolve("b").toString, 1L << 20))
        val tiny = small.copy(condition = Some(EqualTo(small.right.output.head, id)))
        assert(late(tiny) == tiny)
        assert(late(chained) == chained.copy(right = chainSemi))
        assert(late(late(chained)) == late(chained))
        val reversed = direct.copy(left = chain.copy(left = extra, right = direct.left,
          hint = buildLeft))
        assert(late(reversed) == reversed.copy(right = chainSemi))
        val throughSemi = direct.copy(left = chain.copy(joinType = LeftSemi))
        assert(late(throughSemi) == throughSemi.copy(right = chainSemi))
        // The optional lookup on j cannot weaken the earlier restriction on id.
        // Use one key so rows with an unmatched or null j survive the final join.
        val optionalLookups = Seq(chain.copy(joinType = LeftOuter),
          chain.copy(left = extra, right = direct.left, joinType = RightOuter, hint = buildLeft),
          chain.copy(joinType = LeftAnti)).map(join => oneKey.copy(left = join))
        optionalLookups.foreach { plan =>
          assert(late(plan) == plan.copy(right = chainSemi))
          assert(late(late(plan)) == late(plan))
        }
        // The optional build itself does not constrain the preserved key.
        Seq(LeftOuter, LeftAnti).foreach { kind =>
          val optional = oneKey.copy(left = Join(a, payload, kind, Some(EqualTo(i, id)),
            buildRight), condition = Some(EqualTo(i, k)))
          assert(late(optional) == optional)
        }
        val nullableProbe = direct.copy(left = chain.copy(joinType = RightOuter))
        assert(late(nullableProbe) == nullableProbe)
        val hidden = direct.copy(left = chain.copy(hint = buildLeft))
        assert(late(hidden) == hidden)
        // Apply membership after the existing range. A fresh broadcast is
        // unjustified when the scan may already be selective.
        val bounded = Filter(And(GreaterThan(l, Literal(1)), LessThanOrEqual(k, Literal(2))), b)
        val boundedJoin = direct.copy(right = bounded)
        val boundedSemi = hintedSemi.copy(left = bounded, right = payload)
        assert(late(boundedJoin) == boundedJoin.copy(right = boundedSemi))
        assert(late(late(boundedJoin)) == late(boundedJoin))
        val unhinted = facts.copy(right = bounded)
        val reversedLookup = unhinted.copy(left = Project(a.output,
          probe.copy(left = a, right = keys)))
        // An intervening join on j retains the supplier of the i keys. Both
        // join orders and a semi join must reuse the same key-only projection.
        val intervening = chain.copy(left = unhinted.left, hint = JoinHint.NONE)
        val nested = Seq(intervening, intervening.copy(left = extra, right = unhinted.left),
          intervening.copy(joinType = LeftSemi)).map { join =>
          unhinted.copy(left = Project(a.output, join))
        }
        val boundedFacts = Seq(unhinted, reversedLookup) ++ nested
        boundedFacts.foreach { plan =>
          val reduced = plan.copy(right = semi.copy(left = bounded))
          assert(prune(plan) == reduced)
          assert(prune(reduced) == reduced)
          Seq(noAuto, noReuse).foreach { conf =>
            SQLConf.withExistingConf(conf) {
              assert(prune(plan) == plan)
            }
          }
        }
        val wideLookup = unhinted.copy(left = Project(a.output :+ v, probe.copy(left = payload)))
        assert(prune(wideLookup) == wideLookup)
        val nestedWide = wideLookup.copy(left = intervening.copy(left = wideLookup.left))
        assert(prune(nestedWide) == nestedWide)
        Seq(EqualTo(l, Literal(2)), GreaterThan(l, k),
          LessThanOrEqual(SparkPartitionID(), Literal(3))).foreach { cond =>
          val unsupported = direct.copy(right = Filter(cond, b))
          assert(late(unsupported) == unsupported)
        }
        val wideStage = LogicalQueryStage(payload, LocalTableScanExec(payload.output, Nil, None))
        val directStage = direct.copy(left = Project(Seq(j, v, id),
          probe.copy(left = wideStage, hint = buildLeft)))
        assert(late(directStage) == directStage.copy(right = hintedSemi.copy(right = wideStage)))
        val adaptive = hinted(probe.copy(left = wideStage, hint = buildLeft))
        assert(late(adaptive) == adaptive.copy(right = hintedSemi.copy(right = wideStage)))
        val ambiguous = Project(Seq(id, id), keys.child)
        val repeated = hinted(probe.copy(left = ambiguous, hint = buildLeft))
        assert(late(repeated) == repeated)
        // Duplicate lookup rows contribute to the sum before the composite
        // join. The extra membership test must not multiply either input.
        val total = Alias(Sum(j).toAggregateExpression(), "total")()
        val groups = Aggregate(Seq(i, j), Seq(i, j, total), facts.left)
        val grouped = facts.copy(left = groups)
        assert(prune(grouped) == grouped.copy(right = semi))
        assert(prune(prune(grouped)) == prune(grouped))
        // The new key has the other column's name. Follow its expression ID
        // through both a projection and a grouped output.
        val renamed = Alias(i, j.name)()
        val renamedFacts = facts.copy(left = Project(Seq(renamed, j), probe),
          condition = Some(And(EqualTo(j, l), EqualTo(k, renamed.toAttribute))))
        val renamedGroups = renamedFacts.copy(left = groups.copy(
          aggregateExpressions = Seq(renamed, j, total)))
        Seq(renamedFacts, renamedGroups).foreach { plan =>
          val filtered = plan.copy(right = semi)
          assert(prune(plan) == filtered)
          assert(prune(filtered) == filtered)
          SQLConf.withExistingConf(noReuse) {
            assert(prune(plan) == plan)
          }
        }
        val shiftedKey = Alias(Add(i, Literal(1)), j.name)()
        val computedFacts = renamedFacts.copy(left = Project(Seq(shiftedKey, j), probe),
          condition = Some(And(EqualTo(j, l), EqualTo(k, shiftedKey.toAttribute))))
        assert(prune(computedFacts) == computedFacts)
        // HAVING removes groups but cannot introduce a new value of i. Reuse
        // the original lookup below the aggregate for the range-filtered side.
        val keptGroups = Filter(GreaterThan(total.toAttribute, Literal(3L)), groups)
        val boundedGroups = grouped.copy(left = keptGroups, right = bounded)
        val reducedGroups = boundedGroups.copy(right = semi.copy(left = bounded))
        assert(prune(boundedGroups) == reducedGroups)
        assert(prune(reducedGroups) == reducedGroups)
        SQLConf.withExistingConf(noReuse) {
          assert(prune(boundedGroups) == boundedGroups)
        }
        val wideGroups = boundedGroups.copy(left = groups.copy(child = wideLookup.left))
        assert(prune(wideGroups) == wideGroups)
        val derived = Alias(Max(i).toAggregateExpression(), "id")()
        val byValue = facts.copy(left = Aggregate(Seq(j), Seq(derived, j), facts.left),
          condition = Some(And(EqualTo(j, l), EqualTo(k, derived.toAttribute))))
        assert(prune(byValue) == byValue)
        val boundedValue = byValue.copy(right = bounded)
        assert(prune(boundedValue) == boundedValue)
        // Prune the input to the opposite aggregate only on a grouping key.
        // Both duplicate rows must reach the count, even with duplicate lookup keys.
        val n = Alias(Count(Seq(l)).toAggregateExpression(), "n")()
        val summary = Aggregate(Seq(k, l), Seq(k, l, n), b)
        val paired = grouped.copy(right = summary)
        assert(prune(paired) == paired.copy(right = summary.copy(child = semi)))
        assert(prune(prune(paired)) == prune(paired))
        // Joining on just the summary key must keep every finer group,
        // including the null detail key and duplicates in the lookup.
        val rollup = Aggregate(Seq(i), Seq(i, total), facts.left)
        val single = facts.copy(left = rollup, right = summary, condition = Some(EqualTo(i, k)))
        val reduced = summary.copy(child = semi)
        val broadcast = new SQLConf
        broadcast.setConfString("spark.sql.autoBroadcastJoinThreshold",
          rollup.stats.sizeInBytes.toString)
        SQLConf.withExistingConf(broadcast) {
          assert(prune(single) == single.copy(right = reduced))
        }
        assert(prune(prune(single)) == prune(single))
        val reverse = single.copy(left = summary, right = rollup)
        assert(prune(reverse) == reverse.copy(left = reduced))
        val leftSummary = single.copy(joinType = LeftOuter)
        val rightSummary = reverse.copy(joinType = RightOuter)
        assert(prune(leftSummary) == leftSummary.copy(right = reduced))
        assert(prune(rightSummary) == rightSummary.copy(left = reduced))
        assert(prune(prune(leftSummary)) == prune(leftSummary))
        Seq(single.copy(joinType = RightOuter), reverse.copy(joinType = LeftOuter),
          single.copy(joinType = FullOuter)).foreach(p => assert(prune(p) == p))
        // No detail group matches the selected summary. Its row must survive.
        val sparse = input("sparse", "(2,1), (NULL,2) AS t(x,y)", 3L << 30)
        val Seq(sx, sy) = sparse.output
        val detail = Aggregate(Seq(sx, sy), Seq(sx, sy), sparse)
        val unmatched = leftSummary.copy(right = detail, condition = Some(EqualTo(i, sx)))
        assert(prune(unmatched) != unmatched)
        // HAVING must still see every member of each matching group. Dropping
        // the last group must produce a null-extended row in an outer join.
        val having = Filter(GreaterThan(n.toAttribute, Literal(1L)), summary)
        // The ungrouped probe retains both copies of every matching row.
        val lookupGroups = single.copy(left = facts.left, right = having)
        val restricted = having.copy(child = reduced)
        val groupedLookups = Seq(Inner, LeftOuter, LeftSemi, LeftAnti).map { kind =>
          val plan = lookupGroups.copy(joinType = kind)
          assert(prune(plan) == plan.copy(right = restricted))
          assert(prune(prune(plan)) == prune(plan))
          plan
        }
        val swappedLookup = lookupGroups.copy(left = having, right = facts.left,
          joinType = RightOuter)
        assert(prune(swappedLookup) == swappedLookup.copy(left = restricted))
        val preserved = lookupGroups.copy(joinType = RightOuter)
        assert(prune(preserved) == preserved)
        SQLConf.withExistingConf(noReuse) {
          assert(prune(lookupGroups) == lookupGroups)
        }
        val withHaving = leftSummary.copy(right = having)
        assert(prune(withHaving) == withHaving.copy(right = having.copy(child = reduced)))
        assert(prune(prune(withHaving)) == prune(withHaving))
        val empty = leftSummary.copy(right = Filter(GreaterThan(n.toAttribute, Literal(2L)),
          summary))
        assert(prune(empty) != empty)
        val both = paired.copy(left = Filter(GreaterThan(total.toAttribute, Literal(0L)), groups),
          right = having)
        assert(prune(both) == both.copy(right = having.copy(child = reduced)))
        val unsafeHaving = single.copy(
          right = Filter(EqualTo(SparkPartitionID(), Literal(0)), summary))
        assert(prune(unsafeHaving) == unsafeHaving)
        val peer = Aggregate(Seq(k), Seq(k, n), b)
        val sameLevel = single.copy(right = peer)
        val filteredPeer = peer.copy(child = semi)
        val reversedPeer = sameLevel.copy(left = peer, right = rollup)
        val peers = Seq(sameLevel, sameLevel.copy(joinType = LeftOuter),
          reversedPeer, reversedPeer.copy(joinType = RightOuter))
        peers.foreach { plan =>
          val expected = if (plan.left == peer) plan.copy(left = filteredPeer)
            else plan.copy(right = filteredPeer)
          assert(prune(plan) == expected)
          assert(prune(expected) == expected)
        }
        // Two independent detail dimensions share only the lookup key.
        // Retain the full product of matching groups, including null details.
        val details = paired.copy(condition = Some(EqualTo(i, k)))
        val mirroredDetails = details.copy(left = summary, right = groups, joinType = RightOuter)
        assert(prune(details) == details.copy(right = reduced))
        assert(prune(prune(details)) == prune(details))
        assert(prune(mirroredDetails) == mirroredDetails.copy(left = reduced))
        val preservedDetails = details.copy(joinType = RightOuter)
        assert(prune(preservedDetails) == preservedDetails)
        SQLConf.withExistingConf(noReuse) {
          assert(prune(details) == details)
        }
        // Only one of the six pairs passes the residual. The other two
        // left groups must still produce null-extended rows.
        val compared = details.copy(joinType = LeftOuter,
          condition = Some(And(GreaterThan(j, l), EqualTo(i, k))))
        val filteredPairs = compared.copy(right = reduced)
        assert(prune(compared) == filteredPairs)
        assert(prune(filteredPairs) == filteredPairs)
        val mirroredPairs = compared.copy(left = summary, right = groups, joinType = RightOuter)
        assert(prune(mirroredPairs) == mirroredPairs.copy(left = reduced))
        val volatile = compared.copy(condition =
          Some(And(EqualTo(i, k), GreaterThan(SparkPartitionID(), l))))
        assert(prune(volatile) == volatile)
        SQLConf.withExistingConf(noReuse) {
          assert(prune(compared) == compared)
        }
        val widePeer = sameLevel.copy(left = rollup.copy(child = wideLookup.left))
        Seq(widePeer, sameLevel.copy(joinType = RightOuter),
          reversedPeer.copy(joinType = LeftOuter)).foreach(p => assert(prune(p) == p))
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(sameLevel) == sameLevel)
          }
        }
        // Only the key k survives both grouping levels. The inner HAVING
        // tests duplicate rows and the outer one tests the remaining groups.
        val peak = Alias(Max(n.toAttribute).toAggregateExpression(), "peak")()
        val secondLevel = Aggregate(Seq(k), Seq(k, peak), having)
        val kept = Filter(GreaterThan(peak.toAttribute, Literal(1L)), secondLevel)
        val layered = leftSummary.copy(right = kept)
        val reducedLevel = secondLevel.copy(child = having.copy(child = reduced))
        val prunedLayers = layered.copy(right = kept.copy(child = reducedLevel))
        assert(prune(layered) == prunedLayers)
        assert(prune(prunedLayers) == prunedLayers)
        SQLConf.withExistingConf(noReuse) {
          assert(prune(layered) == layered)
        }
        // Keep groups with no contributing rows. A WHERE on l instead of
        // the measure's FILTER would remove the group with a null detail.
        def filteredDetail(predicate: Expression) = {
          val hits = Alias(Count(Seq(Literal(1))).toAggregateExpression()
            .copy(filter = Some(predicate)), "hits")()
          summary.copy(aggregateExpressions = Seq(k, l, hits))
        }
        val detailCounts = filteredDetail(GreaterThan(l, Literal(1)))
        val measured = leftSummary.copy(right = detailCounts)
        val prunedCounts = measured.copy(right = detailCounts.copy(child = semi))
        assert(prune(measured) == prunedCounts)
        assert(prune(prunedCounts) == prunedCounts)
        val unstable = leftSummary.copy(right = filteredDetail(
          EqualTo(SparkPartitionID(), Literal(0))))
        assert(prune(unstable) == unstable)
        // Keep both copies for the ordinary count, but count the non-null
        // detail only once in the distinct count.
        def uniqueDetails(value: Expression) = {
          val unique = Alias(Count(Seq(value)).toAggregateExpression()
            .copy(isDistinct = true), "unique")()
          peer.copy(aggregateExpressions = Seq(k, n, unique))
        }
        val mixed = uniqueDetails(l)
        val mixedCounts = leftSummary.copy(right = mixed)
        val prunedMixed = mixedCounts.copy(right = mixed.copy(child = semi))
        assert(prune(mixedCounts) == prunedMixed)
        assert(prune(prunedMixed) == prunedMixed)
        val unstableDistinct = leftSummary.copy(right = uniqueDetails(SparkPartitionID()))
        assert(prune(unstableDistinct) == unstableDistinct)
        val maximum = Alias(Max(k).toAggregateExpression(), "k")()
        val byMax = grouped.copy(right = Aggregate(Seq(l), Seq(maximum, l), b),
          condition = Some(And(EqualTo(j, l), EqualTo(maximum.toAttribute, i))))
        assert(prune(byMax) == byMax)
        val sum = Alias(Sum(l).toAggregateExpression(), "s")()
        val unsafeSum = paired.copy(right = summary.copy(aggregateExpressions = Seq(k, l, sum)))
        assert(prune(unsafeSum) == unsafeSum)
        val unsafeNested = leftSummary.copy(right = secondLevel.copy(
          child = summary.copy(aggregateExpressions = Seq(k, l, sum)),
          aggregateExpressions = Seq(k)))
        assert(prune(unsafeNested) == unsafeNested)
        // Preserve the value bounds as well as the list. The bounds exclude
        // one of the two rows with the same lookup key.
        val bounds = And(GreaterThanOrEqual(v, Literal(8)), LessThanOrEqual(v, Literal(9)))
        def withLookup(lookup: Project) =
          facts.copy(left = Project(a.output, probe.copy(left = lookup)))
        // The alternatives overlap at v = 8. Only the last admits id = 2.
        val firstChoice = EqualTo(flag, Literal(1))
        val alternatives = Or(firstChoice, And(EqualTo(v, Literal(8)), IsNotNull(id)))
        val either = Or(alternatives, EqualTo(v, Literal(9)))
        val alternativeKeys = keys.copy(child = Filter(And(IsNotNull(id), either), dim))
        val alternativeJoin = withLookup(alternativeKeys)
        val reducedJoin = alternativeJoin.copy(right = semi.copy(right = alternativeKeys))
        assert(prune(alternativeJoin) == reducedJoin)
        assert(prune(reducedJoin) == reducedJoin)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(alternativeJoin) == alternativeJoin)
          }
        }
        val tooMany = (1 to 11).map(n => EqualTo(v, Literal(n)): Expression).reduce(Or(_, _))
        Seq(Or(firstChoice, bounds), tooMany).foreach { pred =>
          val unchanged = withLookup(keys.copy(child = Filter(pred, dim)))
          assert(prune(unchanged) == unchanged)
        }
        val choices = Seq(Literal(1), Literal(3), Literal.create(null, IntegerType))
        val listedKeys = keys.copy(child = Filter(And(In(flag, choices), bounds), dim))
        val listed = withLookup(listedKeys)
        val set = org.apache.spark.sql.catalyst.expressions.InSet(flag, Set[Any](1, 3, null))
        Seq(listedKeys, keys.copy(child = Filter(And(bounds, set), dim))).foreach { lookup =>
          val plan = withLookup(lookup)
          assert(prune(plan) == plan.copy(right = semi.copy(right = lookup)))
          assert(prune(prune(plan)) == prune(plan))
        }
        Seq(bounds, In(flag, Seq(v)), In(flag, (1 to 20).map(n => Literal(n)))).foreach { pred =>
          val unchanged = withLookup(keys.copy(child = Filter(pred, dim)))
          assert(prune(unchanged) == unchanged)
        }
        val swapped = facts.copy(left = b, right = facts.left)
        assert(prune(swapped) == swapped.copy(left = semi))
        val outer = facts.copy(joinType = LeftOuter)
        val right = swapped.copy(joinType = RightOuter)
        val exists = facts.copy(joinType = LeftSemi)
        val missing = facts.copy(joinType = LeftAnti)
        Seq(exists, missing).foreach { p =>
          assert(prune(p) == p.copy(right = semi))
          assert(prune(prune(p)) == prune(p))
        }
        assert(prune(outer) == outer.copy(right = semi))
        assert(prune(right) == right.copy(left = semi))
        assert(prune(prune(outer)) == prune(outer))
        // Reversing preservation would filter away unmatched fact rows.
        Seq(facts.copy(joinType = RightOuter), swapped.copy(joinType = LeftOuter),
          swapped.copy(joinType = LeftAnti), facts.copy(joinType = FullOuter))
          .foreach(p => assert(prune(p) == p))
        val nullable = facts.copy(condition = Some(And(EqualTo(j, l), EqualNullSafe(i, k))))
        assert(prune(nullable) == nullable.copy(right = semi))
        val nullSafe = raw.copy(condition = Some(EqualNullSafe(k, i)), joinType = LeftOuter)
        val nullRange = nullSafe.copy(condition = Some(And(EqualNullSafe(i, k), range)))
        Seq(nullSafe, nullRange).foreach { plan =>
          assert(prune(plan) == plan.copy(right = semi))
          assert(prune(prune(plan)) == prune(plan))
        }
        // A null-safe lookup can itself retain null keys. An ordinary semi
        // join would then remove a valid null/null match from the second fact.
        val nullLookup = nullSafe.copy(left = Project(a.output,
          probe.copy(condition = Some(EqualNullSafe(id, i)))))
        assert(prune(nullLookup) == nullLookup)
        val limited = facts.copy(left = probe.copy(left = LocalLimit(Literal(1), keys)))
        assert(prune(limited) == limited)
        val wide = facts.copy(left = Project(a.output :+ v, probe.copy(left = payload)))
        val pruned = prune(wide)
        assert(pruned == wide.copy(right = semi))
        assert(prune(pruned) == pruned)
        // Matching both keys is necessary but insufficient. Only one lookup
        // row passes the comparison, and a null limit never qualifies.
        val ranges = input("ranges",
          "(1,2,7), (1,2,NULL), (2,1,0) AS t(x,y,lim)", 3L << 30)
        val Seq(x, y, lim) = ranges.output
        val pair = And(EqualTo(j, y), EqualTo(x, i))
        val ranged = wide.copy(right = ranges, condition = Some(And(GreaterThan(v, lim), pair)))
        val narrowed = semi.copy(left = ranges, condition = Some(EqualTo(x, id)))
        assert(prune(ranged) == ranged.copy(right = narrowed))
        assert(prune(prune(ranged)) == prune(ranged))
        val triple = ranged.copy(condition = Some(And(pair, EqualTo(v, lim))))
        assert(prune(triple) == triple.copy(right = narrowed))
        val unsafeRange = ranged.copy(condition = Some(And(pair, GreaterThan(SparkPartitionID(),
          lim))))
        assert(prune(unsafeRange) == unsafeRange)
        val computed = Project(Seq(Alias(SparkPartitionID(), "pid")(), id), keys.child)
        val unsafe = facts.copy(left = probe.copy(left = computed))
        assert(prune(unsafe) == unsafe)
        // A membership test filters both facts but never multiplies a matching row.
        val membership = Join(a, keys, LeftSemi, Some(EqualTo(i, id)), JoinHint.NONE)
        val memberFacts = facts.copy(left = membership)
        // The range alone need not eliminate most rows. Reuse the same key-only
        // broadcast on both facts and retain the range below the new semi join.
        val boundedMember = memberFacts.copy(right = bounded)
        val reducedMember = boundedMember.copy(right = semi.copy(left = bounded))
        assert(prune(boundedMember) == reducedMember)
        assert(prune(reducedMember) == reducedMember)
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(boundedMember) == boundedMember)
          }
        }
        val wideMember = boundedMember.copy(left = membership.copy(right = payload))
        assert(prune(wideMember) == wideMember)
        // A non-unique lookup after a left outer join can filter both shuffles.
        // Only the original inner lookup should multiply the unmatched rows.
        val projected = Project(Seq(i, j, k, l), outer.copy(left = a))
        val postLookup = Join(projected, keys, Inner, Some(EqualTo(i, id)), JoinHint.NONE)
        val earlyLookup = postLookup.copy(left = projected.copy(
          child = outer.copy(left = membership, right = semi)))
        assert(prune(postLookup) == earlyLookup)
        assert(prune(earlyLookup) == earlyLookup)
        assert(earlyLookup.resolved && earlyLookup.output == postLookup.output)
        // The same lookup can follow an existence test. Prune both inputs,
        // keeping null probes on the anti side and duplicate lookup matches.
        val existenceLookups = Seq(LeftSemi, LeftAnti).map { kind =>
          val test = outer.copy(left = a, joinType = kind)
          val plan = postLookup.copy(left = test)
          val reduced = plan.copy(left = test.copy(left = membership, right = semi))
          assert(prune(plan) == reduced)
          assert(prune(reduced) == reduced)
          assert(reduced.resolved && reduced.output == plan.output)
          val unrelated = plan.copy(left = test.copy(condition = Some(EqualTo(j, l))))
          assert(prune(unrelated) == unrelated)
          val hintedTest = plan.copy(left = test.copy(hint = buildRight))
          assert(prune(hintedTest) == hintedTest)
          SQLConf.withExistingConf(noReuse) {
            assert(prune(plan) == plan)
          }
          plan
        }
        def afterFilter(test: Expression, input: LogicalPlan) =
          postLookup.copy(left = projected.copy(child = Filter(test, input)))
        // Reject every actual match for key 1. Pushing this predicate into
        // the optional input would incorrectly retain the (1, 2) probe.
        val keepMissing = Or(IsNull(k), GreaterThan(l, Literal(2)))
        val filteredLookup = afterFilter(keepMissing, projected.child)
        val earlyFiltered = afterFilter(keepMissing, outer.copy(left = membership, right = semi))
        assert(prune(filteredLookup) == earlyFiltered)
        assert(prune(earlyFiltered) == earlyFiltered)
        assert(earlyFiltered.resolved && earlyFiltered.output == filteredLookup.output)
        val unstableFilter =
          afterFilter(Or(IsNull(k), EqualTo(SparkPartitionID(), l)), projected.child)
        assert(prune(unstableFilter) == unstableFilter)
        Seq(EqualTo(k, id), EqualNullSafe(i, id)).foreach { cond =>
          val keep = postLookup.copy(condition = Some(cond))
          assert(prune(keep) == keep)
        }
        Seq(noAuto, noReuse).foreach { conf =>
          SQLConf.withExistingConf(conf) {
            assert(prune(postLookup) == postLookup)
          }
        }
        val filtered = prune(memberFacts)
        assert(filtered == memberFacts.copy(right = semi))
        assert(prune(filtered) == filtered)
        val excluded = memberFacts.copy(left = membership.copy(
          joinType = org.apache.spark.sql.catalyst.plans.LeftAnti))
        assert(prune(excluded) == excluded)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val expected = frame(facts).collect().toList
        assert(expected == List.fill(4)(Row(1, 2, 1, 2)))
        def counts(p: LogicalPlan) = frame(p).collect().toList.groupBy(identity).map {
          case (row, matches) => row -> matches.size
        }
        val excludedByRange = direct.copy(right = Filter(GreaterThan(l, Literal(2)), b))
        assert(late(excludedByRange) != excludedByRange)
        assert(counts(excludedByRange).isEmpty)
        val expectedDistinct = counts(distinctFacts)
        assert(counts(repeatedFacts) == expectedDistinct)
        assert(counts(uniqueFacts).isEmpty)
        assert(expectedDistinct == Map(Row(1, 2, 1, 2) -> 2))
        val expectedMember = counts(boundedMember)
        assert(expectedMember == expectedDistinct)
        val expectedInner = counts(unhinted)
        assert(expectedInner == Map(Row(1, 2, 1, 2) -> 4))
        nested.foreach(plan => assert(counts(plan) == expectedInner))
        val expectedBounded = counts(boundedJoin)
        val expectedOneKey = counts(oneKey)
        val expectedOptional = optionalLookups.map(plan => plan -> counts(plan))
        assert(expectedOptional.map(_._2.values.sum) == Seq(18, 18, 12))
        val expectedBranches = counts(branches)
        val expectedBuild = counts(unionBuild)
        val expectedAlternatives = counts(alternativeJoin)
        assert(expectedAlternatives == Map(Row(1, 2, 1, 2) -> 4, Row(2, 1, 2, 1) -> 1))
        assert(expectedBuild == Map(Row(1, 2, 1, 2) -> 6, Row(2, 1, 2, 1) -> 1))
        assert(expectedBranches == Map(Row(1, 2, 1, 2) -> 8))
        val expectedShared = counts(shared)
        assert(expectedShared == expectedOneKey.map { case (row, n) => row -> (2 * n) })
        val expectedCombined = counts(unhintedUnion)
        assert(expectedCombined == Map(Row(1, 2, 1, 2) -> 6, Row(1, 3, 1, 3) -> 2))
        val expectedUnion = counts(unionJoin)
        assert(expectedUnion.values.sum == 36)
        assert(expectedUnion(Row(null, 7, 1, 1, 2)) == 3)
        assert(expectedOneKey.values.sum == 18)
        assert(expectedOneKey(Row(null, 7, 1, 1, null)) == 1)
        // A range excluding all matches must leave every probe row in the
        // outer and anti results, including duplicate and null payloads.
        val noMatch = oneKey.copy(right = excludedByRange.right)
        val membershipPlans = Seq(oneKey, noMatch, rangedKey).flatMap { plan =>
          Seq(LeftOuter, LeftSemi, LeftAnti).map(kind => plan.copy(joinType = kind))
        } :+ rightOuter
        val expectedNullable = Seq(nullable, nullSafe, nullRange, nullLookup).map { plan =>
          plan -> counts(plan)
        }
        assert(expectedNullable.map(_._2.values.sum) == Seq(4, 18, 8, 19))
        assert(expectedNullable.last._2(Row(null, 1, null, 1)) == 1)
        val expectedFilteredLookup = counts(filteredLookup)
        assert(expectedFilteredLookup == Map(Row(1, 3, null, null, 1) -> 2,
          Row(1, null, null, null, 1) -> 2))
        val expectedExistence = existenceLookups.map(counts)
        assert(expectedExistence == Seq(Map(Row(1, 2, 1) -> 2),
          Map(Row(1, 3, 1) -> 2, Row(1, null, 1) -> 2)))
        val expectedPostLookup = counts(postLookup)
        assert(expectedPostLookup == Map(Row(1, 2, 1, 2, 1) -> 4,
          Row(1, 3, null, null, 1) -> 2, Row(1, null, null, null, 1) -> 2))
        val expectedSnowflake = counts(snowflake)
        val expectedEnriched = counts(enrichedPlans.head)
        assert(expectedEnriched.values.sum == 36)
        val expectedChains = lookupChains.map(plan => plan -> counts(plan))
        assert(expectedChains.forall(_._2.values.sum == 36))
        val expectedOuterRows = counts(optionalPlans.head)
        assert(expectedOuterRows.values.sum == 18)
        assert(expectedOuterRows(Row(1, 2, 1, null, null)) == 2)
        val expectedComposite = counts(compositePlans.head)
        assert(expectedComposite.values.sum == 8)
        val expectedRaw = (rawPlans ++ Seq(rawRight, rangeRight)).map(plan => plan -> counts(plan))
        assert(expectedRaw.map(_._2.values.sum) == Seq(18, 18, 6, 0, 4, 8, 2, 4, 18, 8))
        val expectedMembership = membershipPlans.map(plan => plan -> counts(plan))
        assert(expectedMembership.map(_._2.values.sum) == Seq(18, 6, 0, 6, 0, 6, 8, 2, 4, 18))
        val expectedChained = counts(chained)
        val expectedDirect = counts(direct)
        assert(expectedChained == expectedDirect)
        assert(expectedBounded == expectedDirect)
        assert(expectedDirect == Map(Row(2, 7, 1, 1, 2) -> 2, Row(2, 8, 1, 1, 2) -> 2))
        val expectedListed = counts(listed)
        assert(expectedListed == Map(Row(1, 2, 1, 2) -> 2))
        val expectedOuter = counts(outer)
        assert(expectedOuter == Map(Row(1, 2, 1, 2) -> 4, Row(1, 3, null, null) -> 2,
          Row(1, null, null, null) -> 2))
        val expectedRight = counts(right)
        val expectedExists = counts(exists)
        val expectedMissing = counts(missing)
        assert(expectedExists == Map(Row(1, 2) -> 2))
        assert(expectedMissing == Map(Row(1, 3) -> 2, Row(1, null) -> 2))
        val expectedMembers = frame(memberFacts).collect().toList
        assert(expectedMembers == List.fill(2)(Row(1, 2, 1, 2)))
        val expectedWide = frame(wide).collect().toList.sortBy(_.getInt(2))
        assert(expectedWide == List(7, 7, 8, 8).map(n => Row(1, 2, n, 1, 2)))
        val expectedRange = counts(ranged)
        assert(expectedRange == Map(Row(1, 2, 8, 1, 2, 7) -> 1))
        val expectedTriple = counts(triple)
        assert(expectedTriple == Map(Row(1, 2, 7, 1, 2, 7) -> 1))
        val expectedFiltered = counts(withHaving)
        assert(expectedFiltered == Map(Row(1, 10L, 1, 2, 2L) -> 1))
        val expectedBoth = counts(both)
        val expectedEmpty = counts(empty)
        assert(expectedEmpty == Map(Row(1, 10L, null, null, null) -> 1))
        val expectedUnmatched = counts(unmatched)
        assert(expectedUnmatched == Map(Row(1, 10L, null, null) -> 1))
        val expectedReverse = counts(rightSummary)
        val expectedLayers = counts(layered)
        assert(expectedLayers == Map(Row(1, 10L, 1, 2L) -> 1))
        val expectedPeers = peers.map(plan => plan -> counts(plan))
        assert(expectedPeers.head._2 == Map(Row(1, 10L, 1, 2L) -> 1))
        val expectedLookups = groupedLookups.map(counts)
        assert(expectedLookups.head == Map(
          Row(1, 2, 1, 2, 2L) -> 2, Row(1, 3, 1, 2, 2L) -> 2,
          Row(1, null, 1, 2, 2L) -> 2))
        assert(expectedLookups.last.isEmpty)
        val expectedSingle = counts(single)
        assert(expectedSingle == Map(Row(1, 10L, 1, 2, 2L) -> 1, Row(1, 10L, 1, null, 0L) -> 1))
        val expectedPairs = counts(compared)
        assert(expectedPairs.values.sum == 3)
        assert(expectedPairs(Row(1, 3, 6L, 1, 2, 2L)) == 1)
        assert(expectedPairs(Row(1, 2, 4L, null, null, null)) == 1)
        val expectedDetails = counts(details)
        assert(expectedDetails.values.sum == 6)
        assert(expectedDetails(Row(1, null, null, 1, null, 0L)) == 1)
        val expectedPaired = counts(paired)
        assert(expectedPaired == Map(Row(1, 2, 4L, 1, 2, 2L) -> 1))
        val expectedGrouped = counts(grouped)
        assert(counts(fromBuild) == expectedInner)
        assert(counts(fromRight) == expectedInner)
        assert(counts(renamedFacts) == expectedInner)
        assert(counts(renamedGroups) == expectedGrouped)
        assert(counts(boundedGroups) == expectedGrouped)
        assert(expectedGrouped == Map(Row(1, 2, 4L, 1, 2) -> 2))
        spark.conf.set("spark.cudf.sql.enabled", "true")
        assert(existenceLookups.map(p => counts(prune(p))) == expectedExistence)
        assert(counts(earlyLookup) == expectedPostLookup)
        assert(counts(earlyFiltered) == expectedFilteredLookup)
        assert(counts(prunedSnowflake) == expectedSnowflake)
        enrichedPlans.foreach(plan => assert(counts(prune(plan)) == expectedEnriched))
        expectedChains.foreach { case (plan, rows) => assert(counts(prune(plan)) == rows) }
        optionalPlans.foreach(plan => assert(counts(prune(plan)) == expectedOuterRows))
        compositePlans.foreach(plan => assert(counts(prune(plan)) == expectedComposite))
        (expectedRaw ++ expectedNullable).foreach { case (plan, rows) =>
          assert(counts(prune(plan)) == rows)
        }
        expectedMembership.foreach { case (plan, rows) =>
          assert(late(plan) != plan)
          assert(counts(late(plan)) == rows)
        }
        assert(counts(prunedLayers) == expectedLayers)
        val expectedCounts = Map(Row(1, 10L, 1, 2, 2L) -> 1, Row(1, 10L, 1, null, 0L) -> 1)
        assert(counts(measured) == expectedCounts)
        assert(counts(prunedCounts) == expectedCounts)
        val expectedMixed = Map(Row(1, 10L, 1, 2L, 1L) -> 1)
        assert(counts(mixedCounts) == expectedMixed)
        assert(counts(prunedMixed) == expectedMixed)
        expectedPeers.foreach { case (plan, rows) => assert(counts(prune(plan)) == rows) }
        assert(counts(reducedMember) == expectedMember)
        boundedFacts.foreach(plan => assert(counts(prune(plan)) == expectedInner))
        assert(counts(late(distinctFacts)) == expectedDistinct)
        assert(counts(prune(unhintedDistinct)) == expectedDistinct)
        assert(counts(prune(repeatedFacts)) == expectedDistinct)
        assert(counts(prune(uniqueFacts)).isEmpty)
        assert(counts(late(oneKey)) == expectedOneKey)
        expectedOptional.foreach { case (plan, rows) =>
          assert(counts(late(plan)) == rows)
        }
        assert(counts(reducedBranches) == expectedBranches)
        assert(counts(reducedBuild) == expectedBuild)
        assert(counts(reducedJoin) == expectedAlternatives)
        assert(counts(late(shared)) == expectedShared)
        assert(counts(prunedUnion) == expectedCombined)
        assert(counts(late(unionJoin)) == expectedUnion)
        assert(counts(late(chained)) == expectedChained)
        assert(counts(late(throughSemi)) == expectedChained)
        assert(counts(late(boundedJoin)) == expectedBounded)
        assert(counts(late(excludedByRange)).isEmpty)
        assert(counts(late(direct)) == expectedDirect)
        assert(counts(late(directRight)) == expectedDirect)
        assert(frame(late(selected)).collect().toList == expected)
        assert(frame(late(mirrored)).collect().toList == expected)
        assert(counts(prune(withHaving)) == expectedFiltered)
        assert(counts(prune(empty)) == expectedEmpty)
        assert(counts(prune(both)) == expectedBoth)
        assert(counts(prune(unmatched)) == expectedUnmatched)
        assert(counts(prune(rightSummary)) == expectedReverse)
        assert(counts(prune(leftSummary)) == expectedSingle)
        assert(groupedLookups.map(p => counts(prune(p))) == expectedLookups)
        assert(counts(prune(single)) == expectedSingle)
        assert(counts(filteredPairs) == expectedPairs)
        assert(counts(prune(details)) == expectedDetails)
        assert(counts(prune(paired)) == expectedPaired)
        assert(counts(prune(fromBuild)) == expectedInner)
        assert(counts(prune(fromRight)) == expectedInner)
        assert(counts(prune(renamedFacts)) == expectedInner)
        assert(counts(prune(renamedGroups)) == expectedGrouped)
        assert(counts(prune(grouped)) == expectedGrouped)
        assert(counts(reducedGroups) == expectedGrouped)
        assert(counts(prune(ranged)) == expectedRange)
        assert(counts(prune(triple)) == expectedTriple)
        assert(counts(prune(listed)) == expectedListed)
        assert(counts(prune(outer)) == expectedOuter)
        assert(counts(prune(right)) == expectedRight)
        assert(counts(prune(exists)) == expectedExists)
        assert(counts(prune(missing)) == expectedMissing)
        assert(frame(filtered).collect().toList == expectedMembers)
        assert(frame(pruned).collect().toList.sortBy(_.getInt(2)) == expectedWide)
        assert(frame(late(wider)).collect().toList.sortBy(_.getInt(2)) == expectedWide)
        val df = frame(result)
        assert(df.collect().toList == expected)
        assert(collect(df.queryExecution.executedPlan) {
          case j: org.apache.spark.sql.rapids.execution.GpuHashJoin => j
        }.nonEmpty)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("A selective lookup prunes a chain of outer joins on a preserved key") {
    import org.apache.spark.sql.catalyst.expressions.{Add, CaseWhen, Expression, If, Or}
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Max}
    import org.apache.spark.sql.catalyst.plans.{LeftAnti, RightOuter}
    import org.apache.spark.sql.catalyst.plans.logical.Union

    val dir = Files.createTempDirectory(tmpRoot, "outer-chain")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val probe = input("probe", "(1,2), (1,3), (2,1), (NULL,1), (1,NULL) AS t(i,j)", 3L << 30)
        val first = input("first", "(1,2), (1,2), (1,NULL), (2,1) AS t(k,l)", 3L << 30)
        val second = first.newInstance()
        val dim = input("dim",
          "(1,1,7), (1,1,8), (2,0,9), (NULL,1,10) AS t(id,flag,price)", 1L << 20)
        val Seq(i, j) = probe.output
        val Seq(k, l) = first.output
        val Seq(m, n) = second.output
        val Seq(id, flag, price) = dim.output
        val keys = Project(Seq(id), Filter(EqualTo(flag, Literal(1)), dim))
        def restrict(p: LogicalPlan, key: Attribute) =
          Join(p, keys, LeftSemi, Some(EqualTo(key, id)), JoinHint.NONE)
        val renamed = Alias(i, "probe_key")()
        val resultKey = Alias(renamed.toAttribute, "result_key")()
        def chain(
            a: LogicalPlan,
            b: LogicalPlan,
            c: LogicalPlan,
            key: Attribute,
            alias: Option[Alias] = None): Join = {
          val inner = Join(a, b, LeftOuter,
            Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE)
          val projected = Project(Seq(alias.getOrElse(i), j, k, l), inner)
          val middle = alias.map(_.toAttribute).getOrElse(key)
          val outer = Join(projected, c, LeftOuter,
            Some(And(EqualTo(j, n), EqualTo(middle, m))), JoinHint.NONE)
          val output = alias.map(_ => resultKey).getOrElse(key)
          Join(Project(Seq(output, j, l, n), outer), keys, Inner,
            Some(EqualTo(id, output.toAttribute)), JoinHint.NONE)
        }
        def prune(p: LogicalPlan) = RapidsPipelinedExchangeUtils.pruneJoinInputs(p)
        val original = chain(probe, first, second, i)
        val early = chain(restrict(probe, i), restrict(first, k), restrict(second, m), i)
        assert(prune(original) == early)
        assert(early.resolved && early.output == original.output)
        assert(prune(early) == early)
        // The final lookup needs both a matching key and a qualifying row.
        // Filter all three shuffle inputs by key and retain the range test.
        val range = GreaterThan(j, id)
        val required = EqualTo(i, id)
        val bounded = original.copy(condition = Some(And(range, required)))
        val reducedBounded = prune(bounded)
        assert(reducedBounded == early.copy(condition = bounded.condition))
        assert(reducedBounded.resolved && reducedBounded.output == bounded.output)
        assert(prune(reducedBounded) == reducedBounded)
        val reversed = bounded.copy(left = keys, right = original.left)
        assert(prune(reversed) == reversed.copy(right = early.left))
        Seq(Or(required, range), And(EqualNullSafe(i, id), range),
          And(required, GreaterThan(SparkPartitionID(), id))).foreach { cond =>
          val blocked = original.copy(condition = Some(cond))
          assert(blocked.resolved && prune(blocked) == blocked)
        }

        // If the lookup is already below the shuffle, the opposite side
        // can still share its broadcast, even with a residual comparison.
        val qualified = Join(probe, keys, Inner, bounded.condition, JoinHint.NONE)
        val left = Project(Seq(i, j), qualified)
        val paired = Join(left, first, LeftOuter, Some(And(EqualTo(i, k), EqualTo(j, l))),
          JoinHint.NONE)
        val narrowed = paired.copy(right = restrict(first, k))
        assert(prune(paired) == narrowed)
        assert(narrowed.resolved && narrowed.output == paired.output)
        assert(prune(narrowed) == narrowed)
        val choice = paired.copy(left = left.copy(child =
          qualified.copy(condition = Some(Or(required, range)))))
        assert(prune(choice) == choice)

        val optional = chain(probe, first, second, k)
        assert(prune(optional) == optional)

        // The lookup restricts i, but the outer join shuffles on j alone.
        // Keep every optional row, even when k is absent from the lookup.
        def differentKey(a: LogicalPlan, mirror: Boolean): Join = {
          val cond = Some(EqualTo(j, k))
          val outer = if (mirror) {
            Join(first, a, RightOuter, cond, JoinHint.NONE)
          } else {
            Join(a, first, LeftOuter, cond, JoinHint.NONE)
          }
          Join(Project(Seq(i, j, k, l), outer), keys, Inner, Some(EqualTo(i, id)), JoinHint.NONE)
        }
        val byOtherKey = Seq(false, true).map { mirror =>
          val before = differentKey(probe, mirror)
          val after = differentKey(restrict(probe, i), mirror)
          assert(prune(before) == after && prune(after) == after)
          assert(after.resolved && after.output == before.output)
          val optionalKey = before.copy(condition = Some(EqualTo(k, id)))
          assert(prune(optionalKey) == optionalKey)
          (before, after)
        }

        // Two prices for id = 1 survive HAVING. Reuse the projected keys
        // for membership without collapsing the final pair of matches.
        val active = Alias(Max(flag).toAggregateExpression(), "active")()
        val byPrice = Aggregate(Seq(price, id), Seq(id, active), dim)
        val members = Project(Seq(id), Filter(EqualTo(active.toAttribute, Literal(1)), byPrice))
        def groupedLookup(plan: LogicalPlan) = plan.transformUp {
          case p: Project if p == keys => members
        }
        val detailed = groupedLookup(original)
        val reducedDetail = prune(detailed)
        assert(reducedDetail == groupedLookup(early))
        assert(reducedDetail.resolved && reducedDetail.output == detailed.output)
        assert(prune(reducedDetail) == reducedDetail)
        // A zero count must keep the group even though no row passed FILTER.
        // COUNT(DISTINCT) must count the two identical flags only once.
        val rows = Count(Seq(Literal(1))).toAggregateExpression()
        val zero = Alias(rows.copy(filter = Some(EqualTo(flag, Literal(0)))), "zeros")()
        val unique = Alias(Count(Seq(flag)).toAggregateExpression(isDistinct = true), "n")()
        def withMeasure(measure: Alias, value: Long, source: LogicalPlan = dim) = {
          val agg = Aggregate(Seq(id), Seq(id, measure), source)
          val surviving = Filter(EqualTo(measure.toAttribute, Literal(value)), agg)
          def replace(plan: LogicalPlan) = plan.transformUp {
            case p: Project if p == keys => Project(Seq(id), surviving)
          }
          (replace(original), replace(early))
        }
        // Only the combined input has three rows for id = 1. Neither branch
        // alone can decide which keys survive HAVING.
        val extra = dim.newInstance()
        val extraPrice = extra.output.last
        val copies = Alias(rows, "copies")()
        def unionLookup(condition: Expression) =
          withMeasure(copies, 3L, Union(Seq(dim, Filter(condition, extra))))
        val acrossBranches = unionLookup(LessThanOrEqual(extraPrice, Literal(7)))
        val (unsafeBranch, _) =
          unionLookup(LessThanOrEqual(Add(extraPrice, Literal(1)), Literal(8)))
        assert(prune(unsafeBranch) == unsafeBranch)
        val testFlag = EqualTo(flag, Literal(0))
        def countWhen(value: Expression) =
          withMeasure(Alias(Count(Seq(value)).toAggregateExpression(), "matches")(), 0L)
        val nullInt = Literal.create(null, IntegerType)
        val ifCount = countWhen(If(testFlag, price, nullInt))
        val singleCase = countWhen(CaseWhen(Seq(testFlag -> Literal(1))))
        val (unsafeValue, _) = countWhen(If(testFlag, Add(price, flag), nullInt))
        assert(prune(unsafeValue) == unsafeValue)
        val counted = Seq(withMeasure(zero, 0L), acrossBranches, ifCount, singleCase,
          withMeasure(unique, 1L))
        counted.foreach { case (before, after) =>
          assert(prune(before) == after)
          assert(after.resolved && after.output == before.output)
          assert(prune(after) == after)
        }
        val computed = Alias(rows.copy(filter = Some(EqualTo(Add(flag, price), Literal(8)))),
          "computed")()
        val (unsafeLookup, _) = withMeasure(computed, 1L)
        assert(prune(unsafeLookup) == unsafeLookup)

        val measured = original.copy(right = members.copy(projectList = Seq(active.toAttribute)),
          condition = Some(EqualTo(i, active.toAttribute)))
        assert(measured.resolved && prune(measured) == measured)

        // The alternative can reject matches, but every match still needs
        // i = k. Do not infer that equality if it occurs only inside the OR.
        def conditional(a: LogicalPlan, b: LogicalPlan) = {
          val residual = Or(GreaterThan(j, Literal(2)), EqualTo(l, Literal(2)))
          val facts = Join(a, b, LeftOuter, Some(And(EqualTo(i, k), residual)), JoinHint.NONE)
          Join(Project(Seq(i, j, l), facts), keys, Inner, Some(EqualTo(i, id)), JoinHint.NONE)
        }
        val conditionalJoin = conditional(probe, first)
        val conditionalResult = prune(conditionalJoin)
        assert(conditionalResult == conditional(restrict(probe, i), restrict(first, k)))
        assert(conditionalResult.resolved && conditionalResult.output == conditionalJoin.output)
        assert(prune(conditionalResult) == conditionalResult)
        val alternativeKey = conditionalJoin.transformUp {
          case join: Join if join.joinType == LeftOuter =>
            join.copy(condition = Some(And(EqualTo(j, l),
              Or(EqualTo(i, k), GreaterThan(j, Literal(1))))))
        }
        assert(prune(alternativeKey) == alternativeKey)

        // Mirror both joins while keeping the same projection order. Only
        // the preserved right key can restrict the optional inputs.
        def mirror(plan: LogicalPlan): LogicalPlan = plan.transformUp {
          case j @ Join(left, right, LeftOuter, _, _) =>
            j.copy(left = right, right = left, joinType = RightOuter)
        }
        val mirrored = mirror(original)
        val reducedRightOuter = prune(mirrored)
        assert(reducedRightOuter == mirror(early))
        assert(reducedRightOuter.resolved && reducedRightOuter.output == mirrored.output)
        assert(prune(reducedRightOuter) == reducedRightOuter)
        assert(prune(mirror(optional)) == mirror(optional))

        // Group the first optional input before joining. HAVING must still see
        // both copies of (1, 2), and the second join must retain unmatched rows.
        val count = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "copies")()
        def groups(input: LogicalPlan) = Filter(GreaterThan(count.toAttribute, Literal(1L)),
          Aggregate(Seq(k, l), Seq(k, l, count), input))
        val grouped = chain(probe, groups(first), second, i)
        val prunedGroups = prune(grouped)
        assert(prunedGroups == chain(restrict(probe, i), groups(restrict(first, k)),
          restrict(second, m), i))
        assert(prunedGroups.resolved && prunedGroups.output == grouped.output)
        assert(prune(prunedGroups) == prunedGroups)
        val sum = Alias(Sum(l).toAggregateExpression(), "total")()
        val unsafe = chain(probe, Aggregate(Seq(k, l), Seq(k, l, sum), first), second, i)
        assert(prune(unsafe) == unsafe)

        // A lookup may also constrain the preserved groups. Membership must
        // not multiply the rows counted by HAVING when the lookup has duplicates.
        def sales(input: LogicalPlan) = Filter(EqualTo(count.toAttribute, Literal(1L)),
          Aggregate(Seq(i, j), Seq(i, j, count), input))
        val groupedProbe = chain(sales(probe), first, second, i)
        val prunedProbe = prune(groupedProbe)
        assert(prunedProbe == chain(sales(restrict(probe, i)), restrict(first, k),
          restrict(second, m), i))
        assert(prunedProbe.resolved && prunedProbe.output == groupedProbe.output)
        assert(prune(prunedProbe) == prunedProbe)
        val probeSum = Alias(Sum(j).toAggregateExpression(), "total")()
        val unsafeProbe = chain(Aggregate(Seq(i, j), Seq(i, j, probeSum), probe),
          first, second, i)
        assert(prune(unsafeProbe) == unsafeProbe)
        // A lookup on an aggregate result cannot filter its input rows.
        val maxKey = Alias(Max(j).toAggregateExpression(), "maximum")(exprId = i.exprId)
        val derived = chain(Aggregate(Seq(j), Seq(maxKey, j), probe), first, second, i)
        assert(derived.resolved && prune(derived) == derived)

        // Both sides rename grouping keys. The second optional grouping
        // renames the same key again, so the scan needs the innermost ID.
        val vendor = Alias(i, "vendor")()
        val supplier = Alias(k, "supplier")()
        val stock = Alias(supplier.toAttribute, "stock")()
        def byVendor(input: LogicalPlan) = Filter(EqualTo(count.toAttribute, Literal(1L)),
          Aggregate(Seq(i, j), Seq(vendor, j, count), input))
        def byStock(input: LogicalPlan) = Aggregate(Seq(supplier.toAttribute, l), Seq(stock, l),
          Aggregate(Seq(k, l), Seq(supplier, l), input))
        def renamedGroups(a: LogicalPlan, b: LogicalPlan, c: LogicalPlan) = {
          val v = vendor.toAttribute
          val inner = Join(byVendor(a), byStock(b), LeftOuter,
            Some(And(EqualTo(j, l), EqualTo(stock.toAttribute, v))), JoinHint.NONE)
          val outer = Join(Project(Seq(v, j, l), inner), c, LeftOuter,
            Some(And(EqualTo(j, n), EqualTo(v, m))), JoinHint.NONE)
          Join(Project(Seq(v, j, l, n), outer), keys, Inner, Some(EqualTo(id, v)), JoinHint.NONE)
        }
        val renamedGroupsPlan = renamedGroups(probe, first, second)
        val prunedAliases = prune(renamedGroupsPlan)
        assert(prunedAliases == renamedGroups(restrict(probe, i), restrict(first, k),
          restrict(second, m)))
        assert(prunedAliases.resolved && prunedAliases.output == renamedGroupsPlan.output)
        assert(prune(prunedAliases) == prunedAliases)

        // Group after both outer joins. The lookup must not multiply the
        // four matched rows until after HAVING has tested their count.
        def summary(plan: Join, measure: Alias, key: Attribute): Join = {
          val group = Alias(key, "group_key")(exprId = vendor.exprId)
          val agg = Aggregate(Seq(key, j), Seq(group, j, measure), plan.left)
          plan.copy(left = Filter(GreaterThan(measure.toAttribute, Literal(1L)), agg),
            condition = Some(EqualTo(group.toAttribute, id)))
        }
        val totals = summary(original, count, i)
        val prunedTotals = prune(totals)
        assert(prunedTotals == summary(early, count, i))
        assert(prunedTotals.resolved && prunedTotals.output == totals.output)
        assert(prune(prunedTotals) == prunedTotals)
        // The lookup key is not the first column. Only the final join should
        // attach the two different prices to each surviving group.
        val prices = Project(Seq(price, id), keys.child)
        val priced = totals.copy(right = prices)
        val prunedPrices = prune(priced)
        assert(prunedPrices == summary(early, count, i).copy(right = prices))
        assert(prunedPrices.resolved && prunedPrices.output == priced.output)
        assert(prune(prunedPrices) == prunedPrices)
        val pricesFirst = priced.copy(left = prices, right = priced.left)
        val reducedRight = pricesFirst.copy(right = summary(early, count, i).left)
        assert(prune(pricesFirst) == reducedRight)
        assert(prune(reducedRight) == reducedRight)
        // Either input can supply the grouping key of an inner join. The two
        // matches must survive HAVING before the price lookup duplicates them.
        def matched(a: LogicalPlan, b: LogicalPlan, key: Attribute): Join = {
          val facts = Join(a, b, Inner, Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE)
          summary(priced.copy(left = Project(Seq(key, j), facts)), count, key)
        }
        val matches = Seq(i, k).map { key =>
          val input = matched(probe, first, key)
          val result = prune(input)
          assert(result == matched(restrict(probe, i), restrict(first, k), key))
          assert(result.resolved && result.output == input.output)
          assert(prune(result) == result)
          val blocked = input.transformUp {
            case fact: Join if fact.left == probe => fact.copy(condition = Some(EqualTo(j, l)))
          }
          assert(blocked.resolved && prune(blocked) == blocked)
          (input, result)
        }
        // The second union branch supplies its key from the opposite side.
        // Both branches contribute to the same count before the price lookup.
        def branch(a: LogicalPlan, b: LogicalPlan, value: Attribute, key: Attribute) =
          Project(Seq(value, key), Join(a, b, Inner,
            Some(And(EqualTo(j, l), EqualTo(k, i))), JoinHint.NONE))
        def combined(left: LogicalPlan, right: LogicalPlan) =
          summary(priced.copy(left = Union(Seq(left, right))), count, i)
        val salesBranch = branch(probe, first, j, i)
        val stockBranch = branch(probe, first, l, k)
        val union = combined(salesBranch, stockBranch)
        val prunedUnion = prune(union)
        assert(prunedUnion == combined(
          branch(restrict(probe, i), restrict(first, k), j, i),
          branch(restrict(probe, i), restrict(first, k), l, k)))
        assert(prunedUnion.resolved && prunedUnion.output == union.output)
        assert(prune(prunedUnion) == prunedUnion)
        val limited = combined(salesBranch, LocalLimit(Literal(1), stockBranch))
        assert(limited.resolved && prune(limited) == limited)
        // The intervening join uses j. All matches with n = 2 must
        // survive even though 2 is absent from the lookup.
        val reducedSales = branch(restrict(probe, i), restrict(first, k), j, i)
        def across(sales: LogicalPlan, reverse: Boolean) = {
          val (a, b) = if (reverse) (second, sales) else (sales, second)
          val middle = Join(a, b, Inner, Some(EqualTo(j, n)), JoinHint.NONE)
          Join(Project(Seq(i, j, n), middle), prices, Inner, Some(EqualTo(i, id)), JoinHint.NONE)
        }
        val intervening = Seq(false, true).map { reverse =>
          val input = across(salesBranch, reverse)
          val result = prune(input)
          assert(result == across(reducedSales, reverse))
          assert(result.resolved && result.output == input.output)
          assert(prune(result) == result)
          (input, result)
        }
        // Only the first join shares the lookup key. The second must still
        // match both copies of n = 2 and handle j = 3 and null as unmatched.
        val preserved = Seq(LeftOuter, LeftSemi, LeftAnti).map { kind =>
          def through(a: LogicalPlan, b: LogicalPlan): Join = {
            val sales = Join(a, b, LeftOuter, Some(And(EqualTo(i, k), EqualTo(j, l))),
              JoinHint.NONE)
            val middle = Join(Project(Seq(i, j, l), sales), second, kind,
              Some(EqualTo(j, n)), JoinHint.NONE)
            val cols = if (kind == LeftOuter) Seq(i, j, n) else Seq(i, j)
            Join(Project(cols, middle), prices, Inner, Some(EqualTo(i, id)), JoinHint.NONE)
          }
          val input = through(probe, first)
          val result = prune(input)
          assert(result == through(restrict(probe, i), restrict(first, k)))
          assert(result.resolved && result.output == input.output)
          assert(prune(result) == result)
          if (kind == LeftOuter) {
            assert(prune(mirror(input)) == mirror(result))
          }
          (input, result)
        }
        // The lookup key comes from the other branch of the inner join.
        // Prune both inputs of the anti join without losing any exclusions.
        def remaining(a: LogicalPlan, b: LogicalPlan) =
          Join(a, b, LeftAnti, Some(And(EqualNullSafe(i, m), GreaterThan(n, j))), JoinHint.NONE)
        val nested = matched(remaining(probe, second), first, k)
        val prunedNested = prune(nested)
        assert(prunedNested == matched(remaining(restrict(probe, i), restrict(second, m)),
          restrict(first, k), k))
        assert(prunedNested.resolved && prunedNested.output == nested.output)
        assert(prune(prunedNested) == prunedNested)
        val excluded = matched(Join(probe, second, LeftAnti,
          Some(And(EqualTo(i, m), EqualTo(j, n))), JoinHint.NONE), first, k)
        assert(prune(excluded) != excluded)
        val unrelated = matched(Join(probe, second, LeftAnti, Some(EqualTo(j, n)), JoinHint.NONE),
          first, k)
        assert(unrelated.resolved && prune(unrelated) == unrelated)
        val optionalGroups = summary(original, count, l)
        assert(optionalGroups.resolved && prune(optionalGroups) == optionalGroups)
        val unsafeTotals = summary(original, probeSum, i)
        assert(unsafeTotals.resolved && prune(unsafeTotals) == unsafeTotals)

        val aliased = chain(probe, first, second, i, Some(renamed))
        val reduced = prune(aliased)
        assert(reduced == chain(restrict(probe, i), restrict(first, k), restrict(second, m),
          i, Some(renamed)))
        assert(reduced.resolved && reduced.output == aliased.output)
        assert(prune(reduced) == reduced)
        Seq(k, SparkPartitionID()).foreach { source =>
          val alias = Alias(source, renamed.name)(exprId = renamed.exprId)
          val blocked = chain(probe, first, second, i, Some(alias))
          assert(prune(blocked) == blocked)
        }

        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        spark.conf.set("spark.cudf.sql.enabled", "false")
        def sortedRows(plan: LogicalPlan) = frame(plan).collect().toList.sortBy(_.toString)
        val expectedCounts = counted.map { case (before, _) => sortedRows(before) }
        val expectedOtherKey = sortedRows(byOtherKey.head._1)
        assert(expectedOtherKey.size == 6)
        assert(expectedOtherKey.count(_ == Row(1, 2, 2, 1, 1)) == 2)
        assert(expectedCounts.head.nonEmpty && expectedCounts.head != expectedCounts.last)
        val expectedPaired = frame(paired).collect().toList.sortBy(_.toString)
        val expectedBounded = frame(bounded).collect().toList.sortBy(_.toString)
        assert(expectedBounded.size == 10)
        val expectedConditional = frame(conditionalJoin).collect().toList.sortBy(_.toString)
        val expected = frame(original).collect().toList
        // Grouping emits id = 1 once. The two outer joins still produce
        // four matches for j = 2 and preserve both unmatched rows.
        val unionRows = List.fill(4)(Row(1, 2, 2, 2, 1)) ++
          List(Row(1, 3, null, null, 1), Row(1, null, null, null, 1))
        assert(expectedCounts(1) == unionRows.sortBy(_.toString))
        assert(expectedCounts(2) == expectedCounts.head)
        assert(expectedCounts(3) == expectedCounts.head)
        assert(frame(mirrored).collect().toList.sortBy(_.toString) == expected.sortBy(_.toString))
        assert(frame(detailed).collect().toList.sortBy(_.toString) == expected.sortBy(_.toString))
        val expectedGroups = frame(grouped).collect().toList
        val expectedAliases = frame(renamedGroupsPlan).collect().toList
        val expectedTotals = frame(totals).collect().toList
        val expectedMatches = matches.map { case (input, _) =>
          frame(input).collect().toList.sortBy(_.getInt(3))
        }
        assert(expectedMatches.forall(_ == List(Row(1, 2, 2L, 7, 1), Row(1, 2, 2L, 8, 1))))
        val before = intervening.map { case (input, _) =>
          frame(input).collect().toList.sortBy(_.getInt(3))
        }
        assert(before.forall(_ == List.fill(4)(Row(1, 2, 2, 7, 1)) ++
          List.fill(4)(Row(1, 2, 2, 8, 1))))
        val expectedPreserved = preserved.map { case (input, _) =>
          frame(input).collect().toList.sortBy(_.toString)
        }
        assert(expectedPreserved.map(_.size) == Seq(12, 4, 4))
        val expectedNested = frame(nested).collect().toList.sortBy(_.getInt(3))
        assert(expectedNested == expectedMatches.head)
        assert(frame(excluded).collect().isEmpty)
        val expectedPrices = frame(priced).collect().toList.sortBy(_.getInt(3))
        assert(expectedPrices == List(Row(1, 2, 4L, 7, 1), Row(1, 2, 4L, 8, 1)))
        val firstPrices = frame(pricesFirst).collect().toList.sortBy(_.getInt(0))
        assert(firstPrices == List(Row(7, 1, 1, 2, 4L), Row(8, 1, 1, 2, 4L)))
        assert(frame(union).collect().toList.sortBy(_.getInt(3)) == expectedPrices)
        assert(expectedTotals == List.fill(2)(Row(1, 2, 4L, 1)))
        assert(expectedAliases.size == 8)
        val expectedProbe = frame(groupedProbe).collect().toList
        assert(expectedProbe.size == 12)
        assert(expectedGroups.count(_ == Row(1, 2, 2, 2, 1)) == 4)
        assert(expectedGroups.size == 8)
        // Two matches on each optional side and two copies of the lookup key.
        assert(expected.count(_ == Row(1, 2, 2, 2, 1)) == 8)
        assert(expected.count(_ == Row(1, 3, null, null, 1)) == 2)
        assert(expected.count(_ == Row(1, null, null, null, 1)) == 2)
        assert(expected.size == 12)
        spark.conf.set("spark.cudf.sql.enabled", "true")
        assert(counted.map { case (_, after) => sortedRows(after) } == expectedCounts)
        byOtherKey.foreach { case (_, after) => assert(sortedRows(after) == expectedOtherKey) }
        assert(frame(narrowed).collect().toList.sortBy(_.toString) == expectedPaired)
        assert(frame(reducedBounded).collect().toList.sortBy(_.toString) == expectedBounded)
        assert(frame(reducedDetail).collect().toList.sortBy(_.toString) ==
          expected.sortBy(_.toString))
        assert(frame(conditionalResult).collect().toList.sortBy(_.toString) ==
          expectedConditional)
        assert(frame(prunedTotals).collect().toList == expectedTotals)
        matches.zip(expectedMatches).foreach { case ((_, result), rows) =>
          assert(frame(result).collect().toList.sortBy(_.getInt(3)) == rows)
        }
        assert(frame(prunedUnion).collect().toList.sortBy(_.getInt(3)) == expectedPrices)
        assert(frame(prunedNested).collect().toList.sortBy(_.getInt(3)) == expectedNested)
        intervening.zip(before).foreach { case ((_, result), rows) =>
          assert(frame(result).collect().toList.sortBy(_.getInt(3)) == rows)
        }
        preserved.zip(expectedPreserved).foreach { case ((_, result), rows) =>
          assert(frame(result).collect().toList.sortBy(_.toString) == rows)
        }
        assert(frame(prune(excluded)).collect().isEmpty)
        assert(frame(prunedPrices).collect().toList.sortBy(_.getInt(3)) == expectedPrices)
        assert(frame(reducedRight).collect().toList.sortBy(_.getInt(0)) == firstPrices)
        assert(frame(prunedAliases).collect().toList.sortBy(_.toString) ==
          expectedAliases.sortBy(_.toString))
        assert(frame(prunedProbe).collect().toList.sortBy(_.toString) ==
          expectedProbe.sortBy(_.toString))
        assert(frame(prunedGroups).collect().toList.sortBy(_.toString) ==
          expectedGroups.sortBy(_.toString))
        assert(frame(reduced).collect().toList.sortBy(_.toString) == expected.sortBy(_.toString))
        assert(frame(reducedRightOuter).collect().toList.sortBy(_.toString) ==
          expected.sortBy(_.toString))
        val df = frame(early)
        assert(df.collect().toList.sortBy(_.toString) == expected.sortBy(_.toString))
        assert(collect(df.queryExecution.executedPlan) {
          case j: org.apache.spark.sql.rapids.execution.GpuHashJoin => j
        }.nonEmpty)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Filter wide shuffle builds without a second broadcast") {
    import org.apache.spark.sql.catalyst.plans.logical.{BROADCAST, NO_BROADCAST_HASH}

    val dir = Files.createTempDirectory(tmpRoot, "wide-lookup")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val facts = input("f", "(1), (1), (2), (3) AS t(i)", 3L << 30)
        val wide = input("w", "(1,7,'a'), (2,8,'b'), (3,NULL,'c') AS t(k,d,v)", 3L << 30)
        val dim = input("d", "(7,1), (7,1), (8,0), (NULL,1) AS t(id,flag)", 1L << 20)
        val Seq(k, d, v) = wide.output
        val Seq(id, flag) = dim.output
        val data = Project(wide.output, Filter(IsNotNull(k), wide))
        val keys = Project(Seq(id), Filter(EqualTo(flag, Literal(1)), dim))
        val lookup = Join(data, keys, Inner, Some(EqualTo(id, d)), JoinHint.NONE)
        val build = Project(Seq(k, v), lookup)
        val pair = Join(facts, build, Inner, Some(EqualTo(facts.output.head, k)), JoinHint.NONE)
        def prune(p: LogicalPlan) =
          RapidsPipelinedExchangeUtils.pruneJoinInputs(p, hintedOnly = true)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val expected = frame(pair).collect().toList
        assert(expected == List.fill(4)(Row(1, 1, "a")))
        spark.conf.set("spark.cudf.sql.enabled", "true")
        val result = prune(pair)
        val partitioned = HintInfo(strategy = Some(NO_BROADCAST_HASH))
        assert(result == pair.copy(hint = JoinHint(None, Some(partitioned))))
        assert(prune(result) == result)
        val df = frame(result)
        assert(df.collect().toList == expected)
        assert(collect(df.queryExecution.executedPlan) {
          case j: org.apache.spark.sql.rapids.execution.GpuHashJoin => j
        }.nonEmpty)
        val explicit = pair.copy(hint = JoinHint(None, Some(HintInfo(Some(BROADCAST)))))
        assert(prune(explicit) == explicit)
        val outer = pair.copy(joinType = LeftOuter)
        assert(prune(outer) == outer)
        val narrow = pair.copy(right = build.copy(projectList = Seq(k)))
        assert(prune(narrow) == narrow)
        val grouped = pair.copy(left = Aggregate(facts.output, facts.output, facts))
        assert(prune(grouped) == grouped)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Composite fact joins filter each input independently and preserve duplicate lookups") {
    val dir = Files.createTempDirectory(tmpRoot, "fact-lookups")
    try {
      withCustomSession(baseGpuConf("local[2]")) { spark =>
        def input(name: String, rows: String, size: Long): LogicalRelation = {
          val path = dir.resolve(name).toString
          spark.sql(s"SELECT * FROM VALUES $rows").write.parquet(path)
          scanWithSize(spark, path, size)
        }
        val a = input("a", "(1,2,3), (1,3,0), (2,1,4) AS t(i,j,v)", 3L << 30)
        val b = input("b", "(1,2,7), (1,3,7), (2,1,NULL), (2,1,8) AS t(k,l,d)", 3L << 30)
        val dim = input("dim", "(7,1), (7,1), (8,0), (NULL,1) AS t(id,flag)", 1L << 20)
        val Seq(i, j, v) = a.output
        val Seq(k, l, d) = b.output
        val Seq(id, flag) = dim.output
        val filtered = Filter(GreaterThan(v, Literal(0)), a)
        val keys = Project(Seq(id), Filter(EqualTo(flag, Literal(1)), dim))
        val pair = And(EqualTo(i, k), EqualTo(j, l))
        val facts = Join(filtered, b, Inner, Some(pair), JoinHint.NONE)
        val lookup = Join(Project(Seq(v, d), facts), keys, Inner,
          Some(EqualTo(d, id)), JoinHint.NONE)
        val rule = PushSelectiveDimJoinBelowFactJoinRule
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        def frame(p: LogicalPlan) = org.apache.spark.sql.classic.Dataset.ofRows(session, p)
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val expected = frame(lookup).collect().toList
        assert(expected == List.fill(2)(Row(3, 7, 7)))
        spark.conf.set("spark.cudf.sql.enabled", "true")
        val result = rule(lookup)
        assert(result == Project(lookup.output, facts.copy(right = lookup.copy(left = b))))
        assert(rule(result) == result)
        val swapped = facts.copy(left = b, right = filtered)
        val reversed = lookup.copy(left = Project(Seq(v, d), swapped))
        assert(rule(reversed) == Project(lookup.output, swapped.copy(left = lookup.copy(left = b))))
        val df = frame(result)
        assert(df.collect().toList == expected)
        assert(collect(df.queryExecution.executedPlan) {
          case j: org.apache.spark.sql.rapids.execution.GpuHashJoin => j
        }.nonEmpty)
        val outer = lookup.copy(left = Project(Seq(v, d), facts.copy(joinType = LeftOuter)))
        assert(rule(outer) == outer)
        val residual = facts.copy(condition = Some(And(EqualTo(i, k), GreaterThan(j, l))))
        val guarded = lookup.copy(left = Project(Seq(v, d), residual))
        assert(rule(guarded) == guarded)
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
        def scan(name: String, bytes: Long): LogicalRelation =
          scanWithSize(spark, path(name), bytes)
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

  test("Union probes discard duplicates only for duplicate-insensitive aggregates") {
    import org.apache.spark.sql.execution.UnionExec
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.codegen.wholeStage", "false")
    withCustomSession(conf) { spark =>
      spark.conf.set("spark.rapids.sql.enabled", "false")
      def query(aggregate: String, hint: String): SparkPlan = spark.sql(
        s"""SELECT /*+ $hint(d) */ name, $aggregate FROM (
           | SELECT * FROM VALUES (1, 3), (1, 3), (2, null), (3, 4) AS a(k, flag)
           | UNION ALL
           | SELECT * FROM VALUES (1, 5), (1, 5), (2, null), (null, 7) AS b(k, flag)
           |) u JOIN VALUES (1, 'a'), (1, 'a'), (1, 'b'), (2, null) AS d(id, name)
           |ON u.k = d.id GROUP BY name""".stripMargin).queryExecution.executedPlan

      Seq("MERGE", "SHUFFLE_HASH").foreach { hint =>
        Seq("bit_or(flag), bit_and(flag)", "min(flag), max(flag)", "min(flag), bit_or(flag)",
            "max(flag) FILTER (WHERE flag > 3)", "name AS grouped_name").foreach { expr =>
          val original = query(expr, hint)
          val grouped = RapidsPipelinedExchangeUtils.compactJoinInputs(original)
          assert(grouped.exists {
            case a: HashAggregateExec => a.child.isInstanceOf[UnionExec]
            case _ => false
          }, grouped.treeString)
          assert(grouped.output == original.output)
          assert(RapidsPipelinedExchangeUtils.compactJoinInputs(grouped).fastEquals(grouped))
          assert(grouped.executeCollect().toSet == original.executeCollect().toSet)
        }
        // Combine flags within a bucket, but keep separate buckets for the same join key.
        val wide = spark.sql(
          s"""SELECT /*+ $hint(d) */ name, bucket, bit_or(flag) FROM (
             | SELECT * FROM VALUES (1, 1, 3), (1, 1, 3) AS a(k, bucket, flag)
             | UNION ALL
             | SELECT * FROM VALUES (1, 1, 5), (1, 2, 7) AS b(k, bucket, flag)
             |) u JOIN VALUES (1, 'a'), (1, 'b') AS d(id, name)
             |ON u.k = d.id GROUP BY name, bucket""".stripMargin).queryExecution.executedPlan
        val compacted = RapidsPipelinedExchangeUtils.compactJoinInputs(wide)
        assert(compacted.exists {
          case a: HashAggregateExec if a.child.isInstanceOf[UnionExec] =>
            a.groupingExpressions.map(_.name) == Seq("k", "bucket") &&
              a.aggregateExpressions.map(_.aggregateFunction.prettyName) == Seq("bit_or")
          case _ => false
        }, compacted.treeString)
        assert(compacted.executeCollect().toSet == wide.executeCollect().toSet)
        Seq("bit_or(flag), count(*)", "bit_xor(flag)", "sum(flag)", "min(flag), count(*)",
            "count(flag) FILTER (WHERE flag > 3)").foreach { expr =>
          val plan = query(expr, hint)
          assert(RapidsPipelinedExchangeUtils.compactJoinInputs(plan).fastEquals(plan))
        }
      }
    }
  }

  test("Union membership builds preserve duplicate probes and nulls") {
    import org.apache.spark.sql.execution.UnionExec
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec

    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.codegen.wholeStage", "false")
    withCustomSession(conf) { spark =>
      spark.conf.set("spark.rapids.sql.enabled", "false")
      for {
        hint <- Seq("MERGE", "SHUFFLE_HASH")
        kind <- Seq("SEMI", "ANTI", "EXISTS")
        equality <- Seq("=", "<=>")
      } {
        val probe = """(SELECT * FROM VALUES (0), (1), (1), (2), (2), (null) AS a(k)
                      | UNION ALL SELECT * FROM VALUES (1), (3), (null) AS c(k)) p""".stripMargin
        val build = """(SELECT * FROM VALUES (1), (1), (null) AS d(k)
                      | UNION ALL SELECT * FROM VALUES (1), (3), (3) AS e(k)) b""".stripMargin
        val query = kind match {
          case "EXISTS" =>
            s"SELECT p.k, EXISTS(SELECT /*+ $hint(b) */ 1 FROM $build " +
              s"WHERE p.k $equality b.k) " +
              "FROM VALUES (0), (1), (1), (2), (null), (3), (null) AS p(k)"
          case _ =>
            s"SELECT /*+ $hint(b) */ p.k FROM $probe LEFT $kind JOIN $build ON p.k $equality b.k"
        }
        val original = spark.sql(query).queryExecution.executedPlan
        val grouped = RapidsPipelinedExchangeUtils.compactJoinInputs(original)
        val local = grouped.collect {
          case a: HashAggregateExec if a.child.isInstanceOf[UnionExec] => a
        }
        assert(local.size == 1, grouped.treeString)
        assert(grouped.output == original.output)
        assert(RapidsPipelinedExchangeUtils.compactJoinInputs(grouped).fastEquals(grouped))
        def rows(plan: SparkPlan): Seq[String] =
          plan.executeCollect().map { r =>
            val key = if (r.isNullAt(0)) "null" else r.getInt(0).toString
            if (kind == "EXISTS") s"$key=${r.getBoolean(1)}" else key
          }.sorted.toSeq
        assert(rows(grouped) == rows(original))
      }
    }
  }

  test("Independent set inputs group duplicate and null tuples before joining") {
    import org.apache.spark.sql.catalyst.plans.logical.{Except, Intersect}

    val dir = Files.createTempDirectory(tmpRoot, "independent-sets")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
    try {
      withCustomSession(conf) { spark =>
        spark.conf.set("spark.rapids.sql.enabled", "false")
        Seq("(1,2),(1,2),(null,3),(null,3),(2,4),(3,5),(4,6),(4,0)",
          "(1,2),(null,3),(null,3),(3,5),(5,7),(6,8)",
          "(1,2),(2,4),(6,8),(7,9)", "(6,8),(8,10)").zipWithIndex.foreach {
          case (rows, i) =>
            val path = dir.resolve(s"input$i").toString
            spark.sql(s"SELECT * FROM VALUES $rows AS t(a,b)").write.parquet(path)
            spark.read.parquet(path).createOrReplaceTempView(s"input$i")
        }
        val first = "SELECT a,b FROM input0"
        val second = "SELECT a,b FROM input1"
        val third = "SELECT a,b FROM input2"
        val low = "SELECT a FROM input0 WHERE b <= 4"
        val high = "SELECT a FROM input0 WHERE b >= 3"
        val known = "SELECT a FROM input0 WHERE a IS NOT NULL"
        val shared = Seq(s"$low INTERSECT $high", s"$high EXCEPT $low",
          s"$low EXCEPT ($high EXCEPT $known)", s"$low INTERSECT $known",
          s"($low UNION $high) EXCEPT $known",
          s"$low INTERSECT ($high UNION ALL $known)",
          s"($high UNION ALL $high) EXCEPT ($low UNION $known)",
          s"($low UNION $known UNION $high) INTERSECT ($high EXCEPT $known)",
          s"(($low UNION $high) EXCEPT $known) UNION ($known INTERSECT $low)",
          s"($low EXCEPT $high) UNION ($high EXCEPT $low)",
          s"($low INTERSECT $high) UNION $known",
          s"$low UNION ($high EXCEPT $known) UNION ($high INTERSECT $known)",
          s"($low EXCEPT ($high EXCEPT $known)) UNION ($known INTERSECT $low)")
        val queries = Seq(s"($first INTERSECT $second) EXCEPT $third",
          s"($first EXCEPT $third) INTERSECT $second", s"$first EXCEPT $second",
          s"$first INTERSECT ($second INTERSECT $third)",
          s"$first INTERSECT ($second EXCEPT $third)",
          s"$first EXCEPT ($second INTERSECT $third)",
          s"$first EXCEPT ($second EXCEPT $third)",
          s"$first INTERSECT ($second UNION $third)",
          s"$first EXCEPT ($second UNION ALL $third)",
          s"($first UNION $second) EXCEPT $third",
          s"($first UNION $second) EXCEPT ($third EXCEPT SELECT a,b FROM input3)",
          s"($first UNION ALL $second) INTERSECT $third",
          s"$first INTERSECT (SELECT b,a FROM input2)")
        val expected = queries.map(q => spark.sql(q).collect().toList.sortBy(_.getInt(1)))
        assert(expected.head == List(Row(null, 3), Row(3, 5)))
        val unions = Seq(s"$low UNION $high", s"$low UNION $low",
          s"$low UNION $high UNION $known", s"$low UNION ($known UNION $high)",
          s"$low UNION $known", s"$high UNION SELECT a FROM input0 WHERE b < 0")
        val separate = Seq(s"$low UNION ALL $high", s"$low UNION SELECT b FROM input0 WHERE b > 3",
          s"$low UNION SELECT a FROM input1 WHERE b >= 3",
          s"$low UNION SELECT a FROM input0 WHERE b + 1 >= 3")
        val unionExpected = (unions ++ separate).map { q =>
          q -> spark.sql(q).collect().toList.sortBy(_.toString)
        }
        val sharedExpected = shared.map(q => spark.sql(q).collect().toList.sortBy(_.toString))
        spark.conf.set("spark.rapids.sql.enabled", "true")
        queries.zip(expected).foreach { case (q, rows) =>
          val df = spark.sql(q)
          val plan = df.queryExecution.analyzed
          assert(plan.toString.contains("_inputs"), plan)
          assert(plan.collect { case op @ (_: Intersect | _: Except) => op }.isEmpty, plan)
          assert(RapidsPipelinedExchangeUtils.groupIndependentSets(plan) == plan)
          assert(df.collect().toList.sortBy(_.getInt(1)) == rows)
          assert(collect(df.queryExecution.executedPlan) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec
                if a.aggregateExpressions.exists(_.aggregateFunction.isInstanceOf[
                  org.apache.spark.sql.rapids.aggregate.GpuBitOrAgg]) => a
          }.nonEmpty)
        }
        unionExpected.foreach { case (q, rows) =>
          val df = spark.sql(q)
          val plan = df.queryExecution.analyzed
          val scans = if (unions.contains(q)) 1 else 2
          assert(plan.collectLeaves().size == scans, plan)
          assert(!plan.toString.contains("_input_bit"), plan)
          assert(df.collect().toList.sortBy(_.toString) == rows)
        }
        val all = spark.sql(s"($low EXCEPT $high) UNION ALL ($high INTERSECT $known)")
        assert(all.queryExecution.analyzed.collectLeaves().size == 2)
        shared.zip(sharedExpected).foreach { case (q, rows) =>
          val df = spark.sql(q)
          val plan = df.queryExecution.analyzed
          assert(plan.toString.contains("_inputs"), plan)
          assert(plan.collectLeaves().size == 1, plan)
          assert(df.collect().toList.sortBy(_.toString) == rows)
          assert(collect(df.queryExecution.executedPlan) {
            case a: com.nvidia.spark.rapids.GpuHashAggregateExec => a
          }.nonEmpty)
        }
        Seq(s"$first EXCEPT ALL $second", s"$first INTERSECT ALL $second",
          s"$first EXCEPT ALL ($second UNION $third)",
          s"$low INTERSECT ALL $high",
          s"$low EXCEPT ALL ($high UNION ALL $known)",
          s"$low EXCEPT ($high UNION SELECT b FROM input0 WHERE b >= 3)",
          s"$low INTERSECT ($high UNION SELECT a FROM input1 WHERE b >= 3)",
          s"$low EXCEPT SELECT b FROM input0 WHERE b >= 3",
          s"$low INTERSECT SELECT a FROM input0 WHERE b + 1 >= 3",
          s"$first INTERSECT ($second UNION $first)",
          s"$first EXCEPT $first").foreach { q =>
          val plan = spark.sql(q).queryExecution.analyzed
          assert(!plan.toString.contains("_inputs"), plan)
        }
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
        // DataFrame operations analyze incrementally. Capture the three inputs
        // before the shared scan rule can combine the first two.
        val (original, expected) = try {
          spark.sql(
            """SELECT * FROM VALUES
              |(0,1,2), (1,1,2), (2,1,2), (2,1,2),
              |(0,NULL,3), (1,NULL,3), (2,NULL,3),
              |(0,4,5), (0,4,5), (0,4,5), (1,4,5),
              |(0,NULL,6), (2,NULL,6), (1,7,8), (2,7,8) AS t(src,a,b)""".stripMargin)
            .repartition(2).write.parquet(path)
          val cpu = common()
          (cpu.queryExecution.analyzed, cpu.collect().toList.sortBy(_.getInt(1)))
        } finally {
          spark.conf.set("spark.rapids.sql.enabled", "true")
        }
        assert(expected == List(Row(1, 2), Row(null, 3)))
        assert(common().collect().toList.sortBy(_.getInt(1)) == expected)
        val grouped = RapidsPipelinedExchangeUtils.groupSharedIntersections(original)
        assert(grouped != original && grouped.output == original.output)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        val df = org.apache.spark.sql.classic.Dataset.ofRows(session, grouped)
        assert(df.collect().toList.sortBy(_.getInt(1)) == expected)
        val plan = df.queryExecution.executedPlan
        assert(collect(plan) { case a: com.nvidia.spark.rapids.GpuHashAggregateExec
          if a.aggregateExpressions.exists(_.aggregateFunction.isInstanceOf[
            org.apache.spark.sql.rapids.aggregate.GpuBitOrAgg]) => a }.nonEmpty, plan)
        // Keep the negative cases in their original set-operation form as well.
        spark.conf.set("spark.rapids.sql.enabled", "false")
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

  test("Grouped anti joins share only compatible shuffle keys") {
    import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec

    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false").set("spark.sql.codegen.wholeStage", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1").set("spark.sql.shuffle.partitions", "3")
    withCustomSession(conf) { spark =>
      spark.sql("SELECT * FROM VALUES (1, 2, 8, 0), (1, 2, 8, 0), (1, 3, 8, 0), " +
        "(1, 4, 8, 1), (2, NULL, 8, 0), (NULL, 3, 9, 0) t(k,v,x,y)")
        .createOrReplaceTempView("probes")
      spark.sql("SELECT * FROM VALUES (1, 2), (1, 2), (2, NULL) t(k,v)")
        .createOrReplaceTempView("exclusions")
      for (key <- Seq("k", "v", "y")) {
        val original = spark.sql(s"SELECT a.$key, a.x, count(*) n FROM probes a " +
          "LEFT ANTI JOIN exclusions b ON a.v = b.v AND a.k = b.k " +
          s"GROUP BY a.$key, a.x ORDER BY n DESC, a.$key, a.x LIMIT 2")
          .queryExecution.executedPlan
        val result = RapidsPipelinedExchangeUtils.alignAntiJoinGroups(original)
        def exchanges(plan: SparkPlan): Int =
          plan.collect { case s: ShuffleExchangeExec => s }.size
        assert(exchanges(original) == 3, original.treeString)
        assert(exchanges(result) == (if (key == "y") 3 else 2), result.treeString)
        assert(result.output == original.output)
        assert(RapidsPipelinedExchangeUtils.alignAntiJoinGroups(result) == result)
        assert(result.executeCollect().toSeq == original.executeCollect().toSeq)
      }
    }
  }

  test("Compact integral build keys for membership and duplicate-insensitive joins") {
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
      .compactJoinInputs

    val dir = Files.createTempDirectory(tmpRoot, "membership-build")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false").set("spark.sql.codegen.wholeStage", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1").set("spark.sql.shuffle.partitions", "2")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("data").toString
        spark.sql("SELECT * FROM VALUES (1, 2), (1, 2), (1, 3), (2, 0), (3, 2), " +
          "(NULL, 4), (NULL, 4), (0, 5) t(k,v)").coalesce(1).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("membership_data")
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          kind <- Seq("LEFT SEMI", "LEFT ANTI", "INNER", "EXISTS")
          equality <- Seq("=", "<=>")
          predicate <- Seq("", " WHERE v > 0")
          pair <- Seq(false, true)
        } {
          val key = if (equality == "=") "k" else "renamed"
          val columns = if (pair) s"k AS $key, v" else s"k AS $key"
          val build = s"(SELECT $columns FROM membership_data$predicate) b"
          val first = s"a.k $equality b.$key"
          val condition = if (pair) s"$first AND a.v + 1 $equality b.v" else first
          val query = if (kind == "EXISTS") {
            s"SELECT a.v, EXISTS(SELECT /*+ $hint(b) */ 1 FROM $build WHERE $condition) " +
              "FROM membership_data a"
          } else {
            s"SELECT /*+ $hint(b) */ a.v FROM membership_data a $kind JOIN $build ON $condition"
          }
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          assert((result != original) == (kind != "INNER"), original.treeString)
          assert(result.output == original.output)
          assert(compactJoinInputs(result) == result)
          def rows(plan: SparkPlan): Seq[(Int, Boolean)] =
            plan.executeCollect().map(r => (r.getInt(0), kind == "EXISTS" && r.getBoolean(1)))
              .sorted.toSeq
          assert(rows(result) == rows(original))
        }
        // Use a separate build scan so Spark cannot reuse the probe exchange.
        val bounds = dir.resolve("bounds").toString
        spark.sql("SELECT * FROM VALUES (1, 2), (1, 3), (1, NULL), (2, NULL), " +
          "(3, 2), (NULL, 4) t(k,v)").coalesce(1).write.parquet(bounds)
        spark.read.parquet(bounds).createOrReplaceTempView("membership_bounds")
        // A single comparison admits per-key extrema. Conjunctions can require
        // both comparisons to hold on the same row, and must keep all values.
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          kind <- Seq("LEFT SEMI", "LEFT ANTI", "INNER")
          test <- Seq("a.v < b.v", "a.v >= b.v", "b.v <= a.v", "b.v > a.v",
            "a.v <> b.v", "b.v <> a.v", "a.v < b.v AND b.v < a.v + 2")
        } {
          val query = s"SELECT /*+ $hint(b) */ a.v FROM membership_data a " +
            s"$kind JOIN membership_bounds b ON a.k = b.k AND $test"
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          val expected = kind != "INNER" && !test.contains("AND")
          assert((result != original) == expected, original.treeString)
          if (expected && test.contains("<>")) {
            assert(result.collect { case a: HashAggregateExec =>
              a.aggregateExpressions.size
            } == Seq(2), result.treeString)
          }
          assert(result.output == original.output)
          assert(compactJoinInputs(result) == result)
          def values(plan: SparkPlan): Seq[Int] =
            plan.executeCollect().map(_.getInt(0)).sorted.toSeq
          assert(values(result) == values(original))
        }
        // Reduce the payload per key and deduplicate the opposite keys. A count
        // needs every matching row, including duplicates on both sides.
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          side <- Seq("a", "b")
          expr <- Seq(s"min($side.v)", s"max($side.v)", s"bit_or($side.v)",
            s"bit_and($side.v)", s"max($side.v), count(*)")
        } {
          val query = s"SELECT /*+ $hint(b) */ $expr FROM membership_data a " +
            "JOIN membership_data b ON a.k = b.k"
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          val grouped = result.collect {
            case a: HashAggregateExec if a.aggregateExpressions.isEmpty => a.output.size
          }
          if (expr.contains("count")) {
            assert(result == original)
          } else {
            assert(grouped == Seq(1), result.treeString)
            assert(result.collect { case a: HashAggregateExec =>
              a.aggregateExpressions.size
            }.count(_ == 1) == 3, result.treeString)
          }
          assert(result.output == original.output)
          assert(compactJoinInputs(result) == result)
          assert(result.executeCollect().toSet == original.executeCollect().toSet)
        }
        // Each payload can emit a pair of compatible bounds. A bitwise
        // summary and a numeric extreme cannot generally share a payload.
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          (expr, pairs) <- Seq(
            ("min(b.v), max(b.v)", 1),
            ("bit_or(b.v), bit_and(b.v)", 1),
            ("max(a.v), min(a.v), bit_and(b.v), bit_or(b.v)", 2),
            ("min(b.v), bit_or(b.v)", 0),
            ("max(b.v), min(b.v), count(*)", 0))
        } {
          val query = s"SELECT /*+ $hint(b) */ $expr FROM membership_data a " +
            "JOIN membership_bounds b ON a.k = b.k"
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          assert(result.collect {
            case e: org.apache.spark.sql.execution.ExpandExec => e
          }.size == pairs, result.treeString)
          assert(result.output == original.output)
          assert(compactJoinInputs(result) == result)
          assert(result.executeCollect().toSet == original.executeCollect().toSet)
        }
        // Independent summaries can come from different rows. Exercise mixed
        // types, unequal numbers of bounds and a group with only null payloads.
        val wide = dir.resolve("wide").toString
        spark.sql("SELECT * FROM VALUES (1, 2L, 6), (1, 7L, 1), (1, NULL, 4), " +
          "(2, NULL, NULL), (3, 8L, NULL) t(k,x,y)").coalesce(1).write.parquet(wide)
        spark.read.parquet(wide).createOrReplaceTempView("wide_bounds")
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          (expr, expected) <- Seq(
            ("bit_or(b.y), max(b.x)", 2),
            ("min(b.x), max(b.x), bit_and(b.y)", 3),
            ("bit_or(b.y), max(b.x), min(b.x), bit_and(b.y)", 4),
            ("min(b.x), bit_or(b.x), max(b.y)", 0),
            ("min(b.x), max(b.y), count(*)", 0))
        } {
          val query = s"SELECT /*+ $hint(b) */ a.v, $expr FROM membership_data a " +
            "JOIN wide_bounds b ON a.k = b.k GROUP BY a.v"
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          val sizes = result.collect {
            case a: HashAggregateExec if a.groupingExpressions.map(_.name) == Seq("k") =>
              a.aggregateExpressions.size
          }
          assert(sizes == (if (expected == 0) Nil else Seq(expected)), result.treeString)
          assert(result.output == original.output)
          assert(compactJoinInputs(result) == result)
          assert(result.executeCollect().toSet == original.executeCollect().toSet)
        }
        // Opposite-side duplicates must multiply the subtotal. Cover wraparound,
        // all-null groups, and sums that cannot be moved to just one side.
        val totals = dir.resolve("totals").toString
        spark.sql("SELECT * FROM VALUES (1L, 9223372036854775807L, 6L), (1L, 1L, NULL), " +
          "(2L, NULL, 2L), (3L, NULL, NULL), (4L, 5L, 9L), (NULL, 3L, 1L), " +
          "(NULL, 6L, 2L) t(k,x,y)").coalesce(1).write.parquet(totals)
        spark.read.parquet(totals).createOrReplaceTempView("membership_totals")
        val ansi = "spark.sql.ansi.enabled"
        val previous = spark.conf.get(ansi)
        try {
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            (strict, expr, expected) <- Seq(
              (false, "sum(b.x), sum(b.y)", true),
              (false, "sum(b.x * a.v), sum(b.x), sum(a.v * b.y)", true),
              (false, "sum(b.x * b.k), sum(b.k * b.y)", true),
              (false, "sum(b.x * b.k * a.v), sum(2L * b.y)", true),
              (false, "sum(b.x * b.y) FILTER (WHERE b.y > 0L)", true),
              (false, "sum(if(a.v > 1, b.x, 0L)), sum(b.x)", true),
              (false, "sum(case when b.k = 1 then b.x when a.v > 0 then b.y end)", true),
              (false, "sum(if(a.v > 1, b.x, b.x * a.v))", true),
              (false, "sum(if(b.y > a.v, b.x, 0L)), sum(b.x)", true),
              (false, "sum(case when b.y is null then b.x when b.y = 2 then -1L * b.x end)", true),
              (false, "sum(if(b.y > 1, b.x, b.y))", false),
              (false, "sum(if(b.x > 1, b.x, 0L))", false),
              (false, "sum(if(a.v > 1, b.x, 1L))", false),
              (false, "sum(if(a.v > 1, b.x * b.x, 0L))", false),
              (true, "sum(if(a.v > 1, b.y, 0L))", false),
              (false, "sum(b.x * b.k), sum(b.k * b.k)", false),
              (false, "sum(b.x * b.k * b.x)", false),
              (false, "sum(b.x + b.y), sum(b.x - b.y), sum(b.y)", true),
              (false, "sum(b.x * a.v - 2L * b.y + b.x)", true),
              (false, "sum(if(a.v > 0, b.x + b.y, b.x - b.y))", true),
              (false, "sum((b.x - b.y) * (a.v + b.k)), sum(b.x)", true),
              (false, "sum((a.v - 1L) * (b.x + b.y) * b.k)", true),
              (false, "sum(if(a.v > 1, (b.x + b.y) * a.v, b.x))", true),
              (false, "sum(coalesce(b.y, 0L)), sum(b.y)", true),
              (false, "sum(coalesce(b.y, b.x, 0L) * a.v)", true),
              (false, "sum(coalesce(b.x + b.y, b.x - b.y, b.x))", true),
              (false, "sum(if(a.v > 0, coalesce(b.y, b.x), b.x))", true),
              (false, "sum(coalesce(b.x, 1L))", false),
              (false, "sum(coalesce(b.y, a.v))", false),
              (false, "sum(coalesce(b.x * b.y, 0L))", false),
              (false, "sum(coalesce(try_add(b.x, b.y), 0L))", false),
              (true, "sum(coalesce(b.y, 0L))", false),
              (false, "sum(b.x * if(a.v > 0, a.v, 1L))", true),
              (false, "sum((case when b.y > a.v then b.x end) * a.v)", true),
              (false, "sum(if(a.v > 0, if(b.y > 2, b.x, 0L), b.x))", true),
              (false, "sum(if(a.v > 0, b.x, b.y) + b.x)", true),
              (false, "sum(b.x * if(b.x > 1, a.v, 0L))", false),
              (false, "sum(if(a.v > 1, b.x, 1L) * a.v)", false),
              (false, "sum(if(a.v > 1, b.x, b.y) * b.x)", false),
              (false, "sum(b.x * if(a.v > 0, try_add(a.v, 1L), 0L))", false),
              (true, "sum(if(a.v > 0, b.y, 0L) * a.v)", false),
              (false, "sum((b.x + b.y) * (b.x - b.y))", false),
              (false, "sum((b.x + 1L) * a.v)", false),
              (false, "sum(b.x * try_subtract(a.v, 1L))", false),
              (true, "sum(b.y * (a.v - 1L))", false),
              (false, "sum(b.x + b.y * b.x)", false),
              (false, "sum(b.x - a.v)", false),
              (false, "sum(b.x + 1L)", false),
              (false, "sum(try_add(b.x, b.y))", false),
              (false, "sum(b.y * a.v - b.y)", true),
              (true, "sum(b.y * a.v - b.y)", false),
              (false, "sum(b.x * b.y)", false),
              (false, "sum(b.x * b.x)", false),
              (false, "sum(try_multiply(b.x, a.v))", false),
              (true, "sum(b.y * a.v)", false),
              (false, "sum(b.x), max(b.y)", true),
              (false, "min(b.y), sum(b.x), max(a.v)", true),
              (false, "bit_and(b.x), sum(b.y)", true),
              (false, "sum(b.x), min(b.x)", false),
              (false, "sum(b.x), min(b.y), max(b.y)", true),
              (false, "bit_or(b.x), sum(b.y), bit_and(b.x)", true),
              (false, "min(b.y), max(b.y), sum(b.x), max(a.v)", true),
              (false, "sum(b.x), min(b.y), max(b.y), sum(a.v)", false),
              (true, "sum(b.y), min(b.x), max(b.x)", false),
              (false, "max(b.y), sum(b.k)", false),
              (true, "min(b.x), sum(b.y)", false),
              (false, "sum(b.x), sum(b.k)", false),
              (false, "sum(b.x), sum(a.v)", false),
              (false, "try_sum(b.x)", false),
              (true, "sum(b.y)", false))
          } {
            spark.conf.set(ansi, strict)
            val query = s"SELECT /*+ $hint(b) */ a.v, $expr " +
              "FROM (SELECT CAST(k AS BIGINT) k, CAST(v AS BIGINT) v FROM membership_data) a " +
              "JOIN membership_totals b ON a.k = b.k GROUP BY a.v"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            assert((result != original) == expected, result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
          // Preserve unmatched rows on either side, including repeated null keys.
          // A residual comparison splits the matches for a key. Retain y for
          // the comparison, but never replace a compared x with its subtotal.
          spark.conf.set(ansi, false)
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            kind <- Seq("LEFT", "RIGHT", "FULL")
            (residual, expected) <- Seq(
              ("", true),
              (" AND b.y > a.v", true),
              (" AND b.y > a.v AND b.y >= a.k", true),
              (" AND b.x > a.v", false),
              (" AND b.y + 1L > a.v", false))
            extra <- if (residual.isEmpty) Seq("",
              ", sum(if(b.y IS NULL, b.x, 0L)), sum(case when b.y > a.v then b.x end)")
              else Seq("")
          } {
            val query = s"SELECT /*+ $hint(b) */ a.v, sum(b.x), min(b.y), max(b.y), " +
              s"sum(if(a.v IS NULL, b.x, 0L)), sum(case when a.v > 1 then b.x end)$extra " +
              "FROM (SELECT CAST(k AS BIGINT) k, CAST(v AS BIGINT) v FROM membership_data) a " +
              s"$kind OUTER JOIN membership_totals b " +
              s"ON a.k = b.k$residual GROUP BY a.v"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            assert((result != original) == expected, result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
          // Both sides have duplicate and null keys. Factor each product into
          // two independent subtotals, including groups that overflow BIGINT.
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            kind <- Seq("INNER", "FULL OUTER")
          } {
            val query = s"SELECT /*+ $hint(b) */ a.y, sum(a.x * b.x), " +
              "sum(a.y * a.x * b.x * b.k), " +
              "sum(b.y * a.x) FILTER (WHERE a.y IS NOT NULL) " +
              s"FROM membership_totals a $kind JOIN " +
              "(SELECT * FROM membership_totals WHERE y IS NOT NULL) b ON a.k <=> b.k " +
              "GROUP BY a.y"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            assert(result.collect { case a: HashAggregateExec => a }.size ==
              original.collect { case a: HashAggregateExec => a }.size + 2, result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
          // Keep FILTER operands even if they are neither join nor grouping keys.
          // A subtotal cannot replace the value tested by its own filter.
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            (predicate, expected) <- Seq(
              ("b.y > 1", true),
              ("b.y > a.v", true),
              ("a.v IS NULL", true),
              ("b.x > 1", false))
          } {
            val query = s"SELECT /*+ $hint(b) */ a.k, sum(b.x) FILTER (WHERE $predicate), " +
              "sum(b.x) FILTER (WHERE a.v IS NULL), min(b.y) FILTER (WHERE a.v > 1), " +
              "min(b.y) FILTER (WHERE a.v IS NULL), max(b.y) FILTER (WHERE a.v IS NOT NULL) " +
              "FROM " +
              "(SELECT CAST(k AS BIGINT) k, CAST(v AS BIGINT) v FROM membership_data) a " +
              "FULL OUTER JOIN membership_totals b ON a.k = b.k GROUP BY a.k"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            assert((result != original) == expected, result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
          // Spark expands <=> into two shuffle expressions. Group the original
          // key once, keeping null separate from the default value of zero.
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            condition <- Seq("a.k <=> b.k", "a.k <=> b.k AND a.y = b.y")
          } {
            val query = s"SELECT /*+ $hint(b) */ a.y, sum(b.x) FROM " +
              "(SELECT * FROM VALUES (NULL, 1L), (NULL, 1L), (0L, 2L), (1L, 6L) t(k,y)) a " +
              s"FULL OUTER JOIN membership_totals b ON $condition GROUP BY a.y"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            val groups = result.collect {
              case a: HashAggregateExec if a.groupingExpressions.exists(_.name == "k") =>
                a.groupingExpressions.map(_.name)
            }
            val expected = if (condition.contains("AND")) Seq("k", "y") else Seq("k")
            assert(groups == Seq(expected), result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
          // A join key alone cannot distinguish the final groups. Keep y even
          // when it is also part of a composite key, and never subtotal SUM(y).
          for {
            hint <- Seq("MERGE", "SHUFFLE_HASH")
            condition <- Seq("", " AND a.v = b.y")
            total <- Seq("sum(b.x)", "sum(b.y), max(b.x)")
          } {
            val query = s"SELECT /*+ $hint(b) */ a.v, b.y, $total " +
              "FROM (SELECT CAST(k AS BIGINT) k, CAST(v AS BIGINT) v FROM membership_data) a " +
              s"FULL OUTER JOIN membership_totals b ON a.k = b.k$condition GROUP BY a.v, b.y"
            val original = spark.sql(query).queryExecution.executedPlan
            val result = compactJoinInputs(original)
            val groups = result.collect {
              case a: HashAggregateExec if a.groupingExpressions.exists(_.name == "k") =>
                a.groupingExpressions.map(_.name)
            }
            assert(groups == (if (total == "sum(b.x)") Seq(Seq("k", "y")) else Nil),
              result.treeString)
            assert(result.output == original.output)
            assert(compactJoinInputs(result) == result)
            assert(result.executeCollect().toSet == original.executeCollect().toSet)
          }
        } finally {
          spark.conf.set(ansi, previous)
        }
        // Grouping on the sorted join key can avoid partial aggregation.
        // A single sort aggregate has no partial hash stage to rewrite.
        val sorted = spark.sql("SELECT /*+ MERGE(b) */ a.k, min(b.v), max(b.v) " +
          "FROM membership_data a JOIN membership_bounds b ON a.k = b.k GROUP BY a.k")
          .queryExecution.executedPlan
        assert(sorted.exists(_.nodeName == "SortAggregate"), sorted.treeString)
        assert(compactJoinInputs(sorted) == sorted)
        // Keep null-only groups and combine groups spanning multiple join keys.
        // When the payload itself is a grouping key, every distinct value matters.
        for {
          hint <- Seq("MERGE", "SHUFFLE_HASH")
          group <- Seq("a.v", "b.v")
        } {
          val query = s"SELECT /*+ $hint(b) */ $group, max(b.v) FROM membership_data a " +
            s"JOIN membership_bounds b ON a.k = b.k GROUP BY $group"
          val original = spark.sql(query).queryExecution.executedPlan
          val result = compactJoinInputs(original)
          // The opposite input can still be deduplicated when it is key-only.
          def reductions(plan: SparkPlan): Int = plan.collect {
            case a: HashAggregateExec if a.aggregateExpressions.nonEmpty => a
          }.size
          val added = if (group == "a.v") 1 else 0
          assert(reductions(result) == reductions(original) + added, result.treeString)
          assert(result.output == original.output)
          assert(result.executeCollect().toSet == original.executeCollect().toSet)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Use regular shuffle for large scans without selective predicates") {
    import org.apache.spark.sql.catalyst.expressions.aggregate.Complete
    import org.apache.spark.sql.execution.aggregate.HashAggregateExec
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.largeScanSource

    val dir = Files.createTempDirectory(tmpRoot, "scan-shuffle")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("labels").toString
        spark.sql("SELECT * FROM VALUES (1, 'abc'), (2, 'xyz') t(k, label)").write.parquet(path)
        val input = spark.read.parquet(path)
        val scan = input.queryExecution.sparkPlan
        assert(largeScanSource(scan, 1L))
        assert(!largeScanSource(scan, Long.MaxValue))
        val agg = input.groupBy("k").count().queryExecution.sparkPlan.collectFirst {
          case a: HashAggregateExec => a
        }.get
        val local = agg.copy(child = scan, requiredChildDistributionExpressions = None,
          aggregateExpressions = agg.aggregateExpressions.map(_.copy(mode = Complete)))
        assert(largeScanSource(local, 1L))
        assert(!largeScanSource(agg, 1L))
        assert(largeScanSource(input.filter("k IS NOT NULL").queryExecution.sparkPlan, 1L))
        assert(!largeScanSource(input.filter("k > 1").queryExecution.sparkPlan, 1L))
        assert(!largeScanSource(input.selectExpr("upper(label)").queryExecution.sparkPlan, 1L))
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Shuffle only filtered groups for disjoint non-null Parquet keys") {
    import org.apache.spark.sql.execution.exchange.DisjointParquetAggregation

    val dir = Files.createTempDirectory(tmpRoot, "disjoint-groups")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false").set("spark.sql.codegen.wholeStage", "false")
    try {
      withCustomSession(conf) { spark =>
        val path = dir.resolve("data").toString
        def append(values: String): Unit = {
          spark.sql("SELECT * FROM VALUES " + values + " t(k,v)")
            .coalesce(1).write.mode("append").parquet(path)
        }
        def check(rewrite: Boolean, select: String = "k, max(v) AS m"): Unit = {
          spark.read.parquet(path).createOrReplaceTempView("groups_input")
          val original = spark.sql(s"SELECT $select FROM groups_input GROUP BY k " +
            "HAVING max(v) > 2").queryExecution.executedPlan
          val result = DisjointParquetAggregation(original)
          assert((result != original) == rewrite, result.treeString)
          assert(result.output == original.output)
          assert(DisjointParquetAggregation(result) == result)
          assert(result.executeCollect().toList.sortBy(_.getInt(0)) ==
            original.executeCollect().toList.sortBy(_.getInt(0)))
        }
        append("(1, 1), (1, 5), (2, 2)")
        append("(3, 3), (4, 4)")
        check(rewrite = true)
        check(rewrite = true, select = "k")
        append("(4, 8), (5, 9)")
        check(rewrite = false)
        spark.sql("SELECT * FROM VALUES (1, 3), (NULL, 4) t(k,v)")
          .coalesce(1).write.mode("overwrite").parquet(path)
        append("(2, 3), (3, 4)")
        check(rewrite = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Parquet tuple membership requires every matching key in a positive filter") {
    val dir = Files.createTempDirectory(tmpRoot, "tuple-membership")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        spark.conf.set("spark.cudf.sql.enabled", "false")
        val path = dir.resolve("input").toString
        spark.sql("SELECT * FROM VALUES (1,2,0), (1,2,1), (2,1,0), (3,2,0), " +
          "(NULL,2,1), (1,NULL,1) t(k,v,w)").write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView("items")
        val cases = Seq(
          "(k,v) IN (SELECT k,v FROM items WHERE k >= 1 AND v = 2)" -> true,
          "(v,k) IN (SELECT v,k FROM items WHERE k = 1)" -> true,
          "k IN (SELECT k FROM items WHERE k > 1)" -> true,
          "w = 1 AND (k,v) IN (SELECT k,v FROM items WHERE k >= 1 AND w = 1)" -> true,
          "k IN (SELECT k FROM items WHERE w = 0) AND w = 0" -> true,
          "w = 0 AND (k,v) IN (SELECT k,v FROM items WHERE w = 1)" -> false,
          "(w = 1 OR k = 1) AND k IN (SELECT k FROM items WHERE w = 1)" -> false,
          "(k,v) IN (SELECT v,k FROM items WHERE k = 1)" -> false,
          "(k,v) IN (SELECT k,v FROM items WHERE w = 1)" -> false,
          "(k,v) NOT IN (SELECT k,v FROM items WHERE k = 1)" -> false,
          "EXISTS (SELECT 1 FROM items i WHERE items.k = i.k AND i.k > 1)" -> true,
          ("w = 1 AND EXISTS (SELECT 1 FROM items i WHERE i.v = items.v " +
            "AND items.k = i.k AND i.k >= 1 AND i.w = 1)") -> true,
          "EXISTS (SELECT 1 FROM items i WHERE i.k = items.k AND i.w = 1)" -> false,
          "EXISTS (SELECT 1 FROM items i WHERE i.k = items.v AND i.k > 1)" -> false,
          ("EXISTS (SELECT 1 FROM items i WHERE i.k = items.k " +
            "AND i.v > items.v AND i.k >= 1)") -> false,
          "NOT EXISTS (SELECT 1 FROM items i WHERE i.k = items.k AND i.k > 1)" -> false)
        cases.foreach { case (predicate, local) =>
          val sql = s"SELECT * FROM items WHERE $predicate"
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val expected = spark.sql(sql).collect().toList.sortBy(_.toString)
          spark.conf.set("spark.cudf.sql.enabled", "true")
          val result = spark.sql(sql)
          val plan = result.queryExecution.optimizedPlan
          assert(plan.collect { case j: Join => j }.isEmpty == local, plan)
          assert(result.collect().toList.sortBy(_.toString) == expected, predicate)
          assert(collect(result.queryExecution.executedPlan) {
            case s: GpuFileSourceScanExec => s
          }.nonEmpty)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Conjunctive exclusions share one anti join only on a common probe key") {
    import org.apache.spark.sql.catalyst.plans.LeftAnti
    import org.apache.spark.sql.execution.datasources.LogicalRelation

    val dir = Files.createTempDirectory(tmpRoot, "exclusions")
    try {
      withCustomSession(baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")) {
        spark =>
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val path = dir.resolve("input").toString
          spark.sql("SELECT * FROM VALUES (1,1), (1,2), (2,1), (3,2), (4,NULL), " +
            "(5,3), (5,3), (NULL,1), (NULL,2) t(k,v)").write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView("items")
          val first = "NOT EXISTS (SELECT 1 FROM items a WHERE a.k = p.k AND a.v = 1)"
          val second = "NOT EXISTS (SELECT 1 FROM items b WHERE p.k = b.k AND b.v = 2)"
          val pair = "NOT EXISTS (SELECT 1 FROM items a WHERE a.k = p.k AND a.v = p.v " +
            "AND a.v = 1)"
          val reversed = "NOT EXISTS (SELECT 1 FROM items b WHERE p.v = b.v AND p.k = b.k " +
            "AND b.v = 2)"
          val cases = Seq(
            (s"$pair AND $reversed", 1, 2),
            (s"$pair AND $second", 2, 3),
            (s"$pair AND " + reversed.replace("p.v = b.v", "p.v > b.v"), 2, 3),
            (s"$first AND p.v IS NOT NULL AND $second", 1, 2),
            (s"$first AND $second AND " +
              "NOT EXISTS (SELECT 1 FROM items c WHERE c.k = p.k AND c.v > 5)", 1, 2),
            (s"$first AND " + second.replace("b.k", "b.v"), 1, 3),
            (s"$first AND " + second.replace("p.k", "p.v"), 2, 3),
            (s"$first AND " + second.replace("b.v = 2", "b.v > p.v"), 2, 3),
            (s"$first AND p.k NOT IN (SELECT k FROM items WHERE v = 2)", 2, 3))
          cases.foreach { case (predicate, joins, scans) =>
            val sql = s"SELECT * FROM items p WHERE $predicate"
            spark.conf.set("spark.cudf.sql.enabled", "false")
            val expected = spark.sql(sql).collect().toList.sortBy(_.toString)
            spark.conf.set("spark.cudf.sql.enabled", "true")
            val result = spark.sql(sql)
            val plan = result.queryExecution.optimizedPlan
            assert(plan.collect { case j: Join if j.joinType == LeftAnti => j }.size == joins,
              plan)
            assert(plan.collect { case r: LogicalRelation => r }.size == scans, plan)
            assert(result.collect().toList.sortBy(_.toString) == expected, predicate)
            assert(collect(result.queryExecution.executedPlan) {
              case s: GpuFileSourceScanExec => s
            }.nonEmpty)
          }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Conjunctive membership on grouping keys needs only one scan") {
    import org.apache.spark.sql.execution.datasources.LogicalRelation

    val dir = Files.createTempDirectory(tmpRoot, "membership-intersection")
    try {
      withCustomSession(baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")) {
        spark =>
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val path = dir.resolve("input").toString
          spark.sql("SELECT * FROM VALUES (1,2,0), (1,2,0), (1,2,2), (2,1,1), (3,1,0), " +
            "(3,2,2), (3,1,NULL), (NULL,2,1), (4,NULL,1) t(k,v,w)").write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView("items")
          val first = "(k,v) IN (SELECT k,v FROM items WHERE w <= 1)"
          val second = "(v,k) IN (SELECT v,k FROM items WHERE w >= 1)"
          val third = "(k,v) IN (SELECT k,v FROM items WHERE w >= 0)"
          val present = "EXISTS (SELECT 1 FROM items a WHERE a.v = p.v AND p.k = a.k AND a.w >= 1)"
          val absent = "NOT EXISTS (SELECT 1 FROM items b WHERE b.k = p.k AND p.v = b.v " +
            "AND b.w = 2)"
          val cases = Seq(
            // The two positive tests can be witnessed by different rows.
            Seq(s"(($first AND $second) OR $absent)") -> true,
            Seq(s"(($first AND $second) OR $absent)", "w = 0") -> true,
            Seq(s"(($first AND $absent) OR ($second AND NOT $present))") -> true,
            Seq(s"(($first AND $second) OR ($absent AND NOT $present))") -> true,
            Seq(s"(($first AND ($second OR $absent)) OR $present)") -> true,
            Seq(s"(($first AND w = 2) OR $absent)") -> false,
            Seq(s"(($first AND NOT ($second)) OR $present)") -> false,
            Seq(s"(($first AND $second) OR k IN (SELECT k FROM items WHERE w = 2))") -> false,
            Seq(s"($first OR $present)", absent) -> true,
            Seq(s"($first OR $second OR $third)", "w = 2") -> true,
            Seq(s"($first OR $second)", s"($third OR $present)") -> true,
            Seq(s"($first OR $absent)") -> true,
            Seq(s"($first OR $absent)", "w IS NULL") -> true,
            Seq(s"($first OR $second OR $absent)", present) -> true,
            Seq(s"($absent OR NOT $present)", s"($second OR $absent)") -> true,
            Seq(s"($absent OR $first)", s"($second OR NOT $present)", "w = 0") -> true,
            Seq(s"($absent OR NOT ($first))") -> false,
            Seq(s"($absent OR w = 2)") -> false,
            Seq(s"($first OR w = 2)") -> false,
            Seq(s"($first OR k IN (SELECT k FROM items WHERE w = 2))") -> false,
            Seq(present) -> true,
            Seq(absent) -> true,
            Seq(absent, present) -> true,
            Seq(absent, first, present) -> true,
            Seq(first, absent, second) -> true,
            Seq(absent, "NOT " + present) -> true,
            Seq(first, present.replace("a.v = p.v", "a.v = p.k")) -> false,
            Seq(first, absent.replace("p.v = b.v AND ", "")) -> false,
            Seq(first, absent.replace("b.w = 2", "b.w > p.w")) -> false,
            Seq(first, present.replace("p.k = a.k", "p.k <=> a.k")) -> false,
            Seq(first, second, third) -> true,
            Seq(first, second, third.replace(">= 0", "> 2")) -> true,
            Seq(first, second) -> true,
            Seq(first) -> true,
            Seq(first, second, "w IS NOT NULL") -> true,
            Seq(first, second, "w = 0") -> true,
            Seq(present, "w >= 0", "w < 2") -> true,
            Seq(absent, "w = 1") -> true,
            Seq(absent, "w IS NULL") -> true,
            Seq(first, present, "w > 2") -> true,
            Seq(first, second, "k IN (SELECT k FROM items WHERE w >= 0)") -> false,
            Seq(first, second.replace("SELECT v,k", "SELECT k,v"), third) -> false,
            Seq(first, second, third.replace(" IN ", " NOT IN ")) -> false)
          def check(
              terms: Seq[String],
              measures: String,
              shared: Boolean,
              groupBy: String = "k,v",
              projectKeys: Boolean = true): Unit = {
            val keys = if (groupBy.isEmpty || !projectKeys) "" else groupBy + ","
            val grouping = if (groupBy.isEmpty) "" else " GROUP BY " + groupBy
            val sql = s"SELECT $keys$measures FROM items p WHERE " +
              terms.mkString(" AND ") + grouping
            spark.conf.set("spark.cudf.sql.enabled", "false")
            val expected = spark.sql(sql).collect().toList.sortBy(_.toString)
            spark.conf.set("spark.cudf.sql.enabled", "true")
            val result = spark.sql(sql)
            val plan = result.queryExecution.optimizedPlan
            val scans = plan.collect { case r: LogicalRelation => r }
            assert((scans.size == 1) == shared, plan)
            if (shared) {
              assert(plan.collect { case j: Join => j }.isEmpty, plan)
            }
            assert(result.collect().toList.sortBy(_.toString) == expected, sql)
            assert(collect(result.queryExecution.executedPlan) {
              case s: GpuFileSourceScanExec => s
            }.nonEmpty)
          }
          cases.foreach { case (terms, shared) =>
            check(terms, "count(*),min(w),max(w)", shared)
          }
          val filtered = "count(*) FILTER (WHERE w = 0), min(w) FILTER (WHERE w > 0), " +
            "max(w) FILTER (WHERE w IS NULL), count(w)"
          check(Seq(first, second), filtered, shared = true)
          // The row with w = 2 witnesses the second lookup but fails the probe.
          check(Seq(first, second, "w = 0"), filtered, shared = true)
          // Even when all measures reject the row, the group must survive.
          check(Seq(absent, "w = 1"), "count(*) FILTER (WHERE w = 0)", shared = true)
          val totals = "count(*),count(w),min(w),max(w)"
          check(Seq(first, second), totals, shared = true, groupBy = "")
          check(Seq(first, second, "w = 0"), filtered, shared = true, groupBy = "")
          check(Seq(s"(($first AND $second) OR $absent)"), totals, shared = true,
            groupBy = "")
          // No probe survives. Global COUNT returns zero and extrema return NULL.
          check(Seq(first, second, "w > 100"), totals, shared = true, groupBy = "")
          check(Seq(first), totals, shared = false, groupBy = "")
          check(Seq(first, second), "count(distinct w)", shared = false, groupBy = "")
          check(Seq(first, second), "sum(w)", shared = false, groupBy = "")
          // Rows with k = 3 witness different tests on different
          // tuples. Neither tuple qualifies for the conjunction.
          check(Seq(first, second), totals, shared = true, groupBy = "k")
          check(Seq(first, third), filtered, shared = true, groupBy = "v")
          check(Seq(absent, "NOT " + present), totals, shared = true,
            groupBy = "k", projectKeys = false)
          check(Seq(s"(($first AND $second) OR $absent)", "w = 0"), filtered,
            shared = true, groupBy = "k")
          // Within k, each eligible (k,v) contributes at most one distinct v.
          val distinct = "count(distinct v),count(*),max(w)"
          check(Seq(first, second), distinct, shared = true, groupBy = "k")
          check(Seq(absent, "NOT " + present), distinct, shared = true, groupBy = "k")
          check(Seq(first, third, "w = 0"), "count(distinct v) FILTER (WHERE w > 0)",
            shared = true, groupBy = "k", projectKeys = false)
          check(Seq(first, third), "count(distinct v) FILTER (WHERE w > 0)",
            shared = true, groupBy = "k")
          check(Seq(first, third), "count(distinct v) FILTER (WHERE w DIV (w + 1) = 0)",
            shared = false, groupBy = "k")
          check(Seq(first, third), "count(distinct k,v)", shared = true, groupBy = "")
          check(Seq(absent, "NOT " + present), "count(distinct k,v)", shared = true,
            groupBy = "")
          check(Seq(first, third, "w > 100"), "count(distinct k,v)", shared = true,
            groupBy = "")
          // The same v can occur under several k values in a global count.
          check(Seq(first, third), distinct, shared = false, groupBy = "")
          check(Seq(first, third), "count(distinct k)", shared = false, groupBy = "k")
          check(Seq(first, second), totals, shared = false, groupBy = "w")
          check(Seq(first, second), "count(distinct w)", shared = false, groupBy = "k")
          check(Seq(first, second), "count(*) FILTER (WHERE w DIV (w + 1) = 0)",
            shared = false)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Disjunctive membership uses one semi join for EXISTS or IN on a common key") {
    import org.apache.spark.sql.execution.datasources.LogicalRelation

    val dir = Files.createTempDirectory(tmpRoot, "membership-union")
    try {
      withCustomSession(baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")) {
        spark =>
          spark.conf.set("spark.cudf.sql.enabled", "false")
          val path = dir.resolve("input").toString
          spark.sql("SELECT * FROM VALUES (1,1,1), (1,1,0), (1,2,0), (2,1,2), (3,2,0), " +
            "(4,NULL,1), (5,3,2), (NULL,1,1), (NULL,2,2) t(k,v,w)").write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView("items")
          Seq("p.k", "p.v").foreach { key =>
            val exists = s"""EXISTS (SELECT 1 FROM items a WHERE a.k = p.k AND a.v = 1)
              |OR EXISTS (SELECT 1 FROM items b WHERE $key = b.k AND b.v = 2)""".stripMargin
            val chain = exists +
              " OR EXISTS (SELECT 1 FROM items c WHERE c.k = p.k AND c.v >= 2)"
            val mixed = exists.replace("b.k", "b.v")
            val lists = s"""p.k IN (SELECT k FROM items WHERE v = 1)
              |OR p.k IN (SELECT k FROM items WHERE v = 2)
              |OR $key IN (SELECT k FROM items WHERE v = 3)""".stripMargin
            val self = s"""p.k IN (SELECT k FROM items WHERE k BETWEEN 1 AND 2)
              |OR $key IN (SELECT k FROM items WHERE k >= 2 AND k < 4)""".stripMargin
            val other = s"""p.k IN (SELECT v FROM items WHERE v = 1)
              |OR $key IN (SELECT v FROM items WHERE v = 3)""".stripMargin
            val pair = s"""EXISTS (SELECT 1 FROM items a
              |WHERE a.k = p.k AND a.v = p.v AND a.v = 1)
              |OR EXISTS (SELECT 1 FROM items b
              |WHERE p.v = b.v AND $key = b.k AND b.v >= 2)""".stripMargin
            val swapped = pair.replace("p.v = b.v AND " + key + " = b.k",
              "p.v = b.k AND " + key + " = b.v")
            val tuples = s"""(p.k,p.v) IN (SELECT k,v FROM items WHERE v = 1)
              |OR (p.v,$key) IN (SELECT v,k FROM items WHERE v >= 2)""".stripMargin
            val reversed = tuples.replace("SELECT v,k", "SELECT k,v")
            val filtered = tuples.replace("WHERE v", "WHERE w")
            val combined = s"""EXISTS (SELECT 1 FROM items a
              |WHERE a.v = p.v AND a.k = p.k AND a.w = 1)
              |OR (p.v,$key) IN (SELECT v,k FROM items WHERE w >= 1)""".stripMargin
            val different = combined.replace("SELECT v,k", "SELECT k,v")
            val localPair = combined.replace("a.w", "a.v").replace("WHERE w", "WHERE v")
            val predicates = Seq(exists, chain, mixed, lists, self, other, pair, swapped,
              tuples, reversed, filtered, combined, different, localPair)
            predicates.foreach { predicate =>
              val sql = s"SELECT p.k, p.v FROM items p WHERE $predicate"
              spark.conf.set("spark.cudf.sql.enabled", "false")
              val expected = spark.sql(sql).collect().toList.sortBy(_.toString)
              spark.conf.set("spark.cudf.sql.enabled", "true")
              val result = spark.sql(sql)
              val plan = result.queryExecution.optimizedPlan
              val semi = plan.collect { case j: Join if j.joinType == LeftSemi => j }
              val sameProbe = key == "p.k"
              val local = sameProbe && Seq(self, tuples, localPair).contains(predicate)
              assert(semi.size == (if (sameProbe && !local) 1 else 0), plan)
              if (local) {
                assert(plan.collect { case j: Join => j }.isEmpty, plan)
              } else if (sameProbe) {
                val scans = plan.collect { case r: LogicalRelation => r }
                val differentKeys = Seq(mixed, swapped, reversed, different).contains(predicate)
                assert(scans.size == (if (differentKeys) 3 else 2), plan)
              }
              assert(result.collect().toList.sortBy(_.toString) == expected)
              assert(collect(result.queryExecution.executedPlan) {
                case s: GpuFileSourceScanExec => s
              }.nonEmpty)
            }
          }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Shared broadcast membership filters the lookup once under AQE") {
    val dir = Files.createTempDirectory(tmpRoot, "shared-membership")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1m")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def input(name: String, sql: String): Unit = {
          val path = dir.resolve(name).toString
          spark.sql(sql).coalesce(1).write.parquet(path)
          spark.read.parquet(path).createOrReplaceTempView(name)
        }
        input("facts", "SELECT * FROM VALUES (1,5), (1,0), (2,4), (3,7), (NULL,9) t(k,v)")
        input("dim", "SELECT * FROM VALUES (1), (1), (2), (3), (NULL) t(d)")
        // Sparse keys prevent replacement of the semi joins by exact scan bounds.
        input("keys", "SELECT cast(id as int) x FROM range(1, 150, 2) UNION ALL " +
          "SELECT NULL UNION ALL SELECT 1")
        input("other", "SELECT cast(id as int) x FROM range(1, 150, 2) UNION ALL SELECT 2")
        Seq("keys", "other").foreach { list =>
          val sql = s"""SELECT /*+ BROADCAST(b) */ a.k, a.v, b.d
            |FROM (SELECT * FROM facts LEFT SEMI JOIN keys ON k = x WHERE v > 0) a
            |JOIN (SELECT * FROM dim LEFT SEMI JOIN $list ON d = x) b ON a.k = b.d
            |""".stripMargin
          spark.conf.set("spark.rapids.sql.enabled", "false")
          val expected = spark.sql(sql).collect().toList.sortBy(_.toString)
          assert(expected == List(Row(1, 5, 1), Row(1, 5, 1), Row(3, 7, 3)))
          spark.conf.set("spark.rapids.sql.enabled", "true")
          val df = spark.sql(sql)
          assert(df.collect().toList.sortBy(_.toString) == expected)
          val plan = df.queryExecution.executedPlan
          val probes = collect(plan) {
            case j: GpuBroadcastHashJoinExecBase if j.joinType == LeftSemi => j
          }
          assert(probes.size == (if (list == "keys") 1 else 2), plan)
        }
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Redundant membership tests only the smaller side of an inner equality") {
    val dir = Files.createTempDirectory(tmpRoot, "membership")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def relation(name: String, sql: String): LogicalPlan = {
          val path = dir.resolve(name).toString
          spark.sql(sql).coalesce(1).write.parquet(path)
          spark.read.parquet(path).queryExecution.analyzed
        }
        val fact = relation("fact", "SELECT id k, id + 1 v FROM range(1000)")
        val dim = relation("dim", "SELECT * FROM VALUES (1L), (1L), (2L), (NULL) t(k)")
        val keys = relation("keys", "SELECT * FROM VALUES (1L), (3L), (NULL) t(k)")
        val query = ListQuery(keys, numCols = 1)
        def filtered(p: LogicalPlan, q: ListQuery): Project = {
          val k = p.output.head
          Project(p.output, Filter(And(InSubquery(Seq(k), q), IsNotNull(k)), p))
        }
        val left = filtered(fact, query)
        val right = filtered(dim, query)
        val key = fact.output.head
        val other = dim.output.head
        val join = Join(left, right, Inner, Some(EqualTo(key, other)), JoinHint.NONE)
        def rewrite(p: LogicalPlan): LogicalPlan =
          RapidsPipelinedExchangeUtils.pruneRedundantMembership(p)

        assert(left.stats.sizeInBytes > right.stats.sizeInBytes)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", right.stats.sizeInBytes.toLong)
        val probe = Project(fact.output, Filter(IsNotNull(key), fact))
        val expected = join.copy(left = probe)
        assert(rewrite(join) == expected)
        assert(rewrite(expected) == expected)
        assert(rewrite(join.copy(left = right, right = left)) ==
          join.copy(left = right, right = probe))
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        Seq(join, expected).foreach { plan =>
          val rows = org.apache.spark.sql.classic.Dataset.ofRows(session, plan).collect()
          assert(rows.toList == List.fill(2)(Row(1L, 2L, 1L)))
        }

        val limited = query.copy(plan = LocalLimit(Literal(1), keys))
        Seq(join.copy(joinType = LeftOuter),
            join.copy(condition = Some(EqualNullSafe(key, other))),
            join.copy(condition = Some(EqualTo(fact.output.last, other))),
            join.copy(right = filtered(dim, query.copy(plan = dim))),
            join.copy(left = filtered(fact, limited), right = filtered(dim, limited))).foreach {
          plan => assert(rewrite(plan) == plan)
        }
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", -1L)
        assert(rewrite(join) == join)
      }
    } finally {
      Utils.deleteRecursively(dir.toFile)
    }
  }

  test("Defer string lookup across a grouped join without losing duplicate matches") {
    val dir = Files.createTempDirectory(tmpRoot, "deferred-lookup")
    val conf = baseGpuConf("local[2]").set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.enabled", "false")
    try {
      withCustomSession(conf) { spark =>
        def relation(name: String, values: String): LogicalPlan = {
          val path = dir.resolve(name).toString
          spark.sql("SELECT * FROM VALUES " + values).write.parquet(path)
          spark.read.parquet(path).queryExecution.analyzed
        }
        val dim = relation("labels", "(1, 'a'), (1, 'a'), (2, 'b'), (NULL, 'c') t(id, label)")
        val map = relation("mapping", "(1, 4), (2, 5), (3, 4), (1, NULL) t(fk, k)")
        val facts = relation("facts", "(4, 6), (4, 2), (5, 1), (NULL, 8) t(k, v)")
        val key = facts.output.head
        val value = Alias(Sum(facts.output.last).toAggregateExpression(), "total")()
        val grouped = Aggregate(Seq(key), Seq(key, value), facts)
        val having = Filter(GreaterThan(value.toAttribute, Literal(5L)), grouped)
        val measures = Project(Seq(Alias(key, "id")(), Alias(value.toAttribute, "v")()), having)
        val sub = ListQuery(Project(Seq(key), having), numCols = 1)
        val k = map.output.last
        val left = Project(dim.output, Filter(IsNotNull(dim.output.head), dim))
        def mapping(query: ListQuery): Project = Project(map.output,
          Filter(And(InSubquery(Seq(k), query), IsNotNull(k)), map))
        val lookup = Join(left, mapping(sub), Inner,
          Some(EqualTo(dim.output.head, map.output.head)), JoinHint.NONE)
        val input = Project(Seq(dim.output.last, k), lookup)
        val original = Join(input, measures, Inner,
          Some(EqualTo(k, measures.output.head)), JoinHint.NONE)
        val result = RapidsPipelinedExchangeUtils.deferWideLookup(original)
        assert(result.output == original.output && result != original)
        assert(result.subqueriesAll.isEmpty)
        assert(RapidsPipelinedExchangeUtils.deferWideLookup(result) == result)
        val session = spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession]
        Seq(original, result).foreach { plan =>
          val df = org.apache.spark.sql.classic.Dataset.ofRows(session, plan)
          assert(df.collect().toList == List.fill(2)(Row("a", 4, 4, 8L)))
        }
        val other = sub.copy(plan = Project(Seq(key), grouped))
        val different = original.copy(
          left = input.copy(child = lookup.copy(right = mapping(other))))
        assert(RapidsPipelinedExchangeUtils.deferWideLookup(different).subqueriesAll.nonEmpty)
        val outer = original.copy(joinType = LeftOuter)
        assert(RapidsPipelinedExchangeUtils.deferWideLookup(outer) == outer)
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
      // Use `local[16]` with 4 partitions (`3 * 4 = 12 < 16`) so 3 chained consumer stages
      // co-execute concurrently, and also verify tight-slot `local[8]` auto-demotes safely.
      val conf = baseGpuConf("local[16]")
        .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
        .set("spark.shuffle.manager.incremental",
          "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
        .set("spark.rapids.shuffle.mode", "UCX")
        .set("spark.rapids.sql.batchSizeBytes", "65536")
        .set("spark.sql.shuffle.partitions", "4")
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
        // Exercise a fresh exchange with the original group's budget, not a consumed queue.
        val probe = isolated()
        probe.streamingStageGroup = leaf.streamingStageGroup
        val manager = SparkEnv.get.pipelinedShuffleManager
        val pool = GpuDeviceManager.getMemorySize
        assert(pool > 0)
        try {
          val stages = probe.streamingStageGroup.get
          assert(stages.stageCount >= 3)
          val priorities = probe.shuffleDependencyColumnar.rdd.mapPartitions { batches =>
            val priority = TaskPriority.getTaskPriority(TaskContext.get().taskAttemptId())
            batches.foreach(pair => withResource(pair._2)(_ => ()))
            Iterator(priority)
          }.collect()
          val ceiling = Long.MaxValue - (stages.upstreamDepth.toLong << 40)
          val nativeDepth = classOf[TaskPriority].getMethods.exists(
            _.getName == "registerTaskTopologyDepth")
          assert(priorities.nonEmpty && priorities.forall(p => (p < ceiling) == nativeDepth))
          val estimates = probe.executeColumnar().mapPartitions { batches =>
            batches.foreach(b => withResource(b)(_ => ()))
            Iterator(GpuPipelinedShuffleSuite.stageDefault())
          }.collect()
          assert(estimates.nonEmpty && estimates.forall(_ == pool / stages.stageCount))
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
              g.executeColumnar().mapPartitions[Int] { _ =>
                assert(GpuPipelinedShuffleSuite.stageDefault() == pool / 2)
                throw new PipelinedGroupLostException(failedId, "lost peer")
              }.collect()
              fail("Lost group returned a result")
            }
            assert(!manager.holdsShuffle(failedId) && manager.holdsShuffle(siblingId))
            assert(g.shuffleId != failedId)
            g.executeColumnar().mapPartitions { batches =>
              GpuSemaphore.acquireIfNecessary(TaskContext.get())
              assert(GpuPipelinedShuffleSuite.stageDefault() == pool / 2)
              batches.map(b => withResource(b)(_.numRows()))
            }.collect()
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
