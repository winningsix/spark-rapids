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

import java.nio.file.Files

import com.nvidia.spark.rapids.{GpuBloomFilterMightContain, GpuMetric}
import org.apache.hadoop.fs.{EtagSource, FileStatus, Path}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.expressions.aggregate.BloomFilterAggregate
import org.apache.spark.sql.catalyst.plans.{Inner, LeftOuter}
import org.apache.spark.sql.catalyst.plans.logical._
import org.apache.spark.sql.classic.Dataset
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.types.DecimalType
import org.apache.spark.util.Utils

class DecimalBloomSuite extends AnyFunSuite {
  test("unscaled bounds cover every partial reduction without wrapping") {
    val n = BigInt(10).pow(18)
    assert(GpuDecimalBoundsNarrowing.fits(n - 1, 1, 38))
    assert(!GpuDecimalBoundsNarrowing.fits(n, 1, 38))
    assert(!GpuDecimalBoundsNarrowing.fits(n / 2, 2, 38))
    assert(!GpuDecimalBoundsNarrowing.fits(n - 1, BigInt(1) << 80, 38))
    assert(!GpuDecimalBoundsNarrowing.fits(100, 10, 3))
  }

  test("footer summaries require every immutable object and the same decimal schema") {
    import GpuDecimalBoundsNarrowing._
    val cache = new FooterCache
    def file(tag: String, name: String = "part"): FileStatus =
      new FileStatus(100L, false, 1, 1024L, 0L, new Path("s3a://bucket/" + name))
          with EtagSource {
        override def getEtag: String = tag
      }
    var loads = 0
    def read(files: Vector[FileStatus], precision: Int = 11): BigInt =
      cache.resolve(files, Seq("x" -> DecimalType(precision, 2))) {
        loads += 1
        Summary(loads, Map.empty)
      }.rows
    assert(read(Vector(file("a"))) == 1)
    assert(read(Vector(file("a"))) == 1)
    assert(read(Vector(file("b"))) == 2)
    assert(read(Vector(file("a")), 15) == 3)
    assert(read(Vector(file("a"), file("a"))) == 4)
    assert(read(Vector(file("a", "other"))) == 5)
    for (i <- 6 to 7) assert(read(Vector(file("a"), file(null))) == i)
    val large = Vector.tabulate(7500)(i => file("original", i.toString))
    assert(read(large) == 8)
    assert(read(large) == 8)
    assert(read(large.updated(7499, file("changed", "7499"))) == 9)
    assert(read(large.updated(7499, file(null, "7499"))) == 10)
    var rangeLoads = 0
    def checkRange(files: Vector[FileStatus], key: String = "l_orderkey"): Boolean =
      PipelinedShuffleShims.resolveSeparateRanges(files, key) {
        rangeLoads += 1
        true
      }
    val medium = Vector.tabulate(256)(i => file("etag", s"lineitem.$i.parquet"))
    assert(checkRange(medium) && rangeLoads == 1)
    assert(checkRange(medium) && rangeLoads == 1)
    assert(checkRange(medium, "o_orderkey") && rangeLoads == 2)
    val updatedMed = medium.updated(255, file("etag2", "lineitem.255.parquet"))
    assert(checkRange(updatedMed) && rangeLoads == 3)
  }

  test("StableAggregateLimit appends integral grouping tie-breakers behind aggregate sort keys") {
    session(gpu = false) { spark =>
      val df = spark.sql("""SELECT k, sum(v) AS rev, d FROM VALUES
        (30L, 10, 1), (10L, 10, 1), (20L, 10, 1), (40L, 50, 1) AS t(k, v, d)
        GROUP BY k, d ORDER BY rev DESC, d ASC LIMIT 2""")
      val rows = df.collect().map(r => (r.getLong(0), r.getLong(1), r.getInt(2))).toSeq
      assert(rows == Seq((40L, 50L, 1), (10L, 10L, 1)))
    }
  }

  test("broadcast pool, absolute ceiling and strict ratio") {
    val max = 1536L << 20
    assert(GpuRuntimeBroadcast.fits(max, max * 8 + 1, 96L << 30))
    assert(!GpuRuntimeBroadcast.fits(max, max * 8, 96L << 30))
    assert(!GpuRuntimeBroadcast.fits(max + 1, max * 10, 96L << 30))
    assert(!GpuRuntimeBroadcast.fits(max, max * 10, 32L << 30))
    assert(!GpuRuntimeBroadcast.fits(1, Long.MaxValue, 96L << 30))
  }

  test("AQE only promotes materialized runtime builds on legal sides") {
    case class Stage(logicalPlan: LogicalPlan, bytes: Long,
        isMaterialized: Boolean = true, runtime: Boolean = true) extends LogicalQueryStage {
      override def physicalPlan: LogicalPlan = logicalPlan
      override def output: Seq[Attribute] = logicalPlan.output
      override def isDirectStage: Boolean = true
      override def computeStats(): Statistics = Statistics(bytes, isRuntime = runtime)
    }
    val dim = Stage(Range(0, 10, 1, None), 1400L << 20)
    val fact = Stage(Range(0, 1000, 1, None), 16L << 30)
    val eq = Some(EqualTo(fact.output.head, dim.output.head))
    val join = Join(fact, dim, Inner, eq, JoinHint.NONE)
    def rewrite(j: Join) = GpuRuntimeBroadcast.withPool(j, 96L << 30).asInstanceOf[Join]
    assert(rewrite(join).hint.rightHint.flatMap(_.strategy).contains(BROADCAST))
    def repartition(child: LogicalPlan): RepartitionByExpression =
      RepartitionByExpression(Seq(child.output.head), child, Some(11))
    val wrapped = join.copy(right = repartition(dim))
    assert(rewrite(wrapped).hint.rightHint.flatMap(_.strategy).contains(BROADCAST))
    assert(rewrite(wrapped).right == dim)
    val expr = Add(dim.output.head, Literal(1L))
    val computed = RepartitionByExpression(Seq(expr), dim, Some(11))
    assert(rewrite(join.copy(right = computed)).hint == JoinHint.NONE)
    assert(rewrite(join.copy(right = repartition(dim.copy(runtime = false)))).hint ==
      JoinHint.NONE)
    assert(rewrite(join.copy(right = repartition(dim.copy(bytes = 1537L << 20)))).hint ==
      JoinHint.NONE)
    assert(rewrite(join.copy(right = Filter(Literal(true), dim))).hint == JoinHint.NONE)
    assert(rewrite(join.copy(right = dim.copy(isMaterialized = false))).hint == JoinHint.NONE)
    assert(rewrite(join.copy(right = dim.copy(runtime = false))).hint == JoinHint.NONE)
    assert(rewrite(join.copy(condition = None)).hint == JoinHint.NONE)
    assert(rewrite(Join(dim, fact, LeftOuter, eq, JoinHint.NONE)).hint == JoinHint.NONE)
  }

  private def session(gpu: Boolean)(f: SparkSession => Unit): Unit = {
    val root = Files.createTempDirectory("decimal-bloom")
    val builder = SparkSession.builder().master("local[3]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.warehouse.dir", root.toUri.toString)
      .config("spark.sql.adaptive.enabled", "false")
      .config("spark.sql.shuffle.partitions", "4")
      .config("spark.sql.ansi.enabled", "true")
      .config("spark.sql.parquet.datetimeRebaseModeInRead", "EXCEPTION")
      .config("spark.sql.parquet.int96RebaseModeInRead", "EXCEPTION")
      .withExtensions(new RapidsSparkSqlExtensionPolicies)
    if (gpu) {
      builder.config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .config("spark.cudf.sql.format.parquet.hybridScan.enabled", "true")
        .config("spark.cudf.sql.format.parquet.reader.type", "MULTITHREADED")
        .config("spark.cudf.sql.format.parquet.write.enabled", "false")
        .config("spark.cudf.sql.reader.chunked", "false")
        .config("spark.cudf.sql.metrics.level", "DEBUG")
    }
    val spark = builder.getOrCreate()
    try {
      f(spark)
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(root.toFile)
    }
  }

  test("footer bounds retain the SQL scale and reject unsafe totals and join fanout") {
    session(gpu = false) { spark =>
      def rule(s: SparkSession): GpuDecimalBoundsNarrowing =
        s.sessionState.optimizer.preCBORules.collectFirst {
          case r: GpuDecimalBoundsNarrowing => r
        }.get
      assert(rule(spark) eq rule(spark))
      assert(rule(spark) ne rule(spark.newSession()))
      val path = spark.conf.get("spark.sql.warehouse.dir") + "/amounts"
      spark.sql("""SELECT CAST(x AS DECIMAL(15,2)) x, CAST(y AS DECIMAL(15,2)) y,
        CAST(z AS DECIMAL(18,2)) z FROM VALUES
        (-12.34,0.10,5000000000000000.00),(1.01,0.09,5000000000000000.00),
        (NULL,0.09,NULL) AS t(x,y,z)""").write.parquet(path)
      spark.read.parquet(path).createOrReplaceTempView("amounts")
      val safe = spark.sql("SELECT sum(x * (1 - y)), sum(x + y) FROM amounts")
      val plan = safe.queryExecution.optimizedPlan.toString
      assert(plan.contains("UnscaledValue"), plan)
      val row = safe.head()
      assert(row.getDecimal(0).toPlainString == "-10.1869")
      assert(row.getDecimal(1).toPlainString == "-11.14")
      val projected = spark.sql(
        "SELECT sum(product) FROM (SELECT x * y AS product FROM amounts)")
      val productPlan = projected.queryExecution.optimizedPlan.toString
      assert(productPlan.contains("MakeDecimal(sum(UnscaledValue"), productPlan)
      assert(projected.head().getDecimal(0).toPlainString == "-1.1431")
      val large = spark.sql("SELECT sum(z) FROM amounts")
      assert(!large.queryExecution.optimizedPlan.toString.contains("UnscaledValue"))
      assert(large.head().getDecimal(0).toPlainString == "10000000000000000.00")
      val repeated = spark.sql("SELECT sum(a.x) FROM amounts a CROSS JOIN amounts b")
      assert(!repeated.queryExecution.optimizedPlan.toString.contains("UnscaledValue"))
      assert(repeated.head().getDecimal(0).toPlainString == "-33.99")
    }
  }

  test("multi-file conditional products keep scale, nulls and unsafe branches") {
    session(gpu = true) { spark =>
      val path = spark.conf.get("spark.sql.warehouse.dir") + "/branches"
      spark.sql("""SELECT CAST(x AS DECIMAL(11,2)) x, CAST(y AS DECIMAL(11,2)) y,
        CAST(z AS DECIMAL(18,2)) z FROM VALUES
        (-12.34,0.10,5000000000000000.00),(1.01,0.09,5000000000000000.00),
        (NULL,0.09,NULL) AS t(x,y,z)""").repartition(2).write.parquet(path)
      spark.read.parquet(path).createOrReplaceTempView("branches")
      val safe = spark.sql("""SELECT
        sum(CASE WHEN x < 0 THEN x * y WHEN x > 0 THEN x * (1 - y) ELSE NULL END),
        sum(IF(x > 0, x * y, 0)), sum(CASE WHEN y < 0 THEN x * y END)
        FROM branches""")
      val row = safe.collect().head
      assert(row.getDecimal(0).toPlainString == "-0.3149")
      assert(row.getDecimal(1).toPlainString == "0.0909")
      assert(row.isNullAt(2))
      val plan = safe.queryExecution.executedPlan.toString
      assert(plan.contains("GpuHashAggregate") && plan.contains("UnscaledValue"), plan)
      val large = spark.sql(
        "SELECT sum(CASE WHEN x IS NOT NULL THEN z ELSE 0 END) FROM branches")
      assert(!large.queryExecution.optimizedPlan.toString.contains("UnscaledValue"))
      assert(large.head().getDecimal(0).toPlainString == "10000000000000000.00")
    }
  }

  test("runtime Bloom after a sparse AST skips payload groups with zero matches") {
    session(gpu = true) { spark =>
      val path = spark.conf.get("spark.sql.warehouse.dir") + "/payload"
      spark.range(0, 30000, 1, 1).selectExpr("id AS k", "sha2(cast(id as string),256) AS v")
        .write.option("parquet.block.size", "65536").option("parquet.page.size", "4096")
        .option("parquet.enable.dictionary", "false").parquet(path)
      def run(staged: Boolean, target: Long, range: Boolean): (List[String], Long) = {
        spark.conf.set("spark.cudf.sql.format.parquet.hybridScan.twoStage.enabled", staged)
        val build = spark.range(target, target + 1).queryExecution.analyzed
        val hash = new XxHash64(Seq(build.output.head))
        val agg = new BloomFilterAggregate(hash, Literal(100L), Literal(65536L))
        val bitmap = ScalarSubquery(Aggregate(Nil,
          Seq(Alias(agg.toAggregateExpression(), "bits")()), build))
        val file = spark.read.parquet(path)
        val input = (if (range) file.filter("k >= 101 AND k <= 29898") else file)
          .queryExecution.analyzed
        val probe = new XxHash64(Seq(input.output.head))
        val df = Dataset.ofRows(spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession],
          Filter(BloomFilterMightContain(bitmap, probe), input))
        val rows = df.collect().toList.map(_.toString)
        val scan = df.queryExecution.executedPlan.collectFirst {
          case s: GpuFileSourceScanExec => s
        }.get
        if (staged) {
          assert(scan.dataFilters.exists(_.isInstanceOf[GpuBloomFilterMightContain]))
        }
        (rows, scan.metrics(GpuMetric.HYBRID_SCAN_BYTES_REQUESTED).value)
      }
      for (range <- Seq(true, false); target <- Seq(1234L, 50000L)) {
        val baseline = run(false, target, range)
        val staged = run(true, target, range)
        info(s"range=$range target=$target baseline=${baseline._2} staged=${staged._2}")
        assert(staged._1 == baseline._1 && staged._1.size == (if (target < 30000) 1 else 0))
        assert(staged._2 > 0 && staged._2 < baseline._2 / 2)
      }
      // Verify broadcast hash join Stage-1 Bloom pushdown skips payload groups with exact parity
      spark.read.parquet(path).createOrReplaceTempView("probe_tbl")
      for (target <- Seq(1234L, 50000L)) {
        val dimPath = spark.conf.get("spark.sql.warehouse.dir") + s"/dim_$target"
        spark.sql(s"SELECT id AS dk FROM VALUES ($target), (CAST(NULL AS BIGINT)) AS d(id)")
          .write.mode("overwrite").parquet(dimPath)
        spark.read.parquet(dimPath).createOrReplaceTempView("dim_tbl")
        def runBhj(staged: Boolean): (List[String], Long) = {
          spark.conf.set("spark.cudf.sql.format.parquet.hybridScan.twoStage.enabled", staged)
          val df = spark.sql(
            "SELECT /*+ BROADCAST(dim_tbl) */ k, v FROM probe_tbl JOIN dim_tbl ON k = dk")
          val rows = df.collect().toList.map(_.toString)
          val scans = df.queryExecution.executedPlan.collect {
            case s: GpuFileSourceScanExec => s
          }
          val probeScan = scans.find(_.output.exists(_.name == "v")).get
          if (staged) assert(probeScan.broadcastBloom.isDefined)
          (rows, probeScan.metrics(GpuMetric.HYBRID_SCAN_BYTES_REQUESTED).value)
        }
        val baseBhj = runBhj(false)
        val stagedBhj = runBhj(true)
        assert(stagedBhj._1 == baseBhj._1 && stagedBhj._1.size == (if (target < 30000) 1 else 0))
        assert(stagedBhj._2 > 0 && stagedBhj._2 < baseBhj._2 / 2)
      }
      // Verify GpuPartitioning disables Kudo slicing when forced to UCX GPU shuffle (codec=none)
      val hp = com.nvidia.spark.rapids.GpuRoundRobinPartitioning(4)
      hp.setForceGpuShuffle()
      assert(hp.usesGPUShuffle && !hp.usesKudoGPUSlicing)
      // Verify LeftOuterCountPushdown preserves exact counts under duplicates, 0 matches, and NULLs
      val loL = spark.conf.get("spark.sql.warehouse.dir") + "/lo_l"
      val loR = spark.conf.get("spark.sql.warehouse.dir") + "/lo_r"
      spark.sql("SELECT * FROM VALUES (1L), (1L), (2L), (3L), (CAST(NULL AS BIGINT)) AS l(lk)")
        .write.mode("overwrite").parquet(loL)
      spark.sql("SELECT * FROM VALUES (1L, 10L), (1L, 20L), (1L, CAST(NULL AS BIGINT)), " +
        "(3L, CAST(NULL AS BIGINT)), (CAST(NULL AS BIGINT), 99L) AS r(rk, rv)")
        .write.mode("overwrite").parquet(loR)
      spark.read.parquet(loL).createOrReplaceTempView("lo_l")
      spark.read.parquet(loR).createOrReplaceTempView("lo_r")
      val loDf = spark.sql("SELECT cnt, count(*) AS dist FROM (" +
        "SELECT lk, count(rv) AS cnt FROM lo_l LEFT OUTER JOIN lo_r ON lk = rk GROUP BY lk" +
        ") GROUP BY cnt")
      assert(loDf.queryExecution.optimizedPlan.toString.contains("__rapids_pre_cnt"))
      val loRes = loDf.collect().map(r => (r.isNullAt(0), r.getLong(0), r.getLong(1))).toSet
      assert(loRes == Set((false, 4L, 1L), (false, 0L, 3L)))
      // Verify demoting a pipelined GpuShuffleExchangeExec under MULTITHREADED shuffle updates
      // parent GpuCoalesceBatches / GpuShuffledSymmetricHashJoin transitions cleanly
      val joinDf = spark.sql("SELECT lo_l.lk FROM lo_l JOIN lo_r ON lo_l.lk = lo_r.rk")
      val rawEx = joinDf.queryExecution.executedPlan.collectFirst {
        case e: org.apache.spark.rapids.shims.GpuShuffleExchangeExec => e
      }.orElse {
        val aDf = spark.sql("SELECT lk, count(*) FROM lo_l GROUP BY lk")
        aDf.queryExecution.executedPlan.collectFirst {
          case e: org.apache.spark.rapids.shims.GpuShuffleExchangeExec => e
        }
      }
      rawEx.foreach { ex =>
        val piped = ex.copy(pipelined = true)(ex.outputPartitioning)
        piped.setPipelinedReuseKey(777)
        val wrapped = com.nvidia.spark.rapids.GpuCoalesceBatches(
          piped, com.nvidia.spark.rapids.TargetSize(1048576L))
        val demotedPlan = org.apache.spark.sql.execution.exchange.StreamingStageGroupPlanning
          .demote(wrapped, Set(777))
        assert(demotedPlan.collectFirst {
          case _: com.nvidia.spark.rapids.GpuShuffleCoalesceExec => true
        }.contains(true))
      }

      // Verify foldable non-literal BloomFilterAggregate expressions and > 1 GiB numBits clamp
      // stay 100% on GPU without falling back to CPU ObjectHashAggregate
      spark.conf.set(
        org.apache.spark.sql.internal.SQLConf.RUNTIME_BLOOM_FILTER_MAX_NUM_BITS.key,
        (2L << 30).toString)
      val rawInput = spark.read.parquet(loL).queryExecution.analyzed
      val kAttr = rawInput.output.head
      val foldableAgg = new BloomFilterAggregate(
        new XxHash64(Seq(kAttr)),
        Multiply(Literal(500L), Literal(2L)),
        Literal(2L << 30)).toAggregateExpression()
      val bloomPlan = Aggregate(Nil, Seq(Alias(foldableAgg, "bf")()), rawInput)
      val bloomDf = Dataset.ofRows(
        spark.asInstanceOf[org.apache.spark.sql.classic.SparkSession], bloomPlan)
      val bloomBytes = bloomDf.head().getAs[Array[Byte]](0)
      assert(bloomBytes != null && bloomBytes.nonEmpty)
      val execBloomPlan = bloomDf.queryExecution.executedPlan.toString
      assert(execBloomPlan.contains("GpuHashAggregate") &&
        !execBloomPlan.contains("ObjectHashAggregate"), execBloomPlan)

      // Verify DriverlessBroadcast preserves standard broadcast + BroadcastHybridBloom on small
      // builds probing an unbloomed multi-column two-stage HybridScan Parquet table
      spark.conf.set("spark.cudf.sql.driverlessBroadcast.enabled", "true")
      spark.conf.set("spark.cudf.sql.format.parquet.hybridScan.twoStage.enabled", "true")
      val drvBhjDf = spark.sql(
        "SELECT /*+ BROADCAST(dim_tbl) */ k, v FROM probe_tbl JOIN dim_tbl ON k = dk")
      assert(drvBhjDf.collect().length == 0)
      val drvScans = drvBhjDf.queryExecution.executedPlan.collect {
        case s: GpuFileSourceScanExec => s
      }
      assert(drvScans.find(_.output.exists(_.name == "v")).get.broadcastBloom.isDefined)

      // Verify exact two's-complement 64-bit split SUM narrowing (fitsSplit) when bound * rows
      // exceeds 64-bit Decimal(18) while hi/lo split halves stay within LongType
      assert(!GpuDecimalBoundsNarrowing.fits(BigInt("9999999999"), BigInt(2000000000L), 28))
      assert(GpuDecimalBoundsNarrowing.fitsSplit(BigInt("9999999999"), BigInt(2000000000L), 28))
    }
  }
}
