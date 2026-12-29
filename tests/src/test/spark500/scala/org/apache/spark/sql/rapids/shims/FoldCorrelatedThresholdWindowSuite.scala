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

import com.nvidia.spark.rapids.ParquetFooterStatsRule
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.plans.logical.{LogicalPlan, Window}
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils

class FoldCorrelatedThresholdWindowSuite extends AnyFunSuite {
  test("fuse correlated partition-average threshold self-join into single Parquet scan") {
    val dir = Files.createTempDirectory("corr-win-suite")
    var enabled = false
    val prev = SparkSession.getActiveSession
    val spark = SparkSession.builder()
      .master("local[2]")
      .appName("FoldCorrelatedThresholdWindowSuite")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.cbo.enabled", "true")
      .config("spark.sql.shuffle.partitions", "2")
      .withExtensions { ext =>
        ext.injectResolutionRule(s => ParquetFooterStatsRule(s))
        ext.injectPreCBORule(_ => (p: LogicalPlan) =>
          if (enabled) RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p) else p)
      }
      .getOrCreate()
    try {
      import spark.implicits._
      val dimPath = dir.resolve("dim").toString
      val factPath = dir.resolve("fact").toString
      (1L to 20L).map(k => (k, if (k % 2 == 0) "TARGET" else "OTHER"))
        .toDF("d_key", "d_tag")
        .coalesce(1)
        .write.mode("overwrite").parquet(dimPath)
      val factRows = (1L to 20L).flatMap { k =>
        Seq(
          (k, Some(1.0), 100.0),
          (k, Some(10.0), 200.0),
          (k, Some(20.0), 300.0),
          (k, None, 999.0))
      }
      factRows.toDF("f_key", "f_qty", "f_price")
        .repartition(2)
        .write.mode("overwrite").parquet(factPath)

      ParquetFooterStatsRule.clearCaches()
      spark.read.parquet(dimPath).createOrReplaceTempView("dim_tbl")
      spark.read.parquet(factPath).createOrReplaceTempView("fact_tbl")

      val sqlText =
        """SELECT sum(f_price) / 7.0 AS res
          |FROM fact_tbl, dim_tbl
          |WHERE d_key = f_key
          |  AND d_tag = 'TARGET'
          |  AND f_qty < (
          |    SELECT 0.2 * avg(f_qty)
          |    FROM fact_tbl
          |    WHERE f_key = d_key
          |  )""".stripMargin

      enabled = false
      val expected = spark.sql(sqlText).collect().head.getDouble(0)

      enabled = true
      val df = spark.sql(sqlText)
      val plan = df.queryExecution.optimizedPlan
      val factScans = plan.collect {
        case lr: LogicalRelation if lr.output.exists(_.name == "f_qty") => lr
      }
      assert(factScans.size == 1, plan)
      assert(plan.collect { case w: Window => w }.size == 1, plan)

      val actual = df.collect().head.getDouble(0)
      assert(java.lang.Double.doubleToLongBits(actual) ==
        java.lang.Double.doubleToLongBits(expected))
      assert(math.abs(actual - (1000.0 / 7.0)) < 1e-12)

      // Also verify multi-instance dim lookups AND duplicate-key dimension safety.
      val dupDimPath = dir.resolve("dup_dim").toString
      Seq((2L, "TARGET"), (2L, "TARGET"), (4L, "TARGET"), (3L, "OTHER"))
        .toDF("d_key", "d_tag")
        .coalesce(1)
        .write.mode("overwrite").parquet(dupDimPath)
      ParquetFooterStatsRule.clearCaches()
      spark.read.parquet(dupDimPath).createOrReplaceTempView("dup_dim_tbl")
      val dupSql =
        """SELECT sum(f_price) AS res
          |FROM fact_tbl, dup_dim_tbl
          |WHERE d_key = f_key
          |  AND d_tag = 'TARGET'
          |  AND f_qty < (
          |    SELECT 0.2 * avg(f_qty)
          |    FROM fact_tbl, dup_dim_tbl d2
          |    WHERE f_key = d_key AND f_key = d2.d_key AND d2.d_tag = 'TARGET'
          |  )""".stripMargin
      enabled = false
      val expectedDup = spark.sql(dupSql).collect().head.getDouble(0)
      enabled = true
      val dfDup = spark.sql(dupSql)
      val planDup = dfDup.queryExecution.optimizedPlan
      assert(planDup.collect {
        case lr: LogicalRelation if lr.output.exists(_.name == "f_qty") => lr
      }.size == 1, planDup)
      val actualDup = dfDup.collect().head.getDouble(0)
      // Key 2 matches twice in dup_dim_tbl (2 * 100 = 200), key 4 once (100) => 300.0.
      assert(actualDup == expectedDup && actualDup == 300.0)

      // Verify correlated MIN extremum with outer unique snowflake dimension chain + CBO reorder.
      val regPath = dir.resolve("region").toString
      val natPath = dir.resolve("nation").toString
      val supPath = dir.resolve("supplier").toString
      val psPath = dir.resolve("partsupp").toString
      Seq((1L, "EUROPE"), (2L, "ASIA"))
        .toDF("r_key", "r_name").coalesce(1).write.mode("overwrite").parquet(regPath)
      Seq((1L, 1L, "FR"), (2L, 2L, "JP"))
        .toDF("n_key", "n_rkey", "n_name").coalesce(1).write.mode("overwrite").parquet(natPath)
      (1L to 4L).map(s => (s, if (s <= 2L) 1L else 2L, s"S$s"))
        .toDF("s_key", "s_nkey", "s_name").coalesce(1).write.mode("overwrite").parquet(supPath)
      val psRows = (1L to 10L).flatMap { pk =>
        Seq(
          (pk, 1L, 50.0 + pk),
          (pk, 2L, 30.0 + pk),
          (pk, 3L, 10.0 + pk))
      }
      psRows.toDF("ps_pkey", "ps_skey", "ps_cost")
        .repartition(2).write.mode("overwrite").parquet(psPath)
      ParquetFooterStatsRule.clearCaches()
      spark.read.parquet(regPath).createOrReplaceTempView("reg_tbl")
      spark.read.parquet(natPath).createOrReplaceTempView("nat_tbl")
      spark.read.parquet(supPath).createOrReplaceTempView("sup_tbl")
      spark.read.parquet(psPath).createOrReplaceTempView("ps_tbl")

      spark.conf.set("spark.sql.cbo.joinReorder.enabled", "true")
      val snowSql =
        """SELECT d_key, s_name, n_name, ps_cost
          |FROM dim_tbl, sup_tbl, ps_tbl, nat_tbl, reg_tbl
          |WHERE d_key = ps_pkey
          |  AND s_key = ps_skey
          |  AND s_nkey = n_key
          |  AND n_rkey = r_key
          |  AND d_tag = 'TARGET'
          |  AND r_name = 'EUROPE'
          |  AND ps_cost = (
          |    SELECT min(ps2.ps_cost)
          |    FROM ps_tbl ps2, sup_tbl s2, nat_tbl n2, reg_tbl r2
          |    WHERE d_key = ps2.ps_pkey
          |      AND s2.s_key = ps2.ps_skey
          |      AND s2.s_nkey = n2.n_key
          |      AND n2.n_rkey = r2.r_key
          |      AND r2.r_name = 'EUROPE'
          |  )
          |ORDER BY d_key""".stripMargin
      enabled = false
      val expectedSnow = spark.sql(snowSql).collect().map(_.toSeq).toSeq
      enabled = true
      val dfSnow = spark.sql(snowSql)
      val planSnow = dfSnow.queryExecution.optimizedPlan
      val psScans = planSnow.collect {
        case lr: LogicalRelation if lr.output.exists(_.name == "ps_cost") => lr
      }
      assert(psScans.size == 1, planSnow)
      assert(dfSnow.collect().map(_.toSeq).toSeq == expectedSnow)
    } finally {
      ParquetFooterStatsRule.clearCaches()
      spark.stop()
      prev.foreach(SparkSession.setActiveSession)
    }
  }

  test("fold grouped CTE partition-average and global-extremum self-joins with exact parity") {
    val dir = Files.createTempDirectory("grouped-corr-suite")
    var enabled = false
    val prev = SparkSession.getActiveSession
    val spark = SparkSession.builder()
      .master("local[2]")
      .appName("FoldGroupedSelfJoinSuite")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.cbo.enabled", "true")
      .config("spark.sql.ansi.enabled", "false")
      .config("spark.sql.shuffle.partitions", "2")
      .config("spark.cudf.sql.enabled", "true")
      .config("spark.cudf.sql.variableFloatAgg.enabled", "true")
      .config("spark.cudf.sql.optimizer.integralAccumulation.enabled", "true")
      .withExtensions { ext =>
        ext.injectResolutionRule(s => ParquetFooterStatsRule(s))
        ext.injectPostHocResolutionRule(_ => (p: LogicalPlan) =>
          if (enabled) RapidsPipelinedExchangeUtils.applySharedFactCTEMaterialization(p) else p)
        ext.injectPreCBORule(_ => (p: LogicalPlan) =>
          if (enabled) RapidsPipelinedExchangeUtils.applySafeSubplanMerging(p) else p)
      }
      .getOrCreate()
    try {
      import spark.implicits._
      val storePath = dir.resolve("store").toString
      val custPath = dir.resolve("cust").toString
      val srPath = dir.resolve("sr").toString
      Seq((1L, "TN"), (2L, "TN"), (3L, "CA"))
        .toDF("s_sk", "s_state").coalesce(1).write.mode("overwrite").parquet(storePath)
      Seq((10L, "C10"), (20L, "C20"), (30L, "C30"))
        .toDF("c_sk", "c_id").coalesce(1).write.mode("overwrite").parquet(custPath)
      Seq(
        (Some(10L), 1L, BigDecimal("100.00")),
        (Some(20L), 1L, BigDecimal("20.00")),
        (None, 1L, BigDecimal("30.00")),
        (Some(30L), 2L, BigDecimal("50.00")),
        (Some(10L), 3L, BigDecimal("500.00")))
        .toDF("sr_c_sk", "sr_s_sk", "sr_amt")
        .repartition(2).write.mode("overwrite").parquet(srPath)

      ParquetFooterStatsRule.clearCaches()
      spark.read.parquet(storePath).createOrReplaceTempView("st_tbl")
      spark.read.parquet(custPath).createOrReplaceTempView("cu_tbl")
      spark.read.parquet(srPath).createOrReplaceTempView("sr_tbl")

      val partThrSql =
        """WITH ctr AS (
          |  SELECT sr_c_sk AS ctr_c_sk, sr_s_sk AS ctr_s_sk, sum(sr_amt) AS ctr_tot
          |  FROM sr_tbl
          |  GROUP BY sr_c_sk, sr_s_sk
          |)
          |SELECT c_id
          |FROM ctr c1, st_tbl, cu_tbl
          |WHERE c1.ctr_tot > (
          |    SELECT avg(ctr_tot) * 1.2 FROM ctr c2 WHERE c1.ctr_s_sk = c2.ctr_s_sk
          |  )
          |  AND s_sk = c1.ctr_s_sk
          |  AND s_state = 'TN'
          |  AND c1.ctr_c_sk = c_sk
          |ORDER BY c_id""".stripMargin

      enabled = false
      val expPart = spark.sql(partThrSql).collect().map(_.getString(0)).toSeq
      enabled = true
      val dfPart = spark.sql(partThrSql)
      val planPart = dfPart.queryExecution.optimizedPlan
      assert(planPart.collect {
        case lr: LogicalRelation if lr.output.exists(_.name == "sr_amt") => lr
      }.size == 1, planPart)
      assert(planPart.collect { case w: Window => w }.size == 1, planPart)
      assert(dfPart.collect().map(_.getString(0)).toSeq == expPart)

      val globalMaxSql =
        """WITH rev AS (
          |  SELECT sr_s_sk AS supp_no, sum(cast(sr_amt as double)) AS total_rev
          |  FROM sr_tbl
          |  WHERE sr_s_sk <= 2
          |  GROUP BY sr_s_sk
          |)
          |SELECT s_sk, total_rev
          |FROM st_tbl, rev
          |WHERE s_sk = supp_no
          |  AND total_rev = (SELECT max(total_rev) FROM rev)
          |ORDER BY s_sk""".stripMargin

      enabled = false
      val expMax = spark.sql(globalMaxSql).collect().map(_.toSeq).toSeq
      enabled = true
      val dfMax = spark.sql(globalMaxSql)
      val planMax = dfMax.queryExecution.optimizedPlan
      assert(planMax.collect {
        case lr: LogicalRelation if lr.output.exists(_.name == "sr_amt") => lr
      }.size == 1, planMax)
      assert(dfMax.collect().map(_.toSeq).toSeq == expMax)
    } finally {
      ParquetFooterStatsRule.clearCaches()
      spark.stop()
      prev.foreach(SparkSession.setActiveSession)
    }
  }

  test(
    "preAggregateLeftOuterJoinCounts preserves nulls, duplicate left keys, and zero-null count") {
    val dir = Files.createTempDirectory("lo-preagg-suite")
    var enabled = false
    val prev = SparkSession.getActiveSession
    val spark = SparkSession.builder()
      .master("local[2]")
      .appName("PreAggregateLeftOuterJoinCountsSuite")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.cbo.enabled", "true")
      .config("spark.sql.shuffle.partitions", "2")
      .withExtensions { ext =>
        ext.injectResolutionRule(s => ParquetFooterStatsRule(s))
        ext.injectPreCBORule(_ => (p: LogicalPlan) =>
          if (enabled) RapidsPipelinedExchangeUtils.preAggregateLeftOuterJoinCounts(p, 0L) else p)
      }
      .getOrCreate()
    try {
      import spark.implicits._
      val leftPath = dir.resolve("cust").toString
      val rightPath = dir.resolve("ord").toString
      Seq(
        (Some(1L), "g1"),
        (Some(1L), "g1"),
        (Some(2L), "g2"),
        (Some(3L), "g3"),
        (None, "gnull"))
        .toDF("c_key", "c_grp")
        .coalesce(1).write.mode("overwrite").parquet(leftPath)
      Seq(
        (Some(1L), 100L, Some(10L), "ok"),
        (Some(1L), 101L, None, "ok"),
        (Some(1L), 102L, Some(12L), "special"),
        (Some(2L), 200L, None, "ok"),
        (None, 300L, Some(30L), "ok"))
        .toDF("o_ckey", "o_okey_nonnull", "o_nullable_val", "o_comment")
        .coalesce(1).write.mode("overwrite").parquet(rightPath)

      ParquetFooterStatsRule.clearCaches()
      RapidsPipelinedExchangeUtils.warmupSessionPlan(spark)
      spark.read.parquet(leftPath).createOrReplaceTempView("l_tbl")
      spark.read.parquet(rightPath).createOrReplaceTempView("r_tbl")

      val sqlText =
        """SELECT c_key, c_grp, count(o_okey_nonnull) AS c1, count(o_nullable_val) AS c2
          |FROM l_tbl LEFT OUTER JOIN r_tbl
          |  ON c_key = o_ckey AND o_comment <> 'special'
          |GROUP BY c_key, c_grp
          |ORDER BY c_grp""".stripMargin

      enabled = false
      val expected = spark.sql(sqlText).collect().map(_.toSeq).toSeq
      enabled = true
      val dfOpt = spark.sql(sqlText)
      val optPlan = dfOpt.queryExecution.optimizedPlan
      assert(optPlan.toString.contains("_pre_lo_cnt_"), optPlan)
      assert(dfOpt.collect().map(_.toSeq).toSeq == expected)
    } finally {
      ParquetFooterStatsRule.clearCaches()
      spark.stop()
      prev.foreach(SparkSession.setActiveSession)
    }
  }
}
