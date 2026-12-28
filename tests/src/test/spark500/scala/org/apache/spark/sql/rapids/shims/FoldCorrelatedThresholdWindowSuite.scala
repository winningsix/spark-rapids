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
}
