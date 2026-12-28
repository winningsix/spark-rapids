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
    } finally {
      ParquetFooterStatsRule.clearCaches()
      spark.stop()
      prev.foreach(SparkSession.setActiveSession)
    }
  }
}
