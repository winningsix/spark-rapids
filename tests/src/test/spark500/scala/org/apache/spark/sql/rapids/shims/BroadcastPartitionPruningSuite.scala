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

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.execution.datasources.InMemoryFileIndex
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.util.Utils

class BroadcastPartitionPruningSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {
  test("selective dimension broadcast prunes partition directories before reading Parquet") {
    val dir = Files.createTempDirectory("broadcast-partitions")
    val spark = SparkSession.builder().master("local[2]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.warehouse.dir", dir.resolve("warehouse").toString)
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.extensions", "com.nvidia.spark.rapids.optimizer.SQLOptimizerPlugin")
      .config("spark.cudf.sql.optimizer.selectiveDimensionBroadcast.enabled", "true")
      .config("spark.cudf.memory.gpu.allocFraction", "0.3")
      .config("spark.cudf.memory.gpu.maxAllocFraction", "0.5")
      .getOrCreate()
    try {
      val fact = dir.resolve("fact").toString
      val dim = dir.resolve("dim").toString
      spark.range(100).selectExpr("id", "cast(id as int) as day_key")
        .write.partitionBy("day_key").parquet(fact)
      spark.range(20, 30).selectExpr("cast(id as int) as k").write.parquet(dim)
      def query() = spark.sql(
        s"""SELECT /*+ BROADCAST(d) */ f.id FROM parquet.`$fact` f
           |JOIN parquet.`$dim` d ON f.day_key = d.k""".stripMargin)
      spark.conf.set("spark.cudf.sql.enabled", "false")
      val expected = query().collect().map(_.getLong(0)).sorted.toList
      assert(expected == (20L until 30L).toList)
      spark.conf.set("spark.cudf.sql.enabled", "true")
      val df = query()
      assert(df.collect().map(_.getLong(0)).sorted.toList == expected)
      val plan = df.queryExecution.executedPlan
      val scans = collect(plan) {
        case s: GpuFileSourceScanExec if s.relation.partitionSchema.nonEmpty => s
      }
      assert(scans.size == 1, plan.toString)
      val scan = scans.head
      assert(!scan.dataFilters.exists(_.references.exists(_.name == "day_key")), plan)
      val index = scan.relation.location.asInstanceOf[InMemoryFileIndex]
      val total = index.listFiles(Nil, Nil).size
      val static = scan.partitionFilters.filterNot(_.exists(
        _.isInstanceOf[org.apache.spark.sql.catalyst.expressions.DynamicPruningExpression]))
      val selected = index.listFiles(static, Nil).size
      assert(total == 100 && selected == 10, s"$selected of $total, $plan")

      // A broad min/max range alone retains 91 directories. Even without DPP,
      // the exact membership predicate should prune all intervening directories.
      spark.conf.set("spark.sql.optimizer.dynamicPartitionPruning.enabled", "false")
      val sparse = dir.resolve("sparse").toString
      spark.range(0, 100, 10).selectExpr("cast(id as int) as k").write.parquet(sparse)
      val joined = spark.sql(
        s"""SELECT /*+ BROADCAST(d) */ f.id FROM parquet.`$fact` f
           |JOIN parquet.`$sparse` d ON f.day_key = d.k""".stripMargin)
      assert(joined.collect().map(_.getLong(0)).sorted.toList == (0L until 100L by 10L).toList)
      val sparseScans = collect(joined.queryExecution.executedPlan) {
        case s: GpuFileSourceScanExec if s.relation.partitionSchema.nonEmpty => s
      }
      assert(sparseScans.size == 1)
      val sparseScan = sparseScans.head
      assert(!sparseScan.dataFilters.exists(_.references.exists(_.name == "day_key")))
      assert(index.listFiles(sparseScan.partitionFilters, Nil).size == 10,
        sparseScan.partitionFilters.toString)
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(dir.toFile)
    }
  }
}
