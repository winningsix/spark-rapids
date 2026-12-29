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

import com.nvidia.spark.rapids.{GpuOverrides, RapidsConf}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{EvalMode, Literal, NumericEvalContext}
import org.apache.spark.sql.catalyst.expressions.aggregate.Sum
import org.apache.spark.sql.execution.exchange.IntegralAccumulation

class IntegralAccumulationSuite extends AnyFunSuite {
  test("GPU sum honors the expression overflow mode even when it differs from the session") {
    import org.apache.spark.sql.rapids.aggregate.GpuBasicSum

    val conf = new RapidsConf(Map.empty[String, String])
    Seq(EvalMode.LEGACY, EvalMode.ANSI).foreach { mode =>
      val sum = Sum(Literal(1L), NumericEvalContext(mode))
      val meta = GpuOverrides.wrapExpr(sum, conf, None)
      val gpu = meta.convertToGpu().asInstanceOf[GpuBasicSum]
      assert(gpu.failOnErrorOverride == (mode == EvalMode.ANSI))
    }
  }

  test("exact partials preserve small residuals, integer variance and fallback semantics") {
    val spark = SparkSession.builder().master("local[2]")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.adaptive.enabled", "false")
      .config("spark.sql.ansi.enabled", "true")
      .config("spark.sql.shuffle.partitions", "2")
      .getOrCreate()
    try {
      import spark.implicits._
      def query(sql: String) = spark.sql(sql).queryExecution.optimizedPlan
      def result(sql: String) = {
        val before = query(sql)
        val after = IntegralAccumulation(before)
        assert(!before.fastEquals(after))
        assert(after.resolved && after.output == before.output, after.treeString)
        assert(IntegralAccumulation(after).fastEquals(after))
        spark.sessionState.executePlan(after).executedPlan.executeCollect().head
      }
      val residual = Math.scalb(1.0, -60)
      for (parts <- Seq(1, 3)) {
        Seq(1.0, residual, -1.0).toDF("v").repartition(parts).createOrReplaceTempView("xs")
        val row = result("SELECT sum(v), avg(v), sum(v * 2D) FROM xs")
        assert(row.getDouble(0) == residual && row.getDouble(1) == residual / 3)
        assert(row.getDouble(2) == 2 * residual)
        Seq(Int.MaxValue, Int.MaxValue - 1).toDF("v").repartition(parts)
          .createOrReplaceTempView("ints")
        val stats = result("SELECT var_samp(v), var_pop(v), stddev_samp(v), " +
          "stddev_pop(v) FROM ints")
        assert(stats.getDouble(0) == 0.5 && stats.getDouble(1) == 0.25)
        assert(stats.getDouble(2) == math.sqrt(0.5) && stats.getDouble(3) == 0.5)
      }
      // The rounded sum loses the third term. Check both sides of a rounding midpoint,
      // the exact tie, and the same cases with negative input.
      for (sign <- Seq(1.0, -1.0); tail <- Seq(3L, 4L, 5L)) {
        Seq(0.0625, 0.0625, tail * residual).map(_ * sign).toDF("v")
          .createOrReplaceTempView("means")
        val roundedSum = sign * ((1L << 57) + tail).toDouble * residual
        val row = result("SELECT sum(v), avg(v), count(v) FROM means")
        assert(row.getDouble(0) == roundedSum)
        assert(row.getDouble(1) == roundedSum / 3)
        assert(row.getDouble(1) == row.getDouble(0) / row.getLong(2))
      }
      // Sharing the fallback sum with AVG must not turn all-null or empty groups
      // into a division by zero under ANSI evaluation.
      Seq[java.lang.Double](null, null).toDF("v").repartition(2)
        .createOrReplaceTempView("no_values")
      for (suffix <- Seq("", " WHERE v IS NOT NULL")) {
        val empty = result("SELECT sum(v), avg(v) FROM no_values" + suffix)
        assert(empty.isNullAt(0) && empty.isNullAt(1))
      }
      Seq[java.lang.Double](null, 1.0e12, 0.5).toDF("v").repartition(2)
        .createOrReplaceTempView("rejected")
      val rejected = result("SELECT avg(v), sum(v) FROM rejected")
      assert(rejected.getDouble(0) == 5.0e11 + 0.25)
      assert(rejected.getDouble(1) == 1.0e12 + 0.5)
      val high = (1L << 30).toDouble - 0.5
      val precisionKey = "spark.sql.decimalOperations.allowPrecisionLoss"
      val previous = spark.conf.get(precisionKey)
      try {
        spark.conf.set(precisionKey, false)
        Seq.fill(3)(high).toDF("v").createOrReplaceTempView("large_means")
        assert(result("SELECT avg(v) FROM large_means").getDouble(0) == high)
      } finally {
        spark.conf.set(precisionKey, previous)
      }
      for (x <- Seq(high, -high, 1.0 - Math.scalb(1.0, -30), Math.scalb(1.0, -30) - residual)) {
        Seq.fill(4)(x).toDF("v").coalesce(1).createOrReplaceTempView("xs")
        assert(result("SELECT sum(v) FROM xs").getDouble(0) == 4 * x)
      }
      // Narrowing rejected terms must not corrupt the fallback or
      // force an unrelated group to discard its exact partials.
      Seq((0, 1.0), (0, residual), (0, -1.0), (1, 1.0e12), (1, 0.5))
        .toDF("k", "v").coalesce(1).createOrReplaceTempView("mixed")
      val grouped = IntegralAccumulation(query(
        "SELECT k, sum(v), avg(v) FROM mixed GROUP BY k"))
      val rows = spark.sessionState.executePlan(grouped).executedPlan.executeCollect()
        .map(r => r.getInt(0) -> (r.getDouble(1), r.getDouble(2))).toMap
      assert(rows == Map(0 -> (residual, residual / 3), 1 -> (1.0e12 + 0.5, 5.0e11 + 0.25)))
      Seq(high, -high, -0.5, -residual).toDF("v").repartition(3)
        .createOrReplaceTempView("xs")
      assert(result("SELECT sum(v) FROM xs").getDouble(0) == -0.5)
      Seq(Double.MaxValue, Double.MaxValue).toDF("v").repartition(2)
        .createOrReplaceTempView("xs")
      assert(result("SELECT sum(v) FROM xs").getDouble(0) == Double.PositiveInfinity)
      for (x <- Seq(residual / 2, Double.PositiveInfinity, Double.MaxValue, Double.NaN)) {
        Seq(x).toDF("v").repartition(2).createOrReplaceTempView("xs")
        val row = result("SELECT sum(v), avg(v) FROM xs")
        assert((0 to 1).forall(i => java.lang.Double.compare(row.getDouble(i), x) == 0))
      }
      Seq[java.lang.Integer](null, Int.MinValue).toDF("v").repartition(2)
        .createOrReplaceTempView("ints")
      assert(result("SELECT stddev_samp(v) FROM ints").isNullAt(0))
      assert(result("SELECT var_pop(v) FROM ints").getDouble(0) == 0)
      assert(result("SELECT var_pop(v) FROM ints WHERE v IS NULL").isNullAt(0))
      Seq((1, 2.0), (1, 3.0)).toDF("k", "v").repartition(2)
        .createOrReplaceTempView("measures")
      val keyed = query("SELECT k, sum(v) FROM measures GROUP BY k")
      assert(IntegralAccumulation(keyed).fastEquals(keyed))
      val joined = query("SELECT a.k, sum(a.v) FROM measures a JOIN measures b" +
        " ON a.k = b.k GROUP BY a.k")
      assert(!IntegralAccumulation(joined).fastEquals(joined))
      val computed = query("SELECT k, sum(v * 2D) FROM measures GROUP BY k")
      assert(!IntegralAccumulation(computed).fastEquals(computed))
      Seq(("abc", 1.0), ("abc", residual), ("abc", -1.0), ("b", 7.0))
        .toDF("k", "v").repartition(3).createOrReplaceTempView("labels")
      val conditional = result("SELECT sum(CASE WHEN startswith(k, 'a') THEN v ELSE 0D END)," +
        " sum(CASE WHEN k = 'abc' THEN v END) FROM labels")
      assert(conditional.getDouble(0) == residual && conditional.getDouble(1) == residual)
      val unsafe = spark.sql("SELECT sum(CASE WHEN cast(k AS INT) = 1 THEN v ELSE 0D END)" +
        " FROM labels").queryExecution.analyzed
      assert(IntegralAccumulation(unsafe).fastEquals(unsafe))
      val excluded = spark.sql("SELECT sum(DISTINCT v), avg(v) FILTER (WHERE v > 0), " +
        "stddev_samp(v) FROM xs").queryExecution.analyzed
      assert(IntegralAccumulation(excluded).fastEquals(excluded))
    } finally {
      spark.stop()
    }
  }
}
