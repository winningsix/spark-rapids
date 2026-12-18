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

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.exchange.PreJoinPartialAggregate
import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec

class PreJoinPartialAggregateSuite extends AnyFunSuite {
  test("partial buffers survive duplicate, missing and null dimension matches") {
    val spark = SparkSession.builder().master("local[2]")
      .config("spark.sql.adaptive.enabled", "false")
      .config("spark.sql.codegen.wholeStage", "false")
      .config("spark.sql.ansi.enabled", "false")
      .config("spark.sql.shuffle.partitions", "2")
      .getOrCreate()
    try {
      import spark.implicits._
      Seq((1, 3), (1, 5), (2, 7), (3, 1), (4, 9)).toDF("fk", "v")
        .createOrReplaceTempView("measures")
      Seq((1, "same"), (1, "same"), (2, "same"), (3, null)).toDF("pk", "name")
        .createOrReplaceTempView("labels")
      spark.sql("SELECT fk, v, cast(v AS DECIMAL(7,2)) price, " +
        "cast(fk AS DECIMAL(7,2)) discount FROM measures")
        .createOrReplaceTempView("sales")
      def query(expr: String, join: String = "INNER") = spark.sql(
        s"""SELECT /*+ BROADCAST(labels) */ name, $expr
           |FROM sales $join JOIN labels ON fk = pk GROUP BY name""".stripMargin)
        .queryExecution.executedPlan
      val original = query("sum(v), count(*), min(v), max(v)")
      val rewritten = PreJoinPartialAggregate(original)
      assert(rewritten.output == original.output)
      assert(rewritten.exists {
        case j: BroadcastHashJoinExec => j.left.isInstanceOf[HashAggregateExec]
        case _ => false
      }, rewritten.treeString)
      assert(PreJoinPartialAggregate(rewritten).fastEquals(rewritten))
      assert(rewritten.executeCollect().toSet == original.executeCollect().toSet)
      val predicates = query("bool_and(v > 2), bool_or(v < 5) FILTER (WHERE v > 3)")
      val booleans = PreJoinPartialAggregate(predicates)
      assert(!booleans.fastEquals(predicates), predicates.treeString)
      assert(booleans.executeCollect().toSet == predicates.executeCollect().toSet)
      val flags = query("bit_and(v), bit_or(v), bit_xor(v), bit_xor(v) FILTER (WHERE v > 4)")
      val combined = PreJoinPartialAggregate(flags)
      assert(!combined.fastEquals(flags), flags.treeString)
      assert(combined.executeCollect().toSet == flags.executeCollect().toSet)
      val decimal = query("sum(price - discount), sum(price + discount)")
      val pushed = PreJoinPartialAggregate(decimal)
      assert(!pushed.fastEquals(decimal), decimal.treeString)
      assert(pushed.executeCollect().toSet == decimal.executeCollect().toSet)
      val weighted = query("sum(v * (v - 1)), max(v + 2147483647)")
      val products = PreJoinPartialAggregate(weighted)
      assert(!products.fastEquals(weighted), weighted.treeString)
      assert(products.executeCollect().toSet == weighted.executeCollect().toSet)
      val capped = query("sum(least(greatest(v, 2), 5)), max(greatest(v, 4L))")
      val bounded = PreJoinPartialAggregate(capped)
      assert(!bounded.fastEquals(capped), capped.treeString)
      assert(bounded.executeCollect().toSet == capped.executeCollect().toSet)
      val widened = query("sum(cast(v AS BIGINT) * v), max(v + 2147483648L)")
      val wideProducts = PreJoinPartialAggregate(widened)
      assert(!wideProducts.fastEquals(widened), widened.treeString)
      assert(wideProducts.executeCollect().toSet == widened.executeCollect().toSet)
      val filtered = query("sum(v) FILTER (WHERE v > 2 AND v < 7), " +
        "count(*) FILTER (WHERE v > 7)")
      val moved = PreJoinPartialAggregate(filtered)
      assert(!moved.fastEquals(filtered), filtered.treeString)
      assert(moved.executeCollect().toSet == filtered.executeCollect().toSet)
      val computed = query("sum(v) FILTER (WHERE v * (v - 1) > 5), " +
        "count(*) FILTER (WHERE coalesce(v, 0) + 2147483648L > 2147483650L)")
      val compared = PreJoinPartialAggregate(computed)
      assert(!compared.fastEquals(computed), computed.treeString)
      assert(compared.executeCollect().toSet == computed.executeCollect().toSet)
      val lists = query("sum(v) FILTER (WHERE v IN (1, 3, NULL)), " +
        "count(*) FILTER (WHERE v NOT IN (1,2,3,4,5,6,7,8,9,10,11))")
      val selected = PreJoinPartialAggregate(lists)
      assert(!selected.fastEquals(lists), lists.treeString)
      assert(selected.executeCollect().toSet == lists.executeCollect().toSet)
      val defaults = query("sum(coalesce(if(v > 3, v, null), fk, 0))")
      val filled = PreJoinPartialAggregate(defaults)
      assert(!filled.fastEquals(defaults), defaults.treeString)
      assert(filled.executeCollect().toSet == defaults.executeCollect().toSet)
      val conditional = query("sum(CASE WHEN v > 5 THEN v WHEN v > 3 THEN 1 END), " +
        "count(if(v < 5, v, null))")
      val preJoined = PreJoinPartialAggregate(conditional)
      assert(!preJoined.fastEquals(conditional), conditional.treeString)
      assert(preJoined.executeCollect().toSet == conditional.executeCollect().toSet)
      Seq(query("sum(v)", "LEFT"), query("sum(pk)"), query("first(v)"),
        query("sum(coalesce(if(v > 3, v, null), pk))"),
        query("sum(coalesce(if(v > 3, v, null), 10 DIV v))"),
        query("bool_and(pk > 2)"), query("bool_or(10 DIV v > 1)"),
        query("bit_or(pk)"), query("bit_xor(10 DIV v)"),
        query("sum(least(v, pk))"), query("sum(greatest(v, 10 DIV v))"),
        query("sum(v * pk)"), query("sum(v + (10 DIV v))"),
        query("sum(CASE WHEN pk > 1 THEN v ELSE 0 END)"),
        query("count(if(v > 5, 10 DIV v, null))"),
        query("sum(v) FILTER (WHERE v IN (1, pk))"),
        query("sum(v) FILTER (WHERE (10 DIV v) NOT IN (1, 2))"),
        query("sum(v) FILTER (WHERE pk > 2)"),
        query("sum(v) FILTER (WHERE v * pk > 2)"),
        query("sum(v) FILTER (WHERE coalesce(10 DIV v, 0) + v > 1)"),
        query("sum(v) FILTER (WHERE 10 DIV v > 2)"),
        query("sum(CAST(v AS DOUBLE))")).foreach {
        plan => assert(PreJoinPartialAggregate(plan).fastEquals(plan))
      }
      spark.conf.set("spark.sql.ansi.enabled", "true")
      Seq("bool_or(v + 2147483647 > 0)", "max(least(v + 2147483647, 5))",
        "count(*) FILTER (WHERE v * 2147483647 > 1)",
        "max(cast(cast(v AS SMALLINT) AS BIGINT))", "max(cast(10 DIV v AS INT))",
        "max(cast(v * 2147483647 AS BIGINT))").foreach { expr =>
        val plan = query(expr)
        assert(PreJoinPartialAggregate(plan).fastEquals(plan), plan.treeString)
      }
      val checkedProduct = query("max(v * 2147483647)")
      assert(PreJoinPartialAggregate(checkedProduct).fastEquals(checkedProduct))
      val checked = query("sum(v), sum(price - discount)")
      assert(PreJoinPartialAggregate(checked).fastEquals(checked))
    } finally {
      spark.stop()
    }
  }
}
