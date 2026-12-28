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

import org.apache.spark.SparkException
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Cast, NamedExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.AggregateExpression
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Expand, Filter, Join, LogicalPlan, Union}
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.execution.exchange.FuseScalarAggregates
import org.apache.spark.sql.types.DecimalType
import org.apache.spark.util.Utils

class FuseScalarAggregatesSuite extends AnyFunSuite {
  test("filtered scalar and cross-joined aggregates preserve empty input and distinct semantics") {
    val dir = Files.createTempDirectory("aggregate-fusion")
    var enabled = false
    val spark = SparkSession.builder().master("local[2]").config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "2")
      .withExtensions(_.injectPreCBORule(_ => (p: LogicalPlan) =>
        if (enabled) FuseScalarAggregates(p) else p))
      .getOrCreate()
    try {
      val path = dir.resolve("fact").toString
      spark.range(100).selectExpr("id k", "if(id % 3 = 0, null, id % 7) v",
        "cast(id as decimal(7,2)) price").write.parquet(path)
      spark.read.parquet(path).createOrReplaceTempView("fact")
      def check(sql: String, scans: Int = 1): Unit = {
        enabled = false
        val original = spark.sql(sql)
        val expected = original.collect().toList
        enabled = true
        val df = spark.sql(sql)
        val plan = df.queryExecution.optimizedPlan
        assert(plan.resolved && plan.output.map(_.dataType) == original.schema.map(_.dataType))
        assert(plan.collectWithSubqueries { case r: LogicalRelation => r }.size == scans, plan)
        assert(FuseScalarAggregates(plan).fastEquals(plan))
        assert(df.collect().toList == expected)
      }
      val keyBuckets = """SELECT a.bucket, a.n, b.s FROM
        |(SELECT coalesce(v, -1L) & 3L bucket, count(*) n FROM fact
        | WHERE k < 50 GROUP BY coalesce(v, -1L) & 3L) a LEFT JOIN
        |(SELECT coalesce(v, -1L) & 3L bucket, sum(k) s FROM fact
        | WHERE k > 95 GROUP BY coalesce(v, -1L) & 3L) b
        |ON a.bucket = b.bucket ORDER BY a.bucket""".stripMargin
      check(keyBuckets)
      check(keyBuckets.replace("LEFT JOIN", "JOIN").replace("coalesce(v, -1L) & 3L", "v & 3L"))
      check(keyBuckets.replace("3L bucket, sum", "7L bucket, sum")
        .replace("3L) b", "7L) b"), scans = 2)
      check(keyBuckets.replace("coalesce(v, -1L) & 3L", "v & 3L")
        .replace("a.bucket = b.bucket", "a.bucket <=> b.bucket"))
      val timeBuckets = keyBuckets.replace("coalesce(v, -1L) & 3L", "v DIV 2L")
      check(timeBuckets)
      check(timeBuckets.replace("LEFT JOIN", "JOIN"))
      check(timeBuckets.replace("a.bucket = b.bucket", "a.bucket <=> b.bucket"))
      check(timeBuckets.replace("2L bucket, sum", "3L bucket, sum")
        .replace("2L) b", "3L) b"), scans = 2)
      check(timeBuckets.replace("2L", "-1L"), scans = 2)
      check(timeBuckets.replace("2L", "(k + 1L)"), scans = 2)
      check(timeBuckets.replace("v DIV", "(v DIV (k + 1L)) DIV"), scans = 2)
      val periodsByBucket = """SELECT a.hour, a.band, a.n, b.s FROM
        |(SELECT k DIV 10L hour, v & 3L band, count(*) n FROM fact
        | WHERE k < 90 GROUP BY k DIV 10L, v & 3L) a LEFT JOIN
        |(SELECT v & 3L band, k DIV 10L hour, sum(k) s FROM fact
        | WHERE k > 15 GROUP BY v & 3L, k DIV 10L) b
        |ON a.hour = b.hour AND a.band <=> b.band ORDER BY a.hour, a.band""".stripMargin
      check(periodsByBucket)
      check(periodsByBucket.replace("LEFT JOIN", "JOIN"))
      check(periodsByBucket.replace("a.hour = b.hour AND a.band <=> b.band",
        "a.hour = b.band AND a.band <=> b.hour"), scans = 2)
      check(periodsByBucket.replace("v & 3L band, k", "v & 7L band, k")
        .replace("BY v & 3L, k", "BY v & 7L, k"), scans = 2)
      val filteredBuckets = periodsByBucket.replace("k < 90", "(v & 1L) = 0L")
        .replace("k > 15", "1L < (k DIV 20L)")
      check(filteredBuckets)
      check(filteredBuckets.replace("LEFT JOIN", "JOIN"))
      check(filteredBuckets.replace("(v & 1L)", "(coalesce(v, 0L) & 1L)"))
      val conditionalRanges = periodsByBucket
        .replace("k < 90", "coalesce(v & 3L, 0L) < 2L")
        .replace("k > 15", "1L <= if(v IS NULL, 2L, k DIV 20L)")
      check(conditionalRanges)
      check(conditionalRanges.replace("LEFT JOIN", "JOIN"))
      check(conditionalRanges.replace("coalesce(v & 3L, 0L) < 2L",
        "CASE WHEN v IS NULL THEN 0L ELSE v END <> 2L"))
      // Comparing an INT conditional with the BIGINT key widens the conditional.
      check(conditionalRanges.replace("coalesce(v & 3L, 0L) < 2L",
        "if(v IS NULL, 20, 50) < k"))
      check(conditionalRanges.replace("coalesce(v & 3L, 0L)",
        "k > 0 AND coalesce(v, 100L DIV k)"), scans = 2)
      check(filteredBuckets.replace("1L < (k DIV 20L)", "k > 0 AND (100L DIV k) > 1L"),
        scans = 2)
      check(filteredBuckets.replace("1L < (k DIV 20L)",
        "k > 0 AND ((100L DIV k) & 1L) = 0L"), scans = 2)
      val bucketLists = periodsByBucket.replace("k < 90", "(v & 3L) IN (1L, 2L, NULL)")
        .replace("k > 15", "(k DIV 5L) NOT IN (0L,1L,2L,3L,4L,5L,6L,7L,8L,9L,10L)")
      check(bucketLists)
      check(bucketLists.replace("LEFT JOIN", "JOIN"))
      check(bucketLists.replace("(v & 3L)", "(coalesce(v, 1L) & 3L)"))
      val defaults = bucketLists.replace("(v & 3L)", "coalesce(v, 1L)")
        .replace("(k DIV 5L)", "if(v IS NULL, 12L, k DIV 5L)")
      check(defaults)
      check(defaults.replace("LEFT JOIN", "JOIN"))
      check(defaults.replace("coalesce(v, 1L)", "CASE WHEN v IS NULL THEN k ELSE v END"))
      // The guard only protects the division on rows from the original branch.
      check(defaults.replace("coalesce(v, 1L)", "k > 0 AND coalesce(v, 100L DIV k)"), scans = 2)
      check(bucketLists.replace("(k DIV 5L)", "k > 0 AND (100L DIV k)"), scans = 2)
      check(bucketLists.replace("1L, 2L, NULL", "1L, k, NULL"), scans = 2)
      val bucketLookups = """SELECT a.bucket, a.n, b.s FROM
        |(SELECT v & 3L bucket, count(*) n FROM fact f LEFT SEMI JOIN
        | (SELECT v FROM fact WHERE k < 5) d ON f.v <=> d.v
        | GROUP BY v & 3L) a LEFT JOIN
        |(SELECT v & 3L bucket, sum(k) s FROM fact f LEFT ANTI JOIN
        | (SELECT v FROM fact WHERE k > 97) d ON f.v = d.v
        | GROUP BY v & 3L) b ON a.bucket <=> b.bucket ORDER BY a.bucket""".stripMargin
      check(bucketLookups, scans = 2)
      check(bucketLookups.replace("LEFT ANTI", "LEFT SEMI"), scans = 2)
      check(bucketLookups.replace("k > 97", "k > 100"), scans = 2)
      check(bucketLookups.replace("3L bucket, sum", "7L bucket, sum")
        .replace("3L) b", "7L) b"), scans = 4)
      check(bucketLookups.replace("f.v = d.v", "f.k = d.v"), scans = 4)
      val flags = keyBuckets.replace("coalesce(v, -1L) & 3L", "(v < 3)")
      check(flags)
      check(flags.replace("LEFT JOIN", "JOIN"))
      check(flags.replace("a.bucket = b.bucket", "a.bucket <=> b.bucket"))
      check(flags.replace("(v < 3)", "(v < 3 OR k > 97)"))
      check(flags.replace("(v < 3) bucket, sum", "(v < 2) bucket, sum")
        .replace("(v < 3)) b", "(v < 2)) b"), scans = 2)
      check(flags.replace("(v < 3)", "(10 / (k + 1) < 3)"), scans = 2)
      val bucketLabels = keyBuckets.replace("coalesce(v, -1L) & 3L",
        "CASE WHEN v < 3 THEN 'low' WHEN v >= 3 THEN 'high' END")
      check(bucketLabels.replace("LEFT JOIN", "JOIN"))
      check(bucketLabels.replace("a.bucket = b.bucket", "a.bucket <=> b.bucket"))
      check(bucketLabels.replace("'high' END bucket, sum", "'other' END bucket, sum")
        .replace("'high' END) b", "'other' END) b"), scans = 2)
      check(bucketLabels.replace("'low'", "collate('low', 'UTF8_LCASE')"), scans = 2)
      check(keyBuckets.replace("coalesce(v, -1L) & 3L", "price * 0.01"))
      check(keyBuckets.replace("coalesce(v, -1L) & 3L",
        "price * CAST(0.01 AS DECIMAL(15,2))"), scans = 2)
      val unionRanges = """(SELECT k, v FROM fact WHERE k < 50 OR v IS NULL
        |UNION ALL SELECT k, v FROM fact WHERE k > 25 AND v < 5
        |UNION ALL SELECT k, v FROM fact WHERE v IS NULL) u""".stripMargin
      val extrema = "SELECT count(DISTINCT k), min(v), max(v) FROM "
      check(extrema + unionRanges)
      check("SELECT v, min(k), bit_or(k), bit_and(k) FROM " + unionRanges +
        " GROUP BY v ORDER BY v")
      check("SELECT DISTINCT v FROM " + unionRanges + " ORDER BY v")
      check(extrema + unionRanges.replace("v IS NULL", "k < 0").replace("k < 50", "k < 0")
        .replace("k > 25", "k < 0"))
      check("SELECT count(*), min(k) FROM " + unionRanges)
      check("SELECT v, count(*), count(k, v), count(DISTINCT k) FROM " + unionRanges +
        " GROUP BY v ORDER BY v")
      // Disjoint filters admit each input row once, even when the range
      // key is absent from the projection and projected values repeat.
      val periods = """SELECT v, sum(price), min(price), count(*) FROM (
        |SELECT v, price FROM fact WHERE k < 20
        |UNION ALL SELECT v, price FROM fact WHERE k >= 20 AND k < 40
        |UNION ALL SELECT v, price FROM fact WHERE k >= 60) u GROUP BY v ORDER BY v""".stripMargin
      check(periods)
      check(periods.replace("k < 20", "k <= 20"), scans = 3)
      check(periods.replace("k >= 60", "k < 20"), scans = 3)
      check(periods.replace("k >= 60", "v >= 60"), scans = 3)
      check(periods.replace("k < 20", "v IN (1, 4, NULL)")
        .replace("k >= 20 AND k < 40", "v IN (2, 5)").replace("k >= 60", "v = 3"))
      val repeatedBranches = """(SELECT v FROM fact WHERE k < 20
        |UNION ALL SELECT v FROM fact WHERE k < 20
        |UNION ALL SELECT v FROM fact WHERE k < 30) u""".stripMargin
      check("SELECT count(*), count(v), max(v) FROM " + repeatedBranches)
      check("SELECT count(*) FROM " + repeatedBranches)
      check("SELECT count(*), count(v) FROM " + repeatedBranches.replace("k <", "k + 1 <"),
        scans = 3)
      check("SELECT count(*), count(v) FROM " + repeatedBranches.replaceAll("k < [0-9]+", "k < 0"))
      check("SELECT count(*) FILTER (WHERE v < 3) FROM " + repeatedBranches)
      val filteredCounts = "SELECT count(*) FILTER (WHERE v IS NULL), " +
        "count(k, v) FILTER (WHERE k > 30), min(k) FILTER (WHERE v < 3), " +
        "bit_or(k) FILTER (WHERE v IS NOT NULL), count(*) FROM "
      check(filteredCounts + unionRanges)
      check(filteredCounts + unionRanges + " GROUP BY v ORDER BY v")
      check("SELECT count(*) FILTER (WHERE v < 3) FROM " +
        repeatedBranches.replaceAll("k < [0-9]+", "k < 0"))
      check("SELECT count(*) FILTER (WHERE v % 2 = 0) FROM " + repeatedBranches, scans = 3)
      val unionAnsi = spark.conf.get("spark.sql.ansi.enabled")
      try {
        spark.conf.set("spark.sql.ansi.enabled", "true")
        check("SELECT sum(k), max(v) FROM " + unionRanges, scans = 3)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        check("SELECT sum(k), sum(v), count(*), max(v) FROM " + unionRanges)
        check("SELECT v, sum(k), sum(v) FROM " + unionRanges + " GROUP BY v ORDER BY v")
        check("SELECT sum(v) FROM " + repeatedBranches)
        check("SELECT sum(v) FROM " + repeatedBranches.replaceAll("k < [0-9]+", "k < 0"))
        check("SELECT sum(v) FROM " + repeatedBranches.replaceAll("k < [0-9]+", "v IS NULL"))
        check("SELECT sum(DISTINCT v) FROM " + repeatedBranches, scans = 3)
        check("SELECT sum(v) FILTER (WHERE v < 3) FROM " + repeatedBranches)
        check("SELECT v, sum(k) FILTER (WHERE v < 3), count(*) FILTER (WHERE v > 4) FROM " +
          unionRanges + " GROUP BY v ORDER BY v")
        // Duplicate build keys produce several pairs per probe, and each
        // pair can satisfy both branches. Keep the two filters correlated.
        val pairs = """SELECT a.v, b.k FROM fact a JOIN fact b ON a.v = b.v
          |WHERE a.k < 60 AND b.k > 30 UNION ALL
          |SELECT a.v, b.k FROM fact a JOIN fact b ON a.v = b.v
          |WHERE a.k > 20 AND b.k < 80""".stripMargin
        val totals = "SELECT v, count(*), sum(k), min(k) FROM "
        def checkPairs(sql: String, scans: Int): Unit =
          check(totals + s"($sql) u GROUP BY v ORDER BY v", scans)
        checkPairs(pairs, scans = 2)
        checkPairs(pairs.replace("a.v = b.v", "a.v <=> b.v"), scans = 2)
        checkPairs(pairs.replaceFirst("a.v = b.v", "a.v = b.k"), scans = 4)
        checkPairs(pairs.replaceFirst("a.v, b.k", "a.v, a.k"), scans = 4)
        val outer = pairs.replace("JOIN", "LEFT JOIN").replace("AND b.k > 30", "")
          .replace("AND b.k < 80", "")
        checkPairs(outer, scans = 2)
        checkPairs(outer.replace("a.v = b.v", "a.v <=> b.v"), scans = 2)
        // A build filter can turn a match into a null-extended row. Share
        // it only when both branches enforce the same restriction.
        val limited = outer.replace("ON a.v = b.v", "ON a.v = b.v AND b.k < 5")
        checkPairs(limited, scans = 2)
        checkPairs(limited.replaceFirst("b.k < 5", "b.k < 3"), scans = 4)
        checkPairs(outer.replaceFirst("a.v = b.v", "a.k = b.k"), scans = 4)
        checkPairs(outer.replace("WHERE", "WHERE b.k IS NULL AND"), scans = 2)
        // The second lookup can multiply a match or preserve a null from
        // the first lookup. Neither build restriction may differ by branch.
        val chain = limited.replace("a.v, b.k", "a.v, c.k")
          .replace("WHERE", "LEFT JOIN fact c ON b.v = c.v AND c.k < 12 WHERE")
        checkPairs(chain, scans = 3)
        checkPairs(chain.replace("WHERE", "WHERE c.k IS NULL AND"), scans = 3)
        checkPairs(chain.replace("b.v = c.v", "b.v <=> c.v"), scans = 3)
        checkPairs(chain.replaceFirst("b.k < 5", "b.k < 3"), scans = 6)
        checkPairs(chain.replaceFirst("c.k < 12", "c.k < 8"), scans = 6)
        // A required lookup can multiply rows with no optional match.
        // The null-safe case can also match a null-extended lookup key.
        val mixed = limited.replace("WHERE", "JOIN fact c ON a.v = c.v WHERE")
        checkPairs(mixed, scans = 3)
        checkPairs(mixed.replace("WHERE", "WHERE b.k IS NULL AND"), scans = 3)
        checkPairs(mixed.replace("a.v = c.v", "b.v <=> c.v"), scans = 3)
        checkPairs(mixed.replaceFirst("b.k < 5", "b.k < 3"), scans = 6)
        checkPairs(mixed.replaceFirst("a.v = c.v", "a.v = c.k"), scans = 6)
        // Both branches compute the same group and measure after null extension.
        // The masks still need a.k even though neither branch projects it.
        val computed = mixed.replace("a.v, b.k",
          "coalesce(b.v, -1L) AS v, greatest(b.k, a.v) AS k")
        checkPairs(computed, scans = 3)
        checkPairs(computed.replaceFirst("-1L", "-2L"), scans = 6)
        checkPairs(computed.replaceFirst("b.k, a.v", "a.k, a.v"), scans = 6)
        checkPairs(computed.replace("a.v) AS k", "a.v) + 1 AS k"), scans = 6)
        // The third table contributes duplicate matches and a branch filter
        // on a column that is absent from the union output.
        val triples = pairs.replace("WHERE", "JOIN fact c ON b.v = c.v WHERE")
          .replace("a.k < 60", "c.k < 40 AND a.k < 60")
          .replace("a.k > 20", "c.k > 10 AND a.k > 20")
        checkPairs(triples, scans = 3)
        checkPairs(triples.replace(".v = ", ".v <=> "), scans = 3)
        checkPairs(triples.replaceFirst("b.v = c.v", "a.k = c.k"), scans = 6)
        checkPairs(triples.replaceFirst("a.v = b.v", "a.k = b.k"), scans = 6)
        // A membership test can filter a probe but must never multiply it.
        // Different build filters cannot be replaced by a single lookup.
        Seq("LEFT SEMI", "LEFT ANTI").foreach { kind =>
          val lookup = pairs.replace("WHERE",
            s"$kind JOIN (SELECT v FROM fact WHERE k < 5) c ON b.v <=> c.v WHERE")
          checkPairs(lookup, scans = 3)
          checkPairs(lookup.replaceFirst("k < 5", "k < 2"), scans = 6)
        }
        // Widen the input before multiplying, even when every branch matches.
        val limits = dir.resolve("limits").toString
        spark.range(2).selectExpr("id k", "2147483647 i", "9223372036854775807L n")
          .write.parquet(limits)
        spark.read.parquet(limits).createOrReplaceTempView("limits")
        check("""SELECT sum(i), sum(n) FROM (SELECT i, n FROM limits WHERE k >= 0
          |UNION ALL SELECT i, n FROM limits WHERE k < 2) u""".stripMargin)
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", unionAnsi)
      }
      check(extrema + unionRanges.replaceFirst("SELECT k, v", "SELECT v, k"), scans = 3)
      check(extrema + unionRanges.replace("v < 5", "v % 4 < 2"), scans = 3)

      // An exact widening preserves distinct tuples, including null exclusion.
      val widePrice = "cast(price as decimal(38,18))"
      val distinctPrice = s"SELECT count(DISTINCT $widePrice) FROM fact"
      check(distinctPrice)
      check(distinctPrice + " WHERE k < 0")
      val pricePairs = s"SELECT k % 3 g, count(DISTINCT $widePrice, v), count(*) FROM fact " +
        "GROUP BY k % 3 ORDER BY g"
      check(pricePairs)
      def distinctTypes(sql: String): Seq[DecimalType] = {
        spark.sql(sql).queryExecution.optimizedPlan.collect {
          case a: Aggregate => a.aggregateExpressions.flatMap(_.collect {
            case e: AggregateExpression if e.isDistinct =>
              e.aggregateFunction.children.map(_.dataType).collect { case d: DecimalType => d }
          }.flatten)
        }.flatten
      }
      assert(distinctTypes(distinctPrice) == Seq(DecimalType(7, 2)))
      assert(distinctTypes(pricePairs) == Seq(DecimalType(7, 2)))
      // A distinct sum still needs the original key and must share it with count.
      val sharedPrice = s"SELECT count(DISTINCT $widePrice), sum(DISTINCT $widePrice) FROM fact"
      check(sharedPrice)
      assert(distinctTypes(sharedPrice) == Seq.fill(2)(DecimalType(38, 18)))
      val rounded = distinctPrice.replace("decimal(38,18)", "decimal(30,0)")
      check(rounded)
      assert(distinctTypes(rounded) == Seq(DecimalType(30, 0)))
      val overflow = distinctPrice.replace("decimal(38,18)", "decimal(22,18)")
      assert(distinctTypes(overflow) == Seq(DecimalType(22, 18)))

      // Duplicate build keys and repeated nulls must contribute only one bit.
      val labels = dir.resolve("labels").toString
      spark.range(200).selectExpr("id % 100 id", "cast(id % 2 as string) label")
        .write.parquet(labels)
      spark.read.parquet(labels).createOrReplaceTempView("labels")
      def distinctBranch(name: String, filter: String): String = {
        val path = dir.resolve(name).toString
        spark.table("fact").filter(filter).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView(name)
        s"(SELECT DISTINCT label, v FROM $name JOIN labels ON k = id)"
      }
      val firstSet = distinctBranch("probe1", "price < 50")
      val secondSet = distinctBranch("probe2", "price >= 40 AND (v IS NULL OR v < 3)")
      val thirdSet = distinctBranch("probe3", "price >= 70 AND v >= 4")
      val emptySet = distinctBranch("probe4", "price > 100")
      // A broadcast semi join can be pushed below DISTINCT on small fixtures.
      val threshold = "spark.sql.autoBroadcastJoinThreshold"
      val originalThreshold = spark.conf.get(threshold)
      spark.conf.set(threshold, -1)
      Seq("INTERSECT", "EXCEPT").foreach { op =>
        val query = s"($firstSet $op $secondSet) EXCEPT $thirdSet ORDER BY label, v"
        check(query, 4)
        val plan = spark.sql(query).queryExecution.optimizedPlan
        assert(plan.toString.contains("_set_mask") && plan.collect {
          case j: Join => j
        }.size == 1, plan)
        check(query.replace(thirdSet, emptySet), 4)
        check(query.replace("labels ON k", "(SELECT * FROM labels WHERE id < 30) d ON k")
          .replaceFirst("id < 30", "id < 20"), 6)
      }

      check(s"""SELECT x.label, x.v FROM $firstSet x LEFT ANTI JOIN $secondSet y
        |ON x.label = y.label AND x.v = y.v ORDER BY x.label, x.v""".stripMargin, 4)
      spark.conf.set(threshold, originalThreshold)

      def rangeQuery(bounds: (Int, Int)*): String = bounds.zipWithIndex.map {
        case ((lo, hi), i) =>
          s"""(SELECT count(DISTINCT v) d$i, count(v) c$i, avg(price) p$i FROM fact
            |WHERE k BETWEEN $lo AND $hi AND (v < 5 OR k = 0)) t$i""".stripMargin
      }.mkString("SELECT * FROM ", " CROSS JOIN ", "")

      // Include gaps, reversed order, a range with a null key and absent ranges.
      val buckets = rangeQuery(40 -> 54, 0 -> 0, 120 -> 130, 3 -> 24)
      check(buckets)
      assert(spark.sql(buckets).queryExecution.optimizedPlan.toString.contains("_range_id"))
      check(rangeQuery(101 -> 110, 111 -> 120))
      val overlapping = rangeQuery(0 -> 29, 29 -> 60)
      check(overlapping)
      assert(!spark.sql(overlapping).queryExecution.optimizedPlan.toString.contains("_range_id"))

      def categories(filters: String*): String = filters.zipWithIndex.map {
        case (filter, i) =>
          s"""(SELECT count(DISTINCT v) d$i, count(v) c$i, avg(price) p$i FROM fact
            |WHERE $filter) t$i""".stripMargin
      }.mkString("SELECT * FROM ", " CROSS JOIN ", "")
      // Adjacent ranges can share an endpoint when exactly one includes it.
      val adjacent = categories("k >= 70", "k < 10", "k >= 10 AND k <= 20",
        "k > 20 AND k < 70 AND v < 4")
      check(adjacent)
      assert(spark.sql(adjacent).queryExecution.optimizedPlan.toString.contains("_range_id"))
      check(categories("k < -1", "k > 100"))
      check(categories("v < 2", "v >= 2 AND v < 4", "v > 5"))
      Seq(categories("k <= 20", "k >= 20"), categories("v < 2", "k >= 2"),
        categories("k < 9223372036854775807L", "k > -9223372036854775808L")).foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }
      val lists = categories("k IN (2, 4, 6, NULL) AND v < 3", "k = 3",
        "k IN (1, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23)", "k IN (101, 102)")
      check(lists)
      assert(spark.sql(lists).queryExecution.optimizedPlan.toString.contains("_range_id"))
      check(categories("k IN (100, 102)", "k = 101"))
      Seq("k IN (3, 4)", "v IN (1, 2)", "k NOT IN (1, 2)").foreach { other =>
        val unsafe = categories("k IN (2, 4, 6)", other)
        check(unsafe)
        assert(!spark.sql(unsafe).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }

      def filteredBands(filters: String*): String = filters.zipWithIndex.flatMap {
        case (filter, i) => Seq(s"count(DISTINCT v) FILTER (WHERE $filter) d$i",
          s"count(v) FILTER (WHERE $filter) n$i", s"avg(price) FILTER (WHERE $filter) a$i")
      }.mkString("SELECT ", ", ", " FROM fact")
      val filteredRanges = filteredBands("k > 50 AND k <= 100", "k < 1 AND v IS NULL",
        "k >= 1 AND k < 40", "k > 100 AND k <= 120")
      Seq(filteredRanges, filteredBands("v < 2", "v >= 4"),
        filteredBands("k < 0", "k >= 100")).foreach { sql =>
        check(sql)
        assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }
      Seq(filteredBands("k <= 20", "k >= 20"),
        filteredRanges.replace("SELECT ", "SELECT count(*), "),
        filteredRanges.replace("avg(price) FILTER (WHERE k > 50 AND k <= 100)",
          "count(*) FILTER (WHERE k > 50 AND k <= 100)"),
        filteredBands("k < 20", "k >= 20") + " GROUP BY k ORDER BY k").foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }

      def conditionalBands(filters: String*): String = filters.zipWithIndex.flatMap {
        case (filter, i) => Seq(s"count(DISTINCT CASE WHEN $filter THEN v END) d$i",
          s"count(if($filter, v, null)) n$i", s"avg(if($filter, price, null)) a$i")
      }.mkString("SELECT ", ", ", " FROM fact")
      val bandsSql = conditionalBands("k < 20", "k >= 30")
      Seq(bandsSql, conditionalBands("v < 2", "v >= 4"),
        bandsSql.replace("CASE WHEN k < 20 THEN v END", "if(k < 20, v, null)"),
        conditionalBands("k < 0", "k >= 100"),
        bandsSql.replace("count(if(k < 20, v, null))", "count(v) FILTER (WHERE k < 20)")
      ).foreach { sql =>
        check(sql)
        assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }
      Seq(conditionalBands("k <= 20", "k >= 20"),
        bandsSql.replace("THEN v END", "THEN v ELSE 0 END"),
        bandsSql.replace("THEN v END", "THEN v END, k"),
        bandsSql.replace("price, null", "price, 0")).foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }

      // A key in the gap still has a result, even if no measure accepts any of
      // its rows. The null group can also span several qualifying ranges.
      def groupedBands(sql: String, keys: String): String =
        sql.replace("SELECT ", s"SELECT $keys, ") + s" GROUP BY $keys ORDER BY $keys"
      Seq(groupedBands(bandsSql, "v"), groupedBands(filteredRanges, "v, k"),
        groupedBands(conditionalBands("k < 0", "k >= 100"), "v"),
        groupedBands(filteredBands("v < 2", "v >= 4"), "v"),
        groupedBands(bandsSql.replace("FROM fact", "FROM fact WHERE k < 0"), "v")
      ).foreach { sql =>
        check(sql)
        assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }
      Seq(groupedBands(conditionalBands("k <= 20", "k >= 20"), "v"),
        groupedBands(bandsSql.replace("SELECT ", "SELECT count(*), "), "v"),
        groupedBands(bandsSql, "k + 1")).foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }

      // A value can qualify at several thresholds, possibly on different rows.
      // Ordinary counts still include duplicates and rows with null tuple fields.
      val cumulative = """SELECT count(*) n, count(DISTINCT if(k < 60, v, null)) early,
        |count(DISTINCT v) FILTER (WHERE k <= 20) earlier,
        |count(v) FILTER (WHERE k > 10) present FROM fact""".stripMargin
      val lower = cumulative.replace("k < 60", "k >= 60").replace("k <= 20", "k > 20")
      val nullableBound = cumulative.replace("if(k < 60, v", "if(v < 3, k")
        .replace("DISTINCT v) FILTER (WHERE k <= 20", "DISTINCT k) FILTER (WHERE v <= 1")
      Seq(cumulative, lower, cumulative + " WHERE k < 0", nullableBound,
        nullableBound + " WHERE v IS NULL", groupedBands(lower, "v"),
        groupedBands(cumulative, "price, v"), groupedBands(nullableBound, "price"),
        groupedBands(cumulative + " WHERE k < 0", "v"),
        groupedBands(cumulative.replace("k < 60", "k < 0").replace("k <= 20", "k <= -1"), "v")
      ).foreach { sql =>
        check(sql)
        assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_bound"))
      }
      // The same value can occur on both sides of a gap. Neither extremum
      // alone is sufficient, and a null key qualifies in neither direction.
      val mixedBounds = cumulative.replace("k < 60", "k > 60")
      val sharedRange = cumulative.replace("k <= 20", "k >= 20")
      val mixedNulls = nullableBound.replace("v < 3", "v > 3")
      Seq(mixedBounds, sharedRange, mixedBounds + " WHERE k < 0", mixedNulls + " WHERE v IS NULL",
        groupedBands(mixedBounds, "v"), groupedBands(mixedNulls, "price")).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("min(") && plan.contains("max("))
      }
      // A bound on either the distinct value or a grouping key needs no extremum.
      Seq(cumulative.replace("k < 60", "v < 5").replace("k <= 20", "v <= 2"),
        groupedBands(cumulative, "k"), groupedBands(mixedBounds, "k")).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && !plan.contains("_tuple_bound"))
      }
      // Different rows can witness each alternative, even on different columns.
      // An unfiltered count also includes values with no qualifying row.
      val alternatives = cumulative.replace("k < 60", "k < 2 OR price >= 97.00")
        .replace("k <= 20", "price > 95.00 OR k <= 1 OR v < 2")
        .replace("count(*) n", "count(*) n, count(DISTINCT v) total")
      Seq(alternatives, alternatives + " WHERE k < 0", groupedBands(alternatives, "k"),
        groupedBands(alternatives, "v"), cumulative.replace("k < 60", "v < 4"),
        nullableBound.replace("v < 3", "v < 3 OR price > 50.00") + " WHERE v IS NULL"
      ).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("_tuple_bound"))
      }
      // Only the rows passing the common predicate may witness a bound.
      // A value with no such row must still count in the unfiltered total.
      val guardedBounds = cumulative.replace("k < 60", "price > 50.00 AND k < 60")
        .replace("k <= 20", "k <= 20 AND price > 50.00")
        .replace("count(*) n", "count(*) n, count(DISTINCT v) total")
      Seq(guardedBounds, guardedBounds + " WHERE k < 0", groupedBands(guardedBounds, "k"),
        guardedBounds.replace("price > 50.00", "v IS NULL"),
        guardedBounds.replace("k < 60", "(k < 60 OR v >= 2)"),
        guardedBounds.replace("price > 50.00", "k > 30 AND price IS NOT NULL")
      ).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("_tuple_bound"))
      }
      // Each count can test its own grouping key or distinct value. A shared
      // guard must still have a matching row when all other terms use keys.
      val valueBounds = cumulative.replace("k < 60", "v <= 3 AND k < 60")
        .replace("k <= 20", "k <= 20 AND v > 1")
      val groupBounds = cumulative.replace("k < 60", "price > 50.00 AND (k < 60 OR k > 90)")
        .replace("k <= 20", "price IS NULL AND k <= 20")
      val guardedKeys = valueBounds.replace("k < 60", "price > 50.00 AND k < 60")
        .replace("k <= 20", "price > 50.00 AND k <= 20")
      Seq(valueBounds, valueBounds + " WHERE k < 0", groupedBands(groupBounds, "price"),
        groupedBands(guardedKeys, "k"), groupedBands(guardedKeys, "price")
      ).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("_tuple_bound"))
      }
      val mixedMeasures = cumulative.replace("count(*)",
        "min(price) FILTER (WHERE v IS NULL), max(v), count(*)")
      Seq(mixedMeasures, mixedMeasures + " WHERE k < 0", groupedBands(mixedMeasures, "v"))
        .foreach { sql =>
          check(sql)
          assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_bound"))
        }
      // Keep incomplete tuples for ordinary counts, but exclude them from
      // every distinct count. Both conditional fields must match on one row.
      val tupleBounds = """SELECT count(*) n, count(DISTINCT v, price) total,
        |count(DISTINCT if(k < 60, v, null), price) early,
        |count(DISTINCT v, price) FILTER (WHERE k <= 20) earlier FROM fact""".stripMargin
      val guardedTuples = tupleBounds.replace(", price) early", ", if(v > 1, price, null)) early")
        .replace("WHERE k <= 20", "WHERE v > 1 AND k <= 20")
      Seq(tupleBounds, tupleBounds + " WHERE v IS NULL", tupleBounds + " WHERE k < 0",
        tupleBounds.replace("v, price", "v, price, v").replace("null), price", "null), price, v"),
        groupedBands(tupleBounds, "price"), guardedTuples, groupedBands(guardedTuples, "v"),
        tupleBounds.replace("v, price", "price, v").replace("if(k < 60, v, null), price",
          "price, CASE WHEN k < 60 THEN v END")
      ).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("_tuple_bound"))
      }
      // The same value occurs both below and above a narrow interval
      // without necessarily occurring inside it. Never combine two witnesses.
      val windows = cumulative.replace("k < 60", "k BETWEEN 10 AND 11")
        .replace("k <= 20", "price BETWEEN 11.00 AND 13.00")
      val tupleWindows = tupleBounds.replace("k < 60", "k IN (1, 3, 7)")
        .replace("k <= 20", "k BETWEEN 3 AND 9")
      val allBits = (0 until 32).map { i =>
        s"count(DISTINCT if(k BETWEEN $i AND ${i + 1}, v, null))"
      }.mkString("SELECT ", ", ", " FROM fact")
      Seq(windows, windows + " WHERE k < 0", groupedBands(windows, "v"),
        tupleWindows, tupleWindows + " WHERE v IS NULL", allBits).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan.toString
        assert(!plan.contains("Expand") && plan.contains("_tuple_mask"))
      }
      // A matching price can occur only with a null v. It still contributes to
      // the price count, but never to the pair count. Exercise both key orders.
      val nestedKeys = """SELECT count(*) n, count(DISTINCT v, price) pairs,
        |count(DISTINCT if(k BETWEEN 0 AND 10, price, null)) prices,
        |count(DISTINCT v, price) FILTER (WHERE k BETWEEN 4 AND 12) matched,
        |min(k), max(price), count(v) FILTER (WHERE k < 8) FROM fact""".stripMargin
      val nestedBounds = cumulative.replace("if(k < 60, v, null)", "if(k < 60, v, null), k")
      Seq(nestedKeys, nestedKeys + " WHERE v IS NULL", nestedKeys + " WHERE k < 0",
        nestedKeys.replace("v, price)", "price, v)"), groupedBands(nestedKeys, "v"),
        groupedBands(nestedKeys, "price"), nestedBounds,
        nestedBounds.replace("v, null), k", "v, null), k, price")
      ).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan
        assert(!plan.exists(_.isInstanceOf[Expand]))
        assert(plan.collect { case a: Aggregate => a }.size == 3, plan)
      }
      val cumulativeSum = mixedMeasures.replace("count(*)", "sum(k) FILTER (WHERE v > 2)")
      Seq(cumulative.replace("DISTINCT v)", "DISTINCT k)"),
        cumulative.replace("k < 60", "k + 1 < 60"),
        alternatives.replace("k < 2 OR", "k < 2 AND"),
        alternatives.replace("price > 95.00", "price = 95.00"),
        cumulative.replace("count(*)", "avg(price)"),
        nestedBounds.replace("DISTINCT v)", "DISTINCT price)")
      ).foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_bound"))
      }

      def unionTotals(filters: String*): String = filters.zipWithIndex.map {
        case (filter, i) =>
          s"""SELECT $i tag, count(DISTINCT v) d, count(v) n, avg(price) p FROM fact
            |WHERE $filter""".stripMargin
      }.mkString(" UNION ALL ") + " ORDER BY tag"

      // Restore one row per branch, including empty ranges and all-null measures.
      val rangeUnion = unionTotals("k >= 100", "k < 1", "k >= 1 AND k < 100 AND v < 4")
      check(rangeUnion)
      assert(spark.sql(rangeUnion).queryExecution.optimizedPlan.toString.contains("_range_id"))
      check(unionTotals("k < 0", "k >= 100"))
      check(unionTotals("v IN (2, 4)", "v IN (1, 3)", "v = 0"))
      check(unionTotals("k < 40", "k >= 40").replace(" UNION ALL ",
        " HAVING count(v) > 0 UNION ALL "))
      check(unionTotals("k <= 40", "k >= 40"), scans = 2)
      check(unionTotals("k < 40", "v >= 4"), scans = 2)

      // Decimal bounds advance by a unit of the declared scale, not a whole number.
      val prices = unionTotals("price > 20.01", "price <= 19.99",
        "price > 19.99 AND price <= 20.01")
      check(prices)
      assert(spark.sql(prices).queryExecution.optimizedPlan.toString.contains("_range_id"))
      check(unionTotals("price < -0.01", "price >= -0.01 AND price < 0.00"))
      check(unionTotals("price <= 20.00", "price >= 20.00"), scans = 2)
      check(unionTotals("price < 20.01", "price > 19.99"), scans = 2)

      // No single key separates all pairs. The first branch has no price bound,
      // and rows with a null v can only qualify for that first branch.
      val regions = Seq("k < 10", "k >= 10 AND price >= 40.00 AND v >= 3",
        "k >= 10 AND price < 40.00 AND v < 5", "k >= 10 AND price >= 40.00 AND v < 3")
      Seq(unionTotals(regions: _*), categories(regions.reverse: _*)).foreach { sql =>
        check(sql)
        assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_range_id"))
      }
      // The shared corner (40.00, 5) must contribute to both matching summaries.
      check(unionTotals("price <= 40.00 AND v <= 5", "price > 40.00 AND v < 5",
        "price >= 40.00 AND v >= 5"), scans = 3)

      def counts(lo: Int, hi: Int): String =
        s"""SELECT count(DISTINCT v) d, count(v) n, count(*) rows_seen,
          |min(k) first_key FROM fact WHERE k BETWEEN $lo AND $hi""".stripMargin
      val shared = s"SELECT * FROM (${counts(0, 40)}) a CROSS JOIN (${counts(20, 60)}) b"
      check(shared)
      assert(spark.sql(shared).queryExecution.optimizedPlan.toString.contains("_tuple_count"))
      check(s"SELECT * FROM (${counts(0, 0)}) a CROSS JOIN (${counts(101, 110)}) b")
      check(s"SELECT * FROM (${counts(101, 120)}) a CROSS JOIN (${counts(102, 130)}) b")
      check("""SELECT (SELECT count(DISTINCT v, k) FROM fact WHERE k <= 39),
        |(SELECT count(DISTINCT v, k) FROM fact WHERE k >= 20),
        |(SELECT count(*) FROM fact WHERE k <= 39)""".stripMargin)
      val otherTuple = s"""SELECT * FROM (${counts(0, 40)}) a CROSS JOIN
        |(SELECT count(DISTINCT k) d FROM fact WHERE k >= 20) b""".stripMargin
      check(otherTuple)
      assert(!spark.sql(otherTuple).queryExecution.optimizedPlan.toString.contains("_tuple_count"))

      // The aggregate filter must still distinguish a missing group from a
      // present group whose CASE expression produces only nulls.
      val conditional = """SELECT v, sum(CASE WHEN k < 2 THEN k WHEN k > 28 THEN v END) s
        |FROM fact WHERE k < 30 GROUP BY v""".stripMargin
      val conditionalMax = """SELECT v, max(if(k > 97, v, 0L)) s
        |FROM fact WHERE k >= 97 GROUP BY v""".stripMargin
      check(s"$conditional UNION ALL $conditionalMax ORDER BY v, s")
      check(s"""SELECT a.v, b.v, a.s, b.s FROM ($conditional) a
        |JOIN ($conditionalMax) b ON a.v = b.v ORDER BY a.v""".stripMargin)
      // Null keys form separate full-join rows under ordinary equality.
      // A failed or unknown residual must also preserve both input groups.
      val earlyGroup = """SELECT v, 'early' tag, count(*) n, sum(v) s FROM fact
        |WHERE k < 25 GROUP BY v HAVING count(*) > 1""".stripMargin
      val lateGroup = """SELECT v, 'late' tag, count(*) FILTER (WHERE k < 3) n FROM fact
        |WHERE k > 92 GROUP BY v""".stripMargin
      val full = s"SELECT * FROM ($earlyGroup) a FULL OUTER JOIN ($lateGroup) b ON"
      check(s"$full a.v = b.v ORDER BY a.v, b.v, a.tag, b.tag")
      check(s"$full b.v <=> a.v ORDER BY a.v, b.v, a.tag, b.tag")
      check(s"$full a.v <=> b.v AND a.s > b.n ORDER BY a.v, b.v, a.tag, b.tag")
      check(s"$full a.n = b.n ORDER BY a.v, b.v, a.tag, b.tag", scans = 2)
      // Keep the right key even when the left group is missing or fails ON.
      // SELECT * also checks the original order of the null-extended columns.
      val lateCounts = "SELECT v, count(*) n FROM fact WHERE k > 94 GROUP BY v"
      check(s"""SELECT * FROM ($lateCounts) a RIGHT JOIN ($conditional) b
        |ON a.v = b.v AND b.s > 0 ORDER BY b.v""".stripMargin)
      check(s"""SELECT * FROM ($lateCounts) a RIGHT JOIN
        |(($conditional) b LEFT JOIN ($conditionalMax) c ON b.v = c.v)
        |ON a.v <=> b.v AND c.s IS NULL ORDER BY b.v""".stripMargin)
      check("""SELECT sum(CASE WHEN v IS NULL THEN k ELSE v END) FROM fact WHERE k < 5
        |UNION ALL SELECT sum(if(v > 1, k, NULL)) FROM fact WHERE k > 95""".stripMargin)
      // A widened quantity and a decimal price have an exact product.
      // Include null quantities and rows seen by only one of the summaries.
      val revenue = "SELECT v, sum(k * price) s FROM fact WHERE k < 8 GROUP BY v"
      val weighted = "SELECT v, max(price * v) m FROM fact WHERE k > 12 GROUP BY v"
      check(s"""SELECT * FROM ($revenue) a LEFT JOIN ($weighted) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      check("""SELECT sum(price * price) FROM fact WHERE k < 2 UNION ALL
        |SELECT sum(price * price) FROM fact WHERE k > 90""".stripMargin)
      val net = "SELECT v, sum(k * price - price) s FROM fact WHERE k < 8 GROUP BY v"
      val gross = "SELECT v, max(price + v) m FROM fact WHERE k > 12 GROUP BY v"
      check(s"""SELECT * FROM ($net) a LEFT JOIN ($gross) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      // Only the selected arm contributes. A null condition falls through
      // to ELSE, or produces null when there is no matching alternative.
      val adjusted = """SELECT v, sum(CASE WHEN v > 2 THEN price + price
        |WHEN k > 3 THEN price - price END) s FROM fact WHERE k < 13 GROUP BY v""".stripMargin
      val adjustedMax = """SELECT v, max(if(v > 1, price * k, price * v)) s
        |FROM fact WHERE k >= 9 GROUP BY v""".stripMargin
      check(s"""SELECT * FROM ($adjusted) a LEFT JOIN ($adjustedMax) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      val nestedAmount = """SELECT max(if(v > 2, price + price,
        |CASE WHEN v IS NULL THEN price - price ELSE price + price END)) FROM fact""".stripMargin
      check(s"$nestedAmount WHERE k < 5 UNION ALL $nestedAmount WHERE k > 95 ORDER BY 1")
      val discounted = """SELECT v, sum(price - coalesce(if(v > 2, price, null), 0.50)) s
        |FROM fact WHERE k < 13 GROUP BY v""".stripMargin
      val fallback = """SELECT v, max(coalesce(price * v, price + 1.00, 0.00)) m
        |FROM fact WHERE k >= 9 GROUP BY v""".stripMargin
      check(s"""SELECT * FROM ($discounted) a LEFT JOIN ($fallback) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      // The two filters are disjoint. Combining them would turn every result
      // into null, even in groups that have qualifying rows on both sides.
      val spread = """SELECT v, sum(price) FILTER (WHERE k < 10) -
        |sum(price) FILTER (WHERE k >= 10) s FROM fact WHERE k < 30 GROUP BY v""".stripMargin
      val bounds = """SELECT v, max(price) + min(price) s FROM fact
        |WHERE k > 96 GROUP BY v HAVING count(*) > 0""".stripMargin
      check(s"""SELECT * FROM ($spread) a LEFT JOIN ($bounds) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      check(s"$spread UNION ALL $spread ORDER BY v, s")
      val peaks = """SELECT v, greatest(sum(k) FILTER (WHERE k < 3),
        |sum(k) FILTER (WHERE k >= 10)) s FROM fact WHERE k < 30 GROUP BY v""".stripMargin
      val floors = """SELECT v, least(max(k) FILTER (WHERE k < 90),
        |min(k) FILTER (WHERE k > 98), 100L) s FROM fact WHERE k > 96 GROUP BY v""".stripMargin
      // The literal is a fallback for an existing group, never for an absent side.
      check(s"""SELECT * FROM ($peaks) a LEFT JOIN ($floors) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      check(s"$peaks UNION ALL $floors ORDER BY v, s")
      check(s"$peaks UNION ALL $floors ORDER BY v, s"
        .replace("sum(k)", "sum(DISTINCT k)"), scans = 2)
      val balance = spread.replace("sum(price)", "sum(k)")
      val weightedBounds = """SELECT v, (max(k) + min(k)) * count(*) s FROM fact
        |WHERE k > 96 GROUP BY v""".stripMargin
      val balances = s"""SELECT * FROM ($balance) a LEFT JOIN ($weightedBounds) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin
      val earlyRatio = """SELECT v, sum(k) FILTER (WHERE k < 10) /
        |count(*) FILTER (WHERE k >= 10) s FROM fact WHERE k < 30 GROUP BY v""".stripMargin
      val lateRatio = earlyRatio.replace("k < 30", "k > 96").replace("k < 10", "k > 97")
        .replace("k >= 10", "k > 100")
      val ratios = s"""SELECT * FROM ($earlyRatio) a LEFT JOIN ($lateRatio) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin
      // The first branch is safe in ANSI mode only because it excludes k > 1.
      val productsByKey = """SELECT v, sum(k * (9223372036854775807L - v)) s
        |FROM fact WHERE k <= 1 GROUP BY v""".stripMargin
      val offsets = """SELECT v, sum((k + v) * k) FILTER (WHERE k > 93) s
        |FROM fact WHERE k > 90 GROUP BY v""".stripMargin
      val joinedProducts = s"""SELECT * FROM ($productsByKey) a LEFT JOIN ($offsets) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin
      // Only the second branch admits k = 0. A shared group can also have
      // no rows matching its filtered count, even when the group exists.
      val remainders = """SELECT v, sum(100L % k) s FROM fact WHERE k > 0 GROUP BY v
        |UNION ALL SELECT v, sum(k) % count(*) FILTER (WHERE k > 0) s
        |FROM fact WHERE k < 10 GROUP BY v ORDER BY v, s""".stripMargin
      val masked = """SELECT v, sum((k & 7L) | v) s FROM fact WHERE k > 0 GROUP BY v
        |UNION ALL SELECT v, (max(k) FILTER (WHERE k < 3) ^
        |min(k) FILTER (WHERE k > 5)) & 3L s FROM fact WHERE k < 10 GROUP BY v
        |ORDER BY v, s""".stripMargin
      val balanceAnsi = spark.conf.get("spark.sql.ansi.enabled")
      try {
        spark.conf.set("spark.sql.ansi.enabled", "true")
        check(keyBuckets.replace("coalesce(v, -1L) & 3L", "100L % k")
          .replace("k < 50", "k > 0"), scans = 2)
        check(masked)
        check(masked.replace("k & 7L", "(100L % k) & 7L"), scans = 2)
        check("""SELECT (SELECT max(k) FILTER (WHERE k < 3) |
          |min(k) FILTER (WHERE k > 5) FROM fact WHERE k < 10),
          |(SELECT max(k) & 7L FROM fact WHERE k > 100)""".stripMargin)
        check(balances, scans = 2)
        check(joinedProducts, scans = 2)
        check(remainders, scans = 2)
        check(ratios.replace("k > 100", "k >= 0").replace("k >= 10", "k >= 0"), scans = 2)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        check(balances)
        check(joinedProducts)
        check(remainders)
        check(remainders.replace("k > 0 GROUP", "k >= 0 GROUP").replace("k > 0)", "k > 9)"))
        check("""SELECT (SELECT sum(k) % count(*) FROM fact WHERE k < 0),
          |(SELECT sum(k) % count(*) FROM fact WHERE k > 50)""".stripMargin)
        check(s"$productsByKey UNION ALL $offsets ORDER BY v, s".replace("k <= 1", "k <= 8"))
        check(joinedProducts.replace("k + v", "k DIV v"), scans = 2)
        check(ratios)
        check(s"$earlyRatio UNION ALL $lateRatio ORDER BY v, s")
        check(ratios.replace("sum(k)", "sum(DISTINCT k)"), scans = 2)
        check(balances.replace("max(k)", "max(if(k > 0, 9223372036854775807L, k))"))
        check(s"$balance UNION ALL $weightedBounds ORDER BY v, s")
        check(balances.replace("min(k)", "sum(DISTINCT k)"), scans = 2)
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", balanceAnsi)
      }
      // Two aggregates plus the group count fit ten branches per scan.
      check(Seq.fill(11)(spread).mkString(" UNION ALL ") + " ORDER BY v, s", scans = 2)
      // Preserve independent filters at every depth, including empty operands.
      val netSpread = spread.replace(" s FROM", " - max(price) FILTER (WHERE k > 22) s FROM")
      val laterNet = netSpread.replace("k < 30", "k >= 7")
      check(s"$netSpread UNION ALL $laterNet ORDER BY v, s")
      check(s"""SELECT * FROM ($netSpread) a LEFT JOIN ($laterNet) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      // Three operands plus presence fit eight branches in the buffer budget.
      check(Seq.fill(9)(netSpread).mkString(" UNION ALL ") + " ORDER BY v, s", scans = 2)
      val nestedDistinct = netSpread.replace("max(price)", "sum(DISTINCT price)")
      check(s"$nestedDistinct UNION ALL $netSpread ORDER BY v, s", scans = 2)
      // The first matching measure wins. Retain the literal for groups
      // with neither measure, and null the entire missing side of a join.
      val preferred = """SELECT v, coalesce(sum(price) FILTER (WHERE k < 4),
        |sum(price) FILTER (WHERE k > 17), 0.00) s FROM fact WHERE k < 20 GROUP BY v""".stripMargin
      val sparse = preferred.replace("k < 20", "k >= 98")
      check(s"$preferred UNION ALL $sparse ORDER BY v, s")
      check(s"""SELECT * FROM ($preferred) a LEFT JOIN ($sparse) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      val adjustedTotal = preferred.replace(") s FROM", ") - max(price) s FROM")
      check(s"$adjustedTotal UNION ALL $adjustedTotal ORDER BY v, s")
      check(Seq.fill(11)(preferred).mkString(" UNION ALL ") + " ORDER BY v, s", scans = 2)
      val distinctBackup = preferred.replace("sum(price) FILTER (WHERE k >",
        "sum(DISTINCT price) FILTER (WHERE k >")
      check(s"$preferred UNION ALL $distinctBackup ORDER BY v, s", scans = 2)
      // The test and the selected arm can aggregate disjoint rows.
      val tiered = """SELECT v, CASE WHEN count(*) FILTER (WHERE k < 4) > 0
        |THEN max(price) FILTER (WHERE k > 5) WHEN min(k) > 3 THEN min(price) END s
        |FROM fact WHERE k < 20 GROUP BY v""".stripMargin
      val rebate = """SELECT v, if(min(k) FILTER (WHERE k > 97) > 98,
        |max(price), min(price) FILTER (WHERE k < 99)) s FROM fact WHERE k > 96
        |GROUP BY v""".stripMargin
      check(s"$tiered UNION ALL $rebate ORDER BY v, s")
      val widened = tiered.replace("max(price)", "sum(price)")
      check(s"$widened UNION ALL $widened ORDER BY v, s")
      val narrowed = tiered.replace("min(price)", "cast(min(price) as decimal(6,2))")
      check(s"$narrowed UNION ALL $tiered ORDER BY v, s", scans = 2)
      check(s"""SELECT * FROM ($tiered) a LEFT JOIN ($rebate) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin)
      check(Seq.fill(7)(tiered).mkString(" UNION ALL ") + " ORDER BY v, s", scans = 2)
      val distinctTest = tiered.replace("count(*)", "count(DISTINCT k)")
      check(s"$tiered UNION ALL $distinctTest ORDER BY v, s", scans = 2)
      val riskyTest = tiered.replace("min(k) > 3", "min(k) + 1 > 3")
      check(s"$tiered UNION ALL $riskyTest ORDER BY v, s", scans = 2)
      // Global branches emit one row even when their mask (or the whole
      // scan) is empty. Each aggregate keeps its own FILTER inside the CASE.
      val grandTotal = """SELECT 'early' tag, CASE WHEN count(*) FILTER (WHERE k < 4) > 0
        |THEN max(price) FILTER (WHERE k > 5) - min(price) FILTER (WHERE k < 3)
        |ELSE coalesce(max(price), 0.00) END s FROM fact WHERE k < 20""".stripMargin
      val emptyTotal = grandTotal.replace("early", "empty").replace("k < 20", "k > 100")
      // Scalar subqueries and cross joins both return a single row. Retain
      // each operand's FILTER, including when a branch has no qualifying rows.
      val scalar = grandTotal.replace("'early' tag, ", "")
      val emptyScalar = scalar.replace("k < 20", "k > 100")
      check(s"SELECT ($scalar), ($emptyScalar), (SELECT count(*) FROM fact WHERE k < 8)")
      check(s"SELECT * FROM ($scalar) a CROSS JOIN ($emptyScalar) b")
      check(s"SELECT ($emptyScalar), (${emptyScalar.replace("100", "200")})")
      val decimalSum = scalar.replace("max(price)", "sum(price)")
      check(s"SELECT ($decimalSum), ($emptyScalar)")
      val distinctScalar = scalar.replace("count(*)", "count(DISTINCT k)")
      check(s"SELECT ($scalar), ($distinctScalar)", scans = 2)
      val many = (1 to 9).map(i => scalar.replace("k < 20", s"k < $i"))
      check(many.mkString("SELECT (", "), (", ")"), scans = 9)
      check(s"$grandTotal UNION ALL $emptyTotal ORDER BY tag")
      check(s"$emptyTotal UNION ALL $emptyTotal ORDER BY tag")
      check(s"""$grandTotal HAVING count(*) > 0 UNION ALL $emptyTotal HAVING count(*) = 0
        |ORDER BY tag""".stripMargin)
      check(s"$grandTotal UNION ALL $emptyTotal HAVING count(*) > 0 ORDER BY tag")
      check(s"$emptyTotal HAVING count(*) = 0 UNION ALL $grandTotal ORDER BY tag")
      // Four aggregates per branch, with no extra group presence count.
      check((1 to 9).map(i => s"$grandTotal AND k > $i").mkString(" UNION ALL ") +
        " ORDER BY tag, s", scans = 2)
      val distinctTotal = grandTotal.replace("count(*)", "count(DISTINCT k)")
      check(s"$grandTotal UNION ALL $distinctTotal ORDER BY tag", scans = 2)
      val riskyTotal = grandTotal.replace("k < 4", "10 DIV k < 4").replace("k < 20", "k > 0")
      check(s"$grandTotal UNION ALL $riskyTotal ORDER BY tag", scans = 2)
      // A hidden HAVING count adds a projection above each union child.
      val hiddenCount = bounds.replace(" + ", " * ")
      check(s"$hiddenCount UNION ALL $hiddenCount ORDER BY v, s")
      check("""SELECT v, 'early' tag, sum(k) s FROM fact WHERE k < 30 GROUP BY v
        |HAVING count(*) > 2 UNION ALL
        |SELECT v, 'late', max(k) FROM fact WHERE k > 40 GROUP BY v
        |HAVING count(*) > 4 ORDER BY tag, v""".stripMargin)
      // Only the first branch projects the HAVING measures away. A missing
      // group must stay absent even when its hidden maximum would be null.
      check("""SELECT v, sum(k) s, v FROM fact WHERE k < 6 GROUP BY v
        |HAVING count(*) > 1 OR max(v) IS NULL UNION ALL
        |SELECT v, sum(k), v FROM fact WHERE k > 30 GROUP BY v ORDER BY 1, 2""".stripMargin)
      check("""SELECT sum(v) s FROM fact WHERE k > 100 HAVING count(*) = 0
        |UNION ALL SELECT max(v) FROM fact HAVING min(k) > 0""".stripMargin)
      check("""SELECT v FROM fact GROUP BY v HAVING count(DISTINCT k) > 1
        |UNION ALL SELECT v FROM fact GROUP BY v ORDER BY v""".stripMargin)
      val productBounds = "SELECT v, max(price) * min(price) s FROM fact GROUP BY v"
      check(s"$productBounds UNION ALL $productBounds ORDER BY v, s")
      val tooWide = productBounds.replace("price", "cast(price AS DECIMAL(19,2))")
      check(s"$tooWide UNION ALL $tooWide ORDER BY v, s", scans = 2)
      val ratio = "SELECT v, max(price) / min(price) s FROM fact WHERE k > 0 GROUP BY v"
      check(s"$ratio UNION ALL $ratio ORDER BY v, s", scans = 2)
      val uniqueSum = spread.replace("sum(price)", "sum(DISTINCT price)")
      check(s"$uniqueSum UNION ALL $spread ORDER BY v, s", scans = 2)
      // A default that fits on this branch can overflow on the other scan's rows.
      check("""SELECT max(price - coalesce(price * v,
        |cast(k AS DECIMAL(1,0)))) FROM fact WHERE k < 5 UNION ALL
        |SELECT max(price + price) FROM fact""".stripMargin, scans = 2)
      // A narrowing cast inside an arm can throw on the other branch's rows.
      val narrow = "SELECT max(if(v > 0, cast(k AS DECIMAL(1,0)) + price, null)) FROM fact"
      check(s"$narrow WHERE k < 5 UNION ALL SELECT max(price + price) FROM fact", scans = 2)
      // Two fractional digits and a carry leave room for 35 integral digits.
      def difference(precision: Int): String =
        s"SELECT max(cast(k AS DECIMAL($precision,0)) - price) FROM fact"
      check(s"${difference(35)} WHERE k < 8 UNION ALL ${difference(35)} WHERE k >= 8")
      check(s"${difference(36)} WHERE k < 8 UNION ALL ${difference(36)} WHERE k >= 8",
        scans = 2)
      check("""SELECT max(price + (k - v)) FROM fact WHERE k < 8 UNION ALL
        |SELECT max(price + (k - v)) FROM fact WHERE k >= 8""".stripMargin, scans = 2)
      // The product needs the sum of operand precisions plus one digit.
      def product(precision: Int): String =
        s"SELECT max(cast(k AS DECIMAL($precision,0)) * price) FROM fact"
      check(s"${product(30)} WHERE k < 8 UNION ALL ${product(30)} WHERE k >= 8")
      check(s"${product(31)} WHERE k < 8 UNION ALL ${product(31)} WHERE k >= 8", scans = 2)
      // A narrowing cast could overflow on rows admitted by the other branch.
      check("""SELECT sum(cast(k AS DECIMAL(1,0)) * price) FROM fact WHERE k < 8 UNION ALL
        |SELECT sum(cast(k AS DECIMAL(2,0)) * price) FROM fact WHERE k >= 8""".stripMargin,
        scans = 2)
      check("""SELECT sum(k * v) FROM fact WHERE k < 8 UNION ALL
        |SELECT sum(k * v) FROM fact WHERE k >= 8""".stripMargin, scans = 2)
      // Division is safe only in the original branch, which excludes zero.
      val guarded = "SELECT sum(if(v IS NULL, 100 DIV k, v)) FROM fact WHERE k > 0"
      val zero = "SELECT sum(k) FROM fact WHERE k = 0"
      check(s"$guarded UNION ALL $zero", scans = 2)
      check(s"""SELECT sum(if(100 DIV k > 0, v, k)) FROM fact WHERE k > 0
        |UNION ALL $zero""".stripMargin, scans = 2)
      check(s"""SELECT sum(CASE WHEN v IS NULL THEN k ELSE 100 DIV k END)
        |FROM fact WHERE k > 0 UNION ALL $zero""".stripMargin, scans = 2)
      // Overlapping branches may produce duplicate rows. An empty branch must
      // still contribute one row, with zero for count and null for sum.
      val summary = "SELECT count(*) n, sum(v) s FROM fact WHERE k < 20"
      check(s"""$summary UNION ALL
        |SELECT count(v), sum(k) FILTER (WHERE v IS NULL) FROM fact WHERE k >= 10
        |UNION ALL $summary UNION ALL
        |SELECT count(*), sum(v) FROM fact WHERE k > 100""".stripMargin)
      val empty = """SELECT count(*) n, min(v) s FROM fact WHERE k < 0 UNION ALL
        |SELECT count(*), max(k) FROM fact WHERE k > 200""".stripMargin
      check(empty)
      // Global branches emit a row even for empty inputs. Restore labels
      // between measures and apply HAVING to the individual summary.
      val labeled = "SELECT count(*) n, 'early' tag, sum(v) s FROM fact WHERE k < 9"
      check(s"""$labeled UNION ALL $labeled UNION ALL
        |SELECT count(*), cast(null AS STRING), sum(v) FROM fact WHERE k > 100""".stripMargin)
      check(s"""$labeled HAVING n > 0 UNION ALL $labeled HAVING s IS NULL UNION ALL
        |SELECT count(*), 'empty', sum(v) s FROM fact WHERE k > 100 HAVING s IS NULL
        |UNION ALL $labeled HAVING n > 100""".stripMargin)
      check((1 to 17).map(i => s"$labeled AND k > $i HAVING n >= $i")
        .mkString(" UNION ALL "), scans = 2)
      check(s"$labeled HAVING 100 DIV s > 1 UNION ALL $labeled AND k > 2", scans = 2)
      // Missing groups must disappear, while null keys and groups with only
      // null measures survive. Order the multiset because group order is arbitrary.
      // Restore branch labels at their original positions, including null
      // labels and repeated groups. The empty branch contributes no label.
      val tagged = "SELECT 'early' tag, v, 1 bucket, sum(k) s FROM fact WHERE k < 9 GROUP BY v"
      val later = "SELECT v, 'late' tag, count(*) n FROM fact WHERE k > 95 GROUP BY v"
      check(s"""SELECT * FROM ($tagged) l JOIN ($later) r
        |ON l.v <=> r.v ORDER BY l.v""".stripMargin)
      // A missing group or a failed ON comparison nulls the right label.
      // A null-safe match on a present null key retains it.
      check(s"""SELECT * FROM ($tagged) l LEFT JOIN ($later) r
        |ON l.v <=> r.v AND l.s > r.n AND l.s > 7 ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM ($tagged) l LEFT JOIN ($later HAVING n > 1) r
        |ON l.v = r.v ORDER BY l.v""".stripMargin)
      check(s"""$tagged UNION ALL
        |SELECT 'late', v, cast(null AS INT), sum(k) FROM fact WHERE k >= 6 GROUP BY v
        |UNION ALL $tagged UNION ALL
        |SELECT 'none', v, 3, sum(k) FROM fact WHERE k > 100 GROUP BY v
        |ORDER BY tag, v, bucket, s""".stripMargin)
      check("""SELECT v, 1L FROM fact WHERE k < 5 GROUP BY v UNION ALL
        |SELECT 2L, v FROM fact WHERE k > 3 GROUP BY v ORDER BY 1, 2""".stripMargin, scans = 2)
      val textPath = dir.resolve("text").toString
      spark.range(100).selectExpr("id k", "id % 2 bucket",
        "collate(if(id < 50, 'a', 'A'), 'UTF8_LCASE') folded",
        "array('A', 'a', 'é', 'e', 'a ', '', null)[int(id % 7)] city").write.parquet(textPath)
      spark.read.parquet(textPath).createOrReplaceTempView("places")
      val earlyPlaces =
        "SELECT city, bucket, sum(k) s FROM places WHERE k < 60 GROUP BY city, bucket"
      val latePlaces =
        "SELECT bucket, city, count(*) n FROM places WHERE k > 30 GROUP BY bucket, city"
      check(s"""SELECT a.city, b.city, a.bucket, a.s, b.n FROM ($earlyPlaces) a JOIN ($latePlaces) b
        |ON a.city <=> b.city AND a.bucket = b.bucket ORDER BY a.city, a.bucket""".stripMargin)
      check(s"""SELECT a.city, a.bucket, a.s FROM ($earlyPlaces) a LEFT ANTI JOIN ($latePlaces) b
        |ON a.city = b.city AND a.bucket = b.bucket AND a.s > b.n
        |ORDER BY a.city, a.bucket""".stripMargin)
      check(s"""$earlyPlaces UNION ALL SELECT city, bucket, count(*) FROM places WHERE k > 70
        |GROUP BY city, bucket ORDER BY city, bucket, s""".stripMargin)
      check(s"""SELECT a.city, b.city FROM ($earlyPlaces) a JOIN ($latePlaces) b ON a.city = b.city
        |ORDER BY a.city, b.city""".stripMargin, scans = 2)
      // The join matches, but the two branches must retain different spellings.
      check("""SELECT a.folded, b.folded FROM
        |(SELECT folded FROM places WHERE k < 50 GROUP BY folded) a JOIN
        |(SELECT folded FROM places WHERE k >= 50 GROUP BY folded) b
        |ON a.folded = b.folded""".stripMargin, scans = 2)
      val grouped = "SELECT v, count(v) n, sum(k) s FROM fact WHERE k < 12 GROUP BY v"
      val frequentGroups = s"$grouped HAVING n >= 2 OR v IS NULL"
      check(s"""$frequentGroups UNION ALL $grouped UNION ALL $frequentGroups
        |UNION ALL SELECT v, count(v), sum(k) s FROM fact WHERE k > 100 GROUP BY v
        |HAVING s IS NULL ORDER BY v, n, s""".stripMargin)
      check(s"""$tagged UNION ALL SELECT 'late', v, 2, sum(k) s FROM fact
        |WHERE k > 5 GROUP BY v HAVING s > 400 ORDER BY tag, v, bucket, s""".stripMargin)
      check(s"""$grouped HAVING 100 DIV s > 1 UNION ALL $grouped
        |ORDER BY v, n, s""".stripMargin, scans = 2)
      check(s"""$grouped UNION ALL
        |SELECT v, count(*) FILTER (WHERE k > 50), sum(k) FILTER (WHERE k > 50)
        |FROM fact WHERE k < 3 GROUP BY v UNION ALL $grouped UNION ALL
        |SELECT v, count(*), sum(k) FROM fact WHERE k > 100 GROUP BY v
        |ORDER BY v, n, s""".stripMargin)
      check("""SELECT v, k, max(k) FROM fact WHERE k < 12 GROUP BY v, k UNION ALL
        |SELECT v, k, min(k) FROM fact WHERE k > 5 GROUP BY v, k ORDER BY 1, 2, 3""".stripMargin)
      // Permuting the grouping columns must not permute the visible values.
      // Include nulls, a repeated key, a hidden key and a branch with no rows.
      check("""SELECT v, k, count(*) n FROM fact WHERE k < 12 GROUP BY v, k UNION ALL
        |SELECT k, v, count(v) FROM fact GROUP BY k, v HAVING max(k) > 5 OR v IS NULL
        |UNION ALL SELECT v, v, sum(k) FROM fact WHERE k < 9 GROUP BY k, v
        |UNION ALL SELECT k, v, count(*) FROM fact WHERE k > 100 GROUP BY k, v
        |ORDER BY 1, 2, 3""".stripMargin)
      // Hidden keys still control multiplicity. Branches can use different
      // numbers of measures and reference them in HAVING after projection.
      check("""SELECT count(*) n, v, v FROM fact WHERE k < 12 GROUP BY k, v UNION ALL
        |SELECT sum(v) s, max(k), v FROM fact GROUP BY k, v HAVING s > 1 OR v IS NULL
        |UNION ALL SELECT k, v, k FROM fact WHERE k < 4 GROUP BY k, v
        |ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT count(*) n FROM fact WHERE k < 10 GROUP BY v UNION ALL
        |SELECT count(v) FROM fact WHERE k > 100 GROUP BY v
        |ORDER BY n""".stripMargin)
      check("""SELECT v, count(*) FROM fact GROUP BY v UNION ALL
        |SELECT k, count(*) FROM fact GROUP BY k ORDER BY 1, 2""".stripMargin, scans = 2)
      // Interleaved grouping keys share scans independently. Keep duplicate
      // branches, including their null groups and HAVING filters.
      val byKey = "SELECT k, count(v) n FROM fact WHERE k < 10 GROUP BY k"
      val byValue = "SELECT v, count(*) n FROM fact GROUP BY v HAVING n > 1"
      // Three measures including presence fit ten branches per aggregate.
      // Check the buffer limit independently of the branch limit.
      check(Seq.fill(12)(grouped).mkString(" UNION ALL ") + " ORDER BY v, n, s", scans = 2)
      val wideGroups = Seq.fill(33)(byValue) ++ Seq(byKey, byKey)
      check(wideGroups.mkString(" UNION ALL ") + " ORDER BY 1, 2", scans = 4)
      check(s"""$byValue UNION ALL $byValue UNION ALL $byKey UNION ALL
        |SELECT k, count(*) FROM fact WHERE k > 6 GROUP BY k UNION ALL $byValue
        |ORDER BY 1, 2""".stripMargin, scans = 2)
      check(Seq.fill(17)(Seq(byValue, byKey)).flatten.mkString(" UNION ALL ") +
        " ORDER BY 1, 2", scans = 4)
      check("""SELECT v, count(DISTINCT k) FROM fact GROUP BY v UNION ALL
        |SELECT v, count(*) FROM fact GROUP BY v ORDER BY 1, 2""".stripMargin)
      // Distinct counts share the (key, value) groups across overlapping
      // filters. Null-only groups produce zero and absent groups produce no row.
      val cardinality = "SELECT k, count(DISTINCT v) n FROM fact"
      check(s"""$cardinality WHERE k < 10 GROUP BY k UNION ALL
        |$cardinality WHERE k > 3 GROUP BY k HAVING n = 0 UNION ALL
        |$cardinality WHERE k > 100 GROUP BY k ORDER BY k, n""".stripMargin)
      check("""SELECT 1 tag, count(DISTINCT k) n FROM fact WHERE k < 20 GROUP BY v
        |UNION ALL SELECT 2, count(DISTINCT k) FROM fact WHERE k > 5 GROUP BY v
        |ORDER BY tag, n""".stripMargin)
      check("""SELECT city, count(DISTINCT bucket) FROM places WHERE k < 75 GROUP BY city
        |UNION ALL SELECT city, count(DISTINCT bucket) FROM places WHERE k > 25
        |GROUP BY city ORDER BY 1, 2""".stripMargin)
      check("""SELECT city, count(DISTINCT k) FROM places GROUP BY city UNION ALL
        |SELECT city, count(DISTINCT bucket) FROM places GROUP BY city
        |ORDER BY 1, 2""".stripMargin, scans = 2)
      // Reversing a pair preserves distinctness. Either null field excludes
      // the pair, even when another branch sees a complete pair in that group.
      val tuplePath = dir.resolve("tuples").toString
      spark.sql("""SELECT * FROM VALUES (1, 2, 3), (1, 2, 3), (1, 2, NULL),
        |(1, NULL, 3), (2, 2, NULL), (NULL, 4, 5), (NULL, 5, 4) AS t(g, x, y)"""
        .stripMargin).write.parquet(tuplePath)
      spark.read.parquet(tuplePath).createOrReplaceTempView("tuples")
      // Independent pairs share slots, but a matching (g, x) must never
      // satisfy a predicate for (g, y). Null fields only exclude their own pair.
      val independentPairs = """SELECT count(DISTINCT g, x), count(DISTINCT g, y),
        |count(DISTINCT g, if(y = 3, x, null)),
        |count(DISTINCT if(x = 2, g, null), y) FILTER (WHERE y = 3),
        |count(DISTINCT g, CASE WHEN y IS NULL THEN x END) FROM tuples""".stripMargin
      val singles = """SELECT count(DISTINCT x), count(DISTINCT y),
        |count(DISTINCT if(y = 3, x, null)), count(DISTINCT if(x = 2, y, null)),
        |count(DISTINCT CASE WHEN y IS NULL THEN x END) FROM tuples""".stripMargin
      Seq(independentPairs, independentPairs + " WHERE g IS NULL",
        independentPairs + " WHERE x < 0", groupedBands(independentPairs, "g")).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan
        assert(plan.collect { case e: Expand => e.projections.size } == Seq(2), plan)
        assert(plan.toString.contains("_tuple_mask"), plan)
      }
      val mixedWidths = independentPairs.replace("g, x)", "x)")
      // A null in the pair does not exclude the unary key. Neither can
      // padding satisfy the null checks of a longer key.
      val independentWidths = """SELECT count(DISTINCT x), count(DISTINCT g, y),
        |count(DISTINCT g, if(x = 2, y, null)),
        |count(DISTINCT if(x > 1, g, null), y) FILTER (WHERE y = 3)""".stripMargin
      val allWidths = independentWidths + """, count(DISTINCT g, y, x),
        |count(DISTINCT g, y, CASE WHEN g = 1 THEN x END)""".stripMargin
      Seq(independentWidths -> 2, allWidths -> 3).foreach { case (counts, width) =>
        val query = counts + " FROM tuples"
        Seq(query, query + " WHERE g IS NULL", query + " WHERE x < 0",
          groupedBands(query, "g")).foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(plan.collect { case e: Expand => e.projections.size } == Seq(width), plan)
          assert(plan.toString.contains("_tuple_id"), plan)
        }
      }
      // Ordinary measures see duplicates and null keys exactly once. Their
      // filters may reference columns that are absent from the first key.
      val withTotals = independentWidths + """, count(*), count(y) FILTER (WHERE g = 1),
        |min(y), max(g) FILTER (WHERE x IS NULL) FROM tuples""".stripMargin
      Seq(withTotals, withTotals + " WHERE x IS NULL", withTotals + " WHERE x < 0",
        groupedBands(withTotals, "g")).foreach { sql =>
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan
        assert(plan.collect { case e: Expand => e.projections.size } == Seq(2), plan)
      }
      // Unary conditions already share arguments through aggregate filters.
      Seq(singles, groupedBands(singles, "g"), mixedWidths).foreach { sql =>
        check(sql)
        assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_id"))
      }
      check("""SELECT g, count(DISTINCT x, y) n FROM tuples WHERE x = 2 GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT y, x) n FROM tuples GROUP BY g HAVING n > 0
        |UNION ALL SELECT g, count(DISTINCT x, y) FROM tuples WHERE y IS NULL GROUP BY g
        |ORDER BY 1, 2""".stripMargin)
      check("""SELECT 1 tag, count(DISTINCT x, y) n FROM tuples WHERE x > 9
        |UNION ALL SELECT 2, count(DISTINCT y, x) FROM tuples ORDER BY tag""".stripMargin)
      check("""SELECT count(DISTINCT x) FROM tuples WHERE x > 9
        |UNION ALL SELECT count(DISTINCT x) FROM tuples WHERE x < 0""".stripMargin)
      check("""SELECT count(DISTINCT x, y) FROM tuples UNION ALL
        |SELECT count(DISTINCT g, y) FROM tuples ORDER BY 1""".stripMargin, scans = 2)
      // The null group contributes two complete (x, y) pairs but no (g, x, y) tuple.
      check("""SELECT g, count(DISTINCT g, x, y) n, count(*) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT y, x), count(*) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT x, y, g), count(*) FROM tuples
        |WHERE y IS NOT NULL GROUP BY g HAVING count(*) > 1 ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT count(DISTINCT g, x, y), min(x) FROM tuples
        |UNION ALL SELECT count(DISTINCT y, x, g), min(x) FROM tuples WHERE x > 9
        |ORDER BY 1""".stripMargin)
      check("""SELECT g, count(DISTINCT g) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT g) FROM tuples WHERE x = 2 GROUP BY g
        |ORDER BY 1, 2""".stripMargin)
      // Counts over grouping keys use the group's values, even for hidden
      // keys. A missing branch must not emit a row for a matching HAVING.
      check("""SELECT g, count(DISTINCT g, x) n, count(*) FROM tuples GROUP BY g, x
        |UNION ALL SELECT g, count(DISTINCT x, g) n, count(*) FROM tuples
        |WHERE y = 3 GROUP BY x, g HAVING n = 0 ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT g, count(DISTINCT g), count(DISTINCT x) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(*), count(DISTINCT x) FROM tuples WHERE x = 2
        |GROUP BY g ORDER BY 1, 2, 3""".stripMargin)
      // Unknown predicates exclude a tuple without suppressing its group.
      // Repeated fields still require both predicates on the same input row.
      check("""SELECT g, count(DISTINCT CASE WHEN y > 3 THEN x END) n, count(*) FROM tuples
        |GROUP BY g HAVING n = 0 UNION ALL
        |SELECT g, count(DISTINCT if(y = 3, x, NULL)), count(*) FROM tuples WHERE x = 2
        |GROUP BY g ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT count(DISTINCT if(y = 3, x, NULL), if(g = 1, x, NULL)) FROM tuples
        |UNION ALL SELECT count(DISTINCT x) FROM tuples WHERE g > 9 ORDER BY 1""".stripMargin)
      check("""SELECT count(DISTINCT CASE WHEN y = 3 THEN x ELSE g END) FROM tuples
        |UNION ALL SELECT count(DISTINCT x) FROM tuples ORDER BY 1""".stripMargin, scans = 2)
      // Conditional grouping keys contribute at most once. Duplicate matches,
      // unknown conditions and a missing group differ even under HAVING.
      check("""SELECT g, count(DISTINCT IF(y = 3, g, NULL)) n, count(*) FROM tuples
        |GROUP BY g UNION ALL
        |SELECT g, count(DISTINCT CASE WHEN y > 3 THEN g END) n, count(*) FROM tuples
        |WHERE x = 2 GROUP BY g HAVING n = 0 ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT g, count(DISTINCT IF(y = 3, g, NULL), x) n FROM tuples GROUP BY g, x
        |UNION ALL SELECT g, count(DISTINCT x, CASE WHEN y IS NULL THEN g END) n
        |FROM tuples GROUP BY x, g HAVING n > 0 ORDER BY 1, 2""".stripMargin)
      // Conditions on repeated keys must hold on the same row.
      check("""SELECT g, count(DISTINCT IF(y = 3, g, NULL), IF(y IS NULL, g, NULL))
        |FROM tuples GROUP BY g UNION ALL
        |SELECT g, count(DISTINCT g) FROM tuples GROUP BY g ORDER BY 1, 2""".stripMargin)
      // A present group with no qualifying tuple returns zero. A missing
      // group on the optional side returns null, even for a non-null key.
      val keyed = """SELECT g, count(DISTINCT IF(y = 3, g, NULL)) n, sum(x) s
        |FROM tuples GROUP BY g""".stripMargin
      check(s"""SELECT * FROM ($keyed) l LEFT JOIN
        |(SELECT g, count(DISTINCT g) n FROM tuples WHERE x = 2 GROUP BY g HAVING n > 0) r
        |ON l.g <=> r.g ORDER BY l.g""".stripMargin)
      check(s"""SELECT * FROM ($keyed) l FULL OUTER JOIN
        |(SELECT g, count(DISTINCT CASE WHEN x = 5 THEN g END) n FROM tuples
        |WHERE y IS NOT NULL GROUP BY g) r ON l.g <=> r.g ORDER BY l.g""".stripMargin)
      check("""SELECT * FROM (SELECT g, x, count(DISTINCT IF(y = 3, g, NULL),
        |IF(y IS NULL, x, NULL)) n FROM tuples GROUP BY g, x) l JOIN
        |(SELECT x, g, count(DISTINCT x, g) n FROM tuples GROUP BY x, g) r
        |ON l.g <=> r.g AND l.x = r.x ORDER BY l.g, l.x""".stripMargin)
      check(s"""SELECT * FROM ($keyed) l JOIN
        |(SELECT g, count(DISTINCT x) n FROM tuples GROUP BY g) r
        |ON l.g = r.g ORDER BY l.g""".stripMargin, scans = 2)
      val buyers = """SELECT g, count(DISTINCT x) n, count(*) rows_seen,
        |count(y) valid FROM tuples GROUP BY g""".stripMargin
      val distinctPairs = """SELECT g, count(DISTINCT x, y) n, count(*) rows_seen, max(y) hi
        |FROM tuples GROUP BY g""".stripMargin
      val reversedPairs = """SELECT g, count(DISTINCT IF(x = 2, y, NULL), x) n, count(y) valid
        |FROM tuples WHERE x IS NOT NULL GROUP BY g HAVING n = 0""".stripMargin
      check(s"""SELECT * FROM ($distinctPairs) l LEFT JOIN ($reversedPairs) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      val withGroup = distinctPairs.replace("DISTINCT x, y", "DISTINCT y, g, x")
      check(s"""SELECT * FROM ($distinctPairs) l FULL JOIN ($withGroup) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      check(s"""SELECT * FROM ($distinctPairs) l JOIN ($buyers) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin, scans = 2)
      val buyerSubset = """SELECT g, count(DISTINCT IF(y = 3, x, NULL)) n, count(*) rows_seen
        |FROM tuples WHERE x IS NOT NULL GROUP BY g HAVING n = 0""".stripMargin
      check(s"""SELECT * FROM ($buyers) l LEFT JOIN ($buyerSubset) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      check(s"""SELECT * FROM ($buyers) l FULL JOIN ($buyerSubset) r ON l.g = r.g AND l.n > r.n
        |ORDER BY l.g, r.g, l.n, r.n""".stripMargin)
      check(s"""SELECT * FROM ($buyers) l JOIN ($buyers) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      // Test each threshold on its own summary, including hidden measures,
      // a group missing from one period and an empty (null) scalar result.
      val periodThresholds = """SELECT l.v, l.n, r.n FROM
        |(SELECT v, count(*) n FROM fact WHERE k < 40 GROUP BY v
        | HAVING max(k) > (SELECT min(k) FROM fact WHERE k >= 32)) l JOIN
        |(SELECT v, count(*) n FROM fact WHERE k > 90 GROUP BY v
        | HAVING min(k) < (SELECT max(k) FROM fact WHERE k <= 96)) r
        |ON l.v <=> r.v ORDER BY l.v""".stripMargin
      check(periodThresholds, scans = 3)
      check(periodThresholds.replace("k >= 32", "k >= 100"), scans = 3)
      check(periodThresholds.replace("l JOIN", "l LEFT JOIN"), scans = 4)
      check(periodThresholds.replace("max(k) >", "100 DIV max(k) >"), scans = 4)
      val scalarRanges = """SELECT l.v, l.n, r.n FROM
        |(SELECT v, count(*) n FROM fact
        | WHERE k <= (SELECT max(k) FROM fact WHERE k < 60) GROUP BY v) l JOIN
        |(SELECT v, count(*) n FROM fact
        | WHERE k >= (SELECT min(k) FROM fact WHERE k > 30) GROUP BY v) r
        |ON l.v <=> r.v ORDER BY l.v""".stripMargin
      // Each bound occurs in the scan predicate and its own branch mask.
      check(scalarRanges, scans = 5)
      check(scalarRanges.replace("k < 60", "k < 0"), scans = 5)
      check(scalarRanges.replace("max(k)", "named_struct('lo', min(k), 'hi', max(k))")
        .replace("k < 60)", "k < 60).hi"), scans = 5)
      check(scalarRanges.replace("k <=", "k + 1 <="), scans = 4)
      // A null v selects the literal cap. Rows outside a branch must not
      // contribute that cap, even when the other branch admits them.
      val capped = """SELECT l.v, l.n, r.n FROM
        |(SELECT v, sum(greatest(1L, least(v, 4L))) n FROM fact
        | WHERE k < 60 GROUP BY v) l JOIN
        |(SELECT v, sum(least(k, v)) n FROM fact
        | WHERE k > 30 GROUP BY v) r ON l.v <=> r.v ORDER BY l.v""".stripMargin
      check(capped)
      check(capped.replace("least(k, v)", "least(100 DIV k, v)"), scans = 2)
      // Comparing INT with BIGINT widens the scalar or the probe. A narrowing
      // cast or arithmetic underneath the widening cast can still throw.
      val wideBound = scalarRanges.replace("max(k) FROM fact WHERE k < 60",
        "max(x) FROM tuples WHERE g = 1")
      check(wideBound, scans = 5)
      check(wideBound.replace("g = 1)", "g = 0)"), scans = 5)
      val wideProbe = """SELECT l.g, l.n, r.n FROM
        |(SELECT g, count(*) n FROM tuples
        | WHERE x <= (SELECT max(k) FROM fact WHERE k < 5) GROUP BY g) l JOIN
        |(SELECT g, count(*) n FROM tuples
        | WHERE x >= (SELECT min(k) FROM fact WHERE k > 1) GROUP BY g) r
        |ON l.g <=> r.g ORDER BY l.g""".stripMargin
      check(wideProbe, scans = 5)
      check(wideProbe.replace("x <=", "x + 1 <="), scans = 4)
      check(scalarRanges.replace("k <=", "cast(k as int) <="), scans = 4)
      val scalarAlternatives = scalarRanges.replace("WHERE k <=", "WHERE v IS NULL OR k <=")
        .replace("WHERE k >=", "WHERE k < 50 OR k >=")
      check(scalarAlternatives, scans = 5)
      check(scalarAlternatives.replace("k > 30", "k > 100"), scans = 5)
      check(scalarAlternatives.replace("k < 50", "k + 1 < 50"), scans = 4)
      // Probe ranges can share a lookup even when duplicate build keys
      // multiply outer rows or a null probe survives an anti join.
      val lookupRanges = scalarRanges.replace("FROM fact\n",
        "FROM fact f LEFT SEMI JOIN (SELECT v AS key FROM fact WHERE v < 4) d ON f.v = d.key\n")
      check(lookupRanges, scans = 6)
      check(lookupRanges.replace("LEFT SEMI", "LEFT ANTI"), scans = 6)
      check(lookupRanges.replace("LEFT SEMI", "LEFT OUTER"), scans = 6)
      check(lookupRanges.replace("k < 60", "k < 0"), scans = 6)
      // Share the complete membership test, including duplicate and null keys.
      val membershipRanges = """SELECT l.v, l.n, r.n FROM
        |(SELECT v, count(*) n FROM fact WHERE v IN (SELECT x FROM tuples WHERE g < 3)
        | AND k < 60 GROUP BY v) l JOIN
        |(SELECT v, count(*) n FROM fact WHERE v IN (SELECT x FROM tuples WHERE g < 3)
        | AND k > 30 GROUP BY v) r ON l.v <=> r.v ORDER BY l.v""".stripMargin
      check(membershipRanges, scans = 2)
      check(membershipRanges.replace("SELECT x FROM", "SELECT /*+ BROADCAST(tuples) */ x FROM"),
        scans = 2)
      check(membershipRanges.replaceFirst("g < 3", "g < 2"), scans = 4)
      // A null build key excludes every probe. With no build rows even
      // the null group survives. A nonempty, null-free build excludes it.
      val excludedRanges = membershipRanges.replace("v IN", "v NOT IN")
      check(excludedRanges, scans = 2)
      check(excludedRanges.replace("g < 3", "g < 0"), scans = 2)
      check(excludedRanges.replace("g < 3", "g < 3 AND x IS NOT NULL"), scans = 2)
      check(excludedRanges.replaceFirst("g < 3", "g < 0"), scans = 4)
      check(excludedRanges.replaceFirst("NOT IN", "IN"), scans = 4)
      val defaulted = membershipRanges.replace("v IN", "coalesce(v, 2) IN")
      check(defaulted, scans = 2)
      check(defaulted.replaceFirst("v, 2", "v, 4"), scans = 4)
      check(defaulted.replace(") IN", ") NOT IN"), scans = 2)
      // Duplicate build pairs must not multiply rows. A null component cannot
      // match, and swapping only one branch's probe keys changes membership.
      val pairRanges = """SELECT l.g, l.n, r.n FROM
        |(SELECT g, count(*) n FROM tuples WHERE (x, y) IN (SELECT x, y FROM tuples WHERE g < 3)
        | AND x < 5 GROUP BY g) l JOIN
        |(SELECT g, count(*) n FROM tuples WHERE (x, y) IN (SELECT x, y FROM tuples WHERE g < 3)
        | AND y > 2 GROUP BY g) r ON l.g <=> r.g ORDER BY l.g""".stripMargin
      check(pairRanges, scans = 2)
      check(pairRanges.replace(") IN", ") NOT IN"), scans = 2)
      check(pairRanges.replaceFirst(" IN", " NOT IN"), scans = 4)
      check(pairRanges.replaceFirst("x, y", "y, x"), scans = 4)
      check(pairRanges.replaceFirst("SELECT x, y", "SELECT y, x"), scans = 4)
      check(pairRanges.replace("(x, y)", "(cast(x as bigint), coalesce(y, 3))"), scans = 2)
      check(pairRanges.replace("(x, y)", "(cast(x as smallint), y)"), scans = 4)
      check(pairRanges.replace("(x, y)", "(x + 1, y)"), scans = 4)
      val roundedThreshold = periodThresholds.replace("max(k) > (SELECT min(k)",
        "max(price) > CAST((SELECT avg(price)").replace("k >= 32)", "k >= 32) AS DECIMAL(7,2))")
      val thresholdAnsi = spark.conf.get("spark.sql.ansi.enabled")
      try {
        spark.conf.set("spark.sql.ansi.enabled", "false")
        check(roundedThreshold, scans = 3)
        spark.conf.set("spark.sql.ansi.enabled", "true")
        check(roundedThreshold, scans = 4)
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", thresholdAnsi)
      }
      val pointRanges = scalarRanges.replace("max(k)", "v").replace("k < 60", "k = 59")
        .replace("min(k)", "v").replace("k > 30", "k = 29")
      check(pointRanges, scans = 5)
      check(pointRanges.replace("k = 59", "k = 60"), scans = 5) // null value
      check(pointRanges.replace("k = 59", "k = 101"), scans = 5) // no match
      check(pointRanges.replace("SELECT v FROM", "SELECT v + 1 FROM"), scans = 4)
      val defaultBound = pointRanges.replace("k <= (SELECT", "k <= coalesce((SELECT")
        .replace("k = 59)", "k = 59), 45)")
      check(defaultBound, scans = 5)
      check(defaultBound.replace("k = 59", "k = 60"), scans = 5)
      check(defaultBound.replace("k = 59", "k = 101"), scans = 5)
      check(defaultBound.replace(", 45)", ", k + 1)"), scans = 4)
      for (fuse <- Seq(false, true)) {
        enabled = fuse
        val error = intercept[SparkException] {
          spark.sql(pointRanges.replace("k = 59", "k >= 59")).collect()
        }
        assert(error.getCondition == "SCALAR_SUBQUERY_TOO_MANY_ROWS")
      }
      val rangesByKey = """SELECT g, min(y) lo, max(y) FILTER (WHERE x = 2) hi, count(*) n
        |FROM tuples GROUP BY g HAVING count(*) > 1""".stripMargin
      val buyerStats = """SELECT g, count(DISTINCT x) n, max(y) hi, min(x) lo
        |FROM tuples GROUP BY g""".stripMargin
      check(s"""SELECT * FROM ($rangesByKey) l JOIN ($buyerStats) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      check(s"""SELECT * FROM ($buyerStats) l LEFT JOIN ($rangesByKey) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin)
      check(s"""SELECT * FROM ($rangesByKey) l FULL JOIN ($buyerStats) r ON l.g = r.g AND l.n > r.n
        |ORDER BY l.g, r.g, l.n, r.n""".stripMargin)
      // Neither averages of partial averages nor sums with a different
      // overflow order are safe reductions over the extra grouping key.
      for (fn <- Seq("avg", "sum")) {
        check(s"""SELECT * FROM ($buyers) l JOIN
          |(SELECT g, $fn(y) m FROM tuples GROUP BY g) r ON l.g <=> r.g
          |ORDER BY l.g""".stripMargin, scans = 2)
      }
      val others = buyers.replace("DISTINCT x", "DISTINCT y")
      check(s"""SELECT * FROM ($buyers) l JOIN ($others) r ON l.g <=> r.g
        |ORDER BY l.g""".stripMargin, scans = 2)
      // Count duplicate rows and null tuples independently of distinct pairs.
      check("""SELECT g, count(*) n, count(DISTINCT x, y) d, count(y) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT y, x), count(x), count(*) FILTER (WHERE x = 2)
        |FROM tuples WHERE y IS NULL GROUP BY g HAVING count(*) > 0
        |ORDER BY 1, 2, 3, 4""".stripMargin)
      val mixedCounts = "SELECT count(DISTINCT x) d, count(*), count(y) FROM tuples"
      check(s"$mixedCounts WHERE g > 8 UNION ALL $mixedCounts WHERE g < 0")
      check(s"$mixedCounts WHERE g > 8 UNION ALL $mixedCounts ORDER BY 1")
      // Extrema see rows with incomplete tuples. A measure filter can leave
      // an existing group with no values, independently of HAVING.
      check("""SELECT g, count(DISTINCT x, y), min(x), max(y), count(*) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT y, x), max(x) FILTER (WHERE y > 3), min(y),
        |count(y) FROM tuples WHERE x = 2 GROUP BY g HAVING min(x) IS NOT NULL
        |ORDER BY 1, 2, 3, 4, 5""".stripMargin)
      // Ordinary branches may precede or follow the distinct branch. Count
      // every matching row, including duplicates and incomplete tuples.
      val ordinaryTotals = "SELECT count(*) n, min(x), max(y) FROM tuples"
      val pairTotals = "SELECT count(DISTINCT x, y) n, min(y), max(x) FROM tuples"
      check(s"""$ordinaryTotals WHERE y IS NULL UNION ALL $pairTotals UNION ALL
        |$ordinaryTotals WHERE x > 9
        |ORDER BY 1, 2, 3""".stripMargin)
      check(s"$pairTotals WHERE x > 9 UNION ALL $ordinaryTotals WHERE x < 0")
      check("""SELECT g, count(y) n, min(x), max(y) FROM tuples GROUP BY g HAVING n > 0
        |UNION ALL SELECT g, count(DISTINCT x, y), min(y), max(x) FROM tuples GROUP BY g
        |UNION ALL SELECT g, count(*), min(x), max(y) FROM tuples WHERE y IS NULL GROUP BY g
        |ORDER BY 1, 2, 3, 4""".stripMargin)
      check("""SELECT v, count(DISTINCT k) FROM fact GROUP BY v UNION ALL
        |SELECT v, sum(k) FROM fact GROUP BY v ORDER BY 1, 2""".stripMargin, scans = 2)
      // An unrelated distinct count must not separate compatible ordinary branches.
      check("""SELECT v, count(*) FROM fact GROUP BY v UNION ALL
        |SELECT v, sum(k) FROM fact GROUP BY v UNION ALL
        |SELECT k, count(DISTINCT v) FROM fact GROUP BY k
        |ORDER BY 1, 2""".stripMargin, scans = 2)
      // Compact decimal keys retain their scale, including values that would
      // round together as doubles. Decimal128 keys keep separate scans.
      val amountPath = dir.resolve("amounts").toString
      spark.sql("""SELECT g, x, cast(v AS decimal(18,2)) price, cast(v AS decimal(19,2)) wide
        |FROM VALUES (1, 2, 9999999999999999.99), (1, 2, 9999999999999999.98),
        |(1, 2, 9999999999999999.99), (1, 3, NULL), (2, 3, NULL), (NULL, 4, -0.01)
        |AS t(g, x, v)""".stripMargin).write.parquet(amountPath)
      spark.read.parquet(amountPath).createOrReplaceTempView("amounts")
      // Preserve adjacent fixed-point keys, including groups present in just one branch.
      check("""SELECT price, count(*) n FROM amounts WHERE x <= 3 GROUP BY price
        |UNION ALL SELECT price, count(*) n FROM amounts WHERE x > 2 GROUP BY price
        |HAVING n > 0 ORDER BY 1, 2""".stripMargin)
      check("""SELECT price, g, count(DISTINCT x) FROM amounts GROUP BY g, price
        |UNION ALL SELECT price, g, count(DISTINCT x) FROM amounts WHERE x = 2
        |GROUP BY price, g ORDER BY 1, 2, 3""".stripMargin)
      val byPrice = "SELECT price, count(*) n FROM amounts"
      for (op <- Seq("=", "<=>")) {
        check(s"""SELECT l.price, l.n, r.n FROM ($byPrice GROUP BY price) l
          |LEFT JOIN ($byPrice WHERE x <= 3 GROUP BY price) r ON l.price $op r.price
          |ORDER BY 1""".stripMargin)
      }
      check("""SELECT wide, count(*) FROM amounts GROUP BY wide UNION ALL
        |SELECT wide, count(*) FROM amounts WHERE x > 2 GROUP BY wide
        |ORDER BY 1, 2""".stripMargin, scans = 2)
      check("""SELECT g, count(DISTINCT price) n, count(*) FROM amounts GROUP BY g
        |UNION ALL SELECT g, count(DISTINCT IF(x = 2, price, NULL)) n, count(*) FROM amounts
        |WHERE x > 2 GROUP BY g HAVING n = 0 ORDER BY 1, 2, 3""".stripMargin)
      check("""SELECT count(DISTINCT price, x) FROM amounts WHERE x > 4
        |UNION ALL SELECT count(DISTINCT x, price) FROM amounts ORDER BY 1""".stripMargin)
      check("""SELECT count(DISTINCT wide) FROM amounts WHERE x > 3
        |UNION ALL SELECT count(DISTINCT wide) FROM amounts ORDER BY 1""".stripMargin, scans = 2)
      val priceBounds = "SELECT count(DISTINCT v), min(price), max(price) FROM fact"
      check(s"$priceBounds WHERE k > 100 UNION ALL $priceBounds WHERE k < 25 ORDER BY 1")
      check(s"$priceBounds WHERE k > 100 UNION ALL $priceBounds WHERE k < 0")
      val approx = "SELECT count(DISTINCT v), min(cast(price AS DOUBLE)) FROM fact"
      check(s"$approx WHERE k < 20 UNION ALL $approx WHERE k > 50 ORDER BY 2", scans = 2)
      // Duplicates contribute once to a distinct sum and still count as rows.
      // A present group of nulls has a null sum, even when HAVING keeps it.
      val uniqueValues = "SELECT g, sum(DISTINCT y) s, count(DISTINCT y) n, count(*) FROM tuples"
      check(s"""$uniqueValues GROUP BY g UNION ALL
        |$uniqueValues WHERE x = 2 GROUP BY g HAVING n = 0
        |ORDER BY 1, 2, 3, 4""".stripMargin)
      val uniqueTotal = "SELECT sum(DISTINCT y) FROM tuples"
      check(s"$uniqueTotal WHERE x > 9 UNION ALL $uniqueTotal ORDER BY 1")
      check(s"$uniqueTotal WHERE x > 9 UNION ALL $uniqueTotal WHERE y IS NULL")
      check(s"""$uniqueTotal UNION ALL SELECT sum(DISTINCT x) FROM tuples
        |ORDER BY 1""".stripMargin, scans = 2)
      val uniqueLong = "SELECT sum(DISTINCT v) FROM fact"
      val longUnion = s"$uniqueLong WHERE k < 5 UNION ALL $uniqueLong ORDER BY 1"
      val sumByGroup = "SELECT g, count(DISTINCT x), sum(y) FROM tuples"
      val sumUnion = s"""$sumByGroup GROUP BY g UNION ALL
        |$sumByGroup WHERE x = 2 GROUP BY g ORDER BY 1, 2, 3""".stripMargin
      val distinctSums = """SELECT count(*) n, sum(DISTINCT v) total,
        |sum(DISTINCT if(k BETWEEN 3 AND 11, v, null)) early,
        |sum(DISTINCT v) FILTER (WHERE k BETWEEN 8 AND 15) later,
        |count(DISTINCT v) FILTER (WHERE k BETWEEN 8 AND 15) matched FROM fact""".stripMargin
      val pricePath = dir.resolve("bands").toString
      spark.sql("""SELECT g, x, cast(v AS decimal(10,2)) price, cast(v AS decimal(11,2)) wide
        |FROM VALUES (1, 2, 99999999.99), (1, 4, 99999999.99), (1, 3, 99999999.98),
        |(2, 3, NULL), (NULL, 5, -99999999.99), (NULL, 4, -0.01) AS t(g, x, v)""".stripMargin)
        .write.parquet(pricePath)
      spark.read.parquet(pricePath).createOrReplaceTempView("bands")
      // A projected grouping key can stay narrow until the final result.
      def groupingTypes(sql: String): Seq[DecimalType] = {
        spark.sql(sql).queryExecution.optimizedPlan.collect {
          case a: Aggregate => a.groupingExpressions.map(_.dataType).collect {
            case d: DecimalType => d
          }
        }.flatten
      }
      val groups = s"SELECT $widePrice p, g, count(*) n FROM bands " +
        s"GROUP BY $widePrice, g ORDER BY p, g"
      check(groups)
      assert(groupingTypes(groups) == Seq(DecimalType(10, 2)))
      val hidden = s"SELECT count(*) n FROM bands GROUP BY $widePrice ORDER BY n"
      check(hidden)
      check(hidden.replace("GROUP BY", "WHERE g < 0 GROUP BY"))
      assert(groupingTypes(hidden) == Seq(DecimalType(10, 2)))
      val lossy = groups.replace("decimal(38,18)", "decimal(30,0)")
      check(lossy)
      assert(groupingTypes(lossy) == Seq(DecimalType(30, 0)))
      val tooSmall = groups.replace("decimal(38,18)", "decimal(22,18)")
      assert(groupingTypes(tooSmall) == Seq(DecimalType(22, 18)))

      // Keep both integral keys narrow, including signed bounds and nulls.
      val idPath = dir.resolve("ids").toString
      spark.sql(s"""SELECT cast(k AS bigint) k, g FROM VALUES
        |(${Long.MinValue}, -1), (${Long.MaxValue}, 1), (${Long.MaxValue}, 1),
        |(NULL, 1), (0, NULL), (NULL, NULL) AS t(k, g)""".stripMargin).write.parquet(idPath)
      spark.read.parquet(idPath).createOrReplaceTempView("ids")
      val key = "cast(k AS decimal(38,19))"
      val code = "cast(g AS decimal(28,18))"
      val groupedIds = s"SELECT $key id, $code c, count(*) FROM ids " +
        s"GROUP BY $key, $code ORDER BY id, c"
      check(groupedIds)
      assert(groupingTypes(groupedIds).isEmpty)
      val distinctIds = s"SELECT count(DISTINCT $key, $code) FROM ids"
      check(distinctIds)
      assert(distinctTypes(distinctIds).isEmpty)
      // One fewer integral digit may overflow. Preserve the offending cast.
      assert(groupingTypes(groupedIds.replace("38,19", "38,20")) == Seq(DecimalType(38, 20)))
      assert(distinctTypes(distinctIds.replace("28,18", "27,18")) == Seq(DecimalType(27, 18)))

      def joinCasts(sql: String): Int = {
        spark.sql(sql).queryExecution.optimizedPlan.collect {
          case j: Join => j.condition.toSeq.flatMap(_.collect { case c: Cast => c }).size
        }.sum
      }
      val joinIds = """SELECT a.k, b.k, a.g, b.g FROM ids a LEFT JOIN ids b
        |ON cast(a.k AS decimal(38,19)) <=> cast(b.k AS decimal(38,19))
        |AND cast(a.g AS decimal(28,18)) = cast(b.g AS decimal(28,18))
        |ORDER BY 1, 2, 3, 4""".stripMargin
      check(joinIds, 2)
      assert(joinCasts(joinIds) == 0)
      assert(joinCasts(joinIds.replace("38,19", "38,20")) == 2)
      val joinPrices = """SELECT a.x, b.x FROM bands a JOIN bands b
        |ON cast(a.price AS decimal(38,18)) = cast(b.price AS decimal(38,18))
        |ORDER BY 1, 2""".stripMargin
      check(joinPrices, 2)
      assert(joinCasts(joinPrices) == 0)
      val roundedPrices = joinPrices.replace("38,18", "30,0")
      check(roundedPrices, 2)
      assert(joinCasts(roundedPrices) == 2)
      assert(joinCasts(joinPrices.replace("b.price", "b.wide")) == 2)

      // Signed decimal strings are unique, but their ordering is lexical.
      val textJoin = joinIds.replace("decimal(38,19)", "string").replace("decimal(28,18)", "string")
      check(textJoin, 2)
      assert(joinCasts(textJoin) == 0)
      assert(joinCasts(textJoin.replace("b.k AS", "b.g AS")) == 2)
      val orderedJoin = textJoin.replace("<=>", "<")
      check(orderedJoin, 2)
      assert(joinCasts(orderedJoin) == 2)
      val textGroups = groupedIds.replace("decimal(38,19)", "string")
        .replace("decimal(28,18)", "string")
      check(textGroups)
      val textCount = "SELECT count(DISTINCT cast(k AS string), cast(g AS string)) FROM ids"
      check(textCount)
      def checkNumericKeys(groupSql: String, countSql: String): Unit = {
        val groupKeys = spark.sql(groupSql).queryExecution.optimizedPlan.collect {
          case a: Aggregate => a.groupingExpressions
        }.flatten
        val countKeys = spark.sql(countSql).queryExecution.optimizedPlan.collect {
          case a: Aggregate => a.aggregateExpressions.flatMap(_.collect {
            case e: AggregateExpression if e.isDistinct => e.aggregateFunction.children
          }.flatten)
        }.flatten
        Seq(groupKeys, countKeys).foreach { keys =>
          assert(keys.map(_.dataType) == spark.table("ids").schema.map(_.dataType))
        }
      }
      checkNumericKeys(textGroups, textCount)

      // A constant prefix and suffix preserve equality only if both encodings agree.
      def formatted(id: String): String = s"concat('id-', cast($id AS string), '-v1')"
      val formattedJoin = textJoin.replace("cast(a.k AS string)", formatted("a.k"))
        .replace("cast(b.k AS string)", formatted("b.k"))
      check(formattedJoin, 2)
      assert(joinCasts(formattedJoin) == 0)
      val differentPrefix = formattedJoin.replace(formatted("b.k"),
        formatted("b.k").replace("id-", "other-"))
      check(differentPrefix, 2)
      assert(joinCasts(differentPrefix) == 2)
      val ambiguous = formattedJoin.replace("'-v1'", "cast(a.g AS string)")
      assert(joinCasts(ambiguous) == 4)
      val groupedText = textGroups.replace("cast(k AS string)", formatted("k"))
      val countedText = textCount.replace("cast(k AS string)", formatted("k"))
      check(groupedText)
      check(countedText)
      checkNumericKeys(groupedText, countedText)

      // Literal lookups must round-trip through the complete binary encoding.
      def lookup(predicate: String, rewritten: Boolean = true, table: String = "ids"): Unit = {
        val query = s"SELECT k, g FROM $table WHERE $predicate ORDER BY k, g"
        check(query)
        val filters = spark.sql(query).queryExecution.optimizedPlan.collect {
          case f: Filter => f.condition
        }
        assert(filters.nonEmpty && filters.exists(_.exists(_.isInstanceOf[Cast])) != rewritten,
          filters)
      }
      val id = formatted("k")
      lookup(s"$id = 'id-${Long.MaxValue}-v1'")
      lookup(s"'id-${Long.MinValue}-v1' <=> $id")
      lookup(s"$id IN ('id-0-v1', 'id-${Long.MaxValue}-v1', NULL)")
      lookup("cast(g AS string) NOT IN ('1', '2')")
      lookup("concat('π', cast(g AS string)) = 'π-1'")
      lookup(s"$id IN ('id-00-v1', 'id-0-v1')", rewritten = false)
      lookup(s"$id = 'id-0-v2'", rewritten = false)
      lookup("cast(g AS string) = '2147483648'", rewritten = false)
      lookup("cast(g AS string) = '+1'", rewritten = false)
      lookup("cast(g AS string) < '2'", rewritten = false)

      val dates = dir.resolve("dates").toString
      spark.sql("""SELECT * FROM VALUES (DATE '1969-12-31', 1), (DATE '2000-02-29', 2),
        |(DATE '2000-03-01', 3), (NULL, 4) AS t(k, g)""".stripMargin).write.parquet(dates)
      spark.read.parquet(dates).createOrReplaceTempView("dates")
      val day = "cast(k AS string)"
      lookup(s"$day IN ('1969-12-31', '2000-02-29', NULL)", table = "dates")
      lookup(s"$day = '2000-2-29'", rewritten = false, table = "dates")
      lookup(s"$day = '2001-02-29'", rewritten = false, table = "dates")
      lookup("cast(cast(k AS timestamp) AS string) = '2000-02-29 00:00:00'",
        rewritten = false, table = "dates")

      // Only existence matters for semi and anti joins. Duplicate build keys
      // must not multiply probe rows, and null matching depends on the operator.
      def localKeys(sql: String, eliminated: Boolean = true): Unit = {
        check(sql)
        val plan = spark.sql(sql).queryExecution.optimizedPlan
        assert(plan.exists(_.isInstanceOf[Join]) != eliminated, plan)
      }
      for (kind <- Seq("SEMI", "ANTI"); op <- Seq("=", "<=>")) {
        val query = s"SELECT k, g FROM ids LEFT $kind JOIN " +
          s"(VALUES (0L), (0L), (${Long.MaxValue}L), (NULL)) t(x) ON x $op k ORDER BY k, g"
        localKeys(query)
        localKeys(query.replace(", (NULL)", ""))
        localKeys(query.replace("0L", "1L").replace(s"${Long.MaxValue}L", "2L"))
      }
      localKeys("""SELECT k, g FROM dates LEFT SEMI JOIN
        |(VALUES (DATE '1969-12-31'), (DATE '2000-02-29')) t(x) ON k = x
        |ORDER BY k, g""".stripMargin)
      val lookupJoin = "SELECT k, g FROM ids LEFT SEMI JOIN (VALUES (0L), (1L)) t(x) ON k = x"
      localKeys(lookupJoin + " AND g > x ORDER BY k, g", eliminated = false)
      localKeys(lookupJoin.replace("LEFT SEMI", "LEFT OUTER") + " ORDER BY k, g")
      val oversized = (0 to 256).map(i => s"(${i}L)").mkString(", ")
      localKeys(lookupJoin.replace("(0L), (1L)", oversized) + " ORDER BY k, g", eliminated = false)

      // A one-sided comparison only needs the most permissive threshold.
      val thresholds = "(VALUES (1L), (NULL), (0L), (1L)) t(x)"
      for (kind <- Seq("SEMI", "ANTI")) {
        val query = s"SELECT * FROM ids LEFT $kind JOIN $thresholds ON "
        for (op <- Seq("<", "<=", ">", ">=")) {
          localKeys(query + s"k $op x ORDER BY k, g")
          localKeys(query + s"x $op k ORDER BY k, g")
        }
        // No witness exists. Spark can skip the probe entirely for the semi join.
        check(query.replace(thresholds, "(VALUES (CAST(NULL AS BIGINT))) t(x)") +
          "k > x ORDER BY k, g", scans = if (kind == "SEMI") 0 else 1)
        localKeys(query.replace(thresholds, s"(VALUES $oversized) t(x)") +
          "k > x ORDER BY k, g", eliminated = false)
      }
      localKeys(s"SELECT * FROM ids JOIN $thresholds ON k < x ORDER BY k, g, x",
        eliminated = false)

      // Overlap, adjacency, duplicates and unusable bounds must preserve gaps.
      val localBands = "(-4L, -2L), (-3L, 0L), (-2L, -1L), (0L, 0L), (2L, 4L), " +
        "(2L, 4L), (NULL, 8L), (1L, NULL), (5L, 4L), " +
        s"(${Long.MinValue}L, ${Long.MinValue}L), (${Long.MaxValue}L, ${Long.MaxValue}L)"
      val separate = (0 to 8).map(i => s"(${3 * i}L, ${3 * i + 1}L)").mkString(", ")
      for (kind <- Seq("SEMI", "ANTI")) {
        def rangeQuery(rows: String, predicate: String): String =
          s"SELECT * FROM ids LEFT $kind JOIN (VALUES $rows) t(lo, hi) " +
            s"ON $predicate ORDER BY k, g"
        localKeys(rangeQuery(localBands, "lo <= k AND k <= hi"))
        localKeys(rangeQuery(localBands, "hi > k AND k > lo"))
        localKeys(rangeQuery(localBands, "k >= lo AND k < hi"))
        localKeys(rangeQuery(localBands, "(lo <= k AND k < hi) OR k <=> lo"))
        localKeys(rangeQuery(separate, "(lo <= k AND k <= hi) OR k = hi"), eliminated = false)
        localKeys(rangeQuery(separate, "k >= lo AND k <= hi"), eliminated = false)
        localKeys(rangeQuery(localBands, "k > lo AND k > hi"), eliminated = false)
      }

      // Disjunction permits independent witnesses, including a null-safe
      // match on one key when the other comparison is unknown.
      for (kind <- Seq("SEMI", "ANTI")) {
        def alternatives(n: Int, predicate: String): String = {
          val rows = Seq("(NULL, 2)", "(0L, NULL)") ++ Seq.fill(n - 2)("(3L, 4)")
          s"SELECT * FROM ids LEFT $kind JOIN (VALUES ${rows.mkString(", ")}) t(x, y) " +
            s"ON $predicate ORDER BY k, g"
        }
        localKeys(alternatives(9, "x = k OR g = y"))
        localKeys(alternatives(256, "k <=> x OR y <=> g"))
        localKeys(alternatives(9, "x < k OR g = y OR y < g"))
        localKeys(alternatives(257, "k = x OR g = y"), eliminated = false)
        localKeys(alternatives(9, "k = x OR g + 1 = y"), eliminated = false)
        localKeys(alternatives(9, "k = x OR (g > y AND k < x)"), eliminated = false)

        // Keep gaps between bands. A null endpoint disables only its own arm.
        val bands = Seq("(NULL, 4L, 1, 2)", "(1L, 2L, NULL, 3)", "(4L, 6L, 3, 4)") ++
          Seq.fill(6)("(-1L, 0L, 5, 4)")
        val either = s"SELECT * FROM ids LEFT $kind JOIN (VALUES ${bands.mkString(", ")}) " +
          "t(lo, hi, a, b) ON (lo <= k AND hi > k) OR (g >= a AND g < b)"
        localKeys(either + " ORDER BY k, g")
        localKeys(either + " OR k = hi ORDER BY k, g", eliminated = false)
        localKeys(either.replace("g < b", "g > b") + " ORDER BY k, g", eliminated = false)
      }

      // Preserve both key columns and their order when either input is local.
      val uniqueLocalKeys = "(VALUES (0L), (1L), (NULL)) t(x)"
      for (op <- Seq("=", "<=>")) {
        val inner = s"SELECT * FROM ids JOIN $uniqueLocalKeys ON k $op x ORDER BY k, g"
        localKeys(inner)
        localKeys(s"SELECT * FROM $uniqueLocalKeys JOIN ids ON x $op k ORDER BY k, g")
        localKeys(inner.replace("(1L)", "(0L)"), eliminated = false)
        localKeys(inner.replace("(1L)", "(NULL)"), eliminated = op == "=")
        localKeys(inner.replace("ORDER BY", "AND g > x ORDER BY"), eliminated = false)
      }
      localKeys("""SELECT k, x, g FROM dates JOIN
        |(VALUES (DATE '1969-12-31'), (DATE '2000-02-29')) t(x) ON x = k
        |ORDER BY k, g""".stripMargin)
      val payload = "(VALUES (5, 0L), (NULL, 1L), (7, NULL)) t(y, x)"
      for (op <- Seq("=", "<=>")) {
        val query = s"SELECT * FROM ids JOIN $payload ON k $op x ORDER BY k, g, y"
        localKeys(query)
        localKeys(s"SELECT * FROM $payload JOIN ids ON x $op k ORDER BY k, g, y")
        localKeys(query.replace("1L", "0L"), eliminated = false)
        localKeys(query.replace("1L", "NULL"), eliminated = op == "=")
        val outer = query.replace("ids JOIN", "ids LEFT JOIN")
        localKeys(outer)
        localKeys(s"SELECT * FROM $payload RIGHT JOIN ids ON x $op k ORDER BY k, g, y")
        localKeys(outer.replace("1L", "0L"), eliminated = false)
        localKeys(outer.replace("1L", "NULL"), eliminated = op == "=")
        localKeys(outer.replace("LEFT JOIN", "FULL JOIN"), eliminated = false)
        localKeys(s"SELECT * FROM ids LEFT JOIN $uniqueLocalKeys ON k $op x ORDER BY k, g")
      }
      // Test the bound on the matched row, including a null-safe match on NULL.
      val limits = s"(VALUES (0, ${Long.MaxValue}L), (NULL, 0L), (1, NULL)) t(y, x)"
      for (op <- Seq("=", "<=>")) {
        val bounded = s"SELECT * FROM ids JOIN $limits ON k $op x AND g >= y ORDER BY k, g, y"
        localKeys(bounded)
        localKeys(s"SELECT * FROM $limits JOIN ids ON y < g AND x $op k ORDER BY k, g, y")
        localKeys(bounded.replace("(NULL, 0L)", "(NULL, NULL)"))
        localKeys(bounded.replace("(NULL, 0L)", "(0, NULL)"), eliminated = op == "=")
        localKeys(bounded.replace("ids JOIN", "ids LEFT JOIN"), eliminated = false)
        localKeys(bounded.replace("(NULL, 0L)", s"(1, ${Long.MaxValue}L)"), eliminated = false)
      }
      localKeys("""SELECT * FROM ids JOIN (VALUES (0, 2, NULL), (-1, 1, 0L)) t(lo, hi, x)
        |ON g >= lo AND k <=> x AND hi > g ORDER BY k, g""".stripMargin)
      // Two payloads share the same budget of eight conditional branches.
      val localLabels = "(VALUES (1, 0L, 7), (2, 1L, NULL), (3, NULL, 9), (4, 2L, 8)) t(y, x, z)"
      val labelJoin = s"SELECT * FROM ids JOIN $localLabels ON k <=> x ORDER BY k, g, y"
      localKeys(labelJoin)
      localKeys(labelJoin.replace("1L, NULL", "0L, NULL"), eliminated = false)
      localKeys(labelJoin.replace("(4, 2L, 8)", "(4, 2L, 8), (5, 3L, 9)"), eliminated = false)
      localKeys(s"SELECT * FROM $localLabels RIGHT JOIN ids ON k = x ORDER BY k, g, y")
      localKeys("""SELECT * FROM dates JOIN (VALUES (DATE '1969-12-31', DATE '2000-02-29'),
        |(DATE '2000-02-29', NULL)) t(x, y) ON k = x ORDER BY k, g""".stripMargin)
      val lookupPayload = "SELECT * FROM ids JOIN (VALUES (0L, 1), (1L, 2)) t(x, y)" +
        " ON k = x ORDER BY k, g"
      localKeys(lookupPayload)
      localKeys(lookupPayload.replace("(0L, 1), (1L, 2)", "(0L, 'a')"), eliminated = false)
      val oversizedPayload = (0 to 8).map(i => s"(${i}L, $i)").mkString(", ")
      localKeys(lookupPayload.replace("(0L, 1), (1L, 2)", oversizedPayload), eliminated = false)
      localKeys(s"SELECT * FROM ids JOIN (VALUES $oversized) t(x) ON k = x ORDER BY k, g",
        eliminated = false)

      // Composite membership must reject cross-pairs and retain null probes
      // in anti joins unless both comparisons match the same build row.
      val localKeyPairs = s"(VALUES (1, ${Long.MaxValue}L), (2, 0L), (NULL, 0L), (1, NULL)) t(y, x)"
      val labeledPairs = s"""(VALUES (1, 7, ${Long.MaxValue}L), (1, NULL, NULL),
        |(NULL, 8, 0L), (2, 9, 0L)) t(y, label, x)""".stripMargin
      for (first <- Seq("=", "<=>"); second <- Seq("=", "<=>")) {
        val on = s"ON k $first x AND y $second g ORDER BY k, g"
        val query = s"SELECT * FROM ids JOIN $localKeyPairs $on"
        localKeys(query)
        localKeys(s"SELECT * FROM $localKeyPairs JOIN ids $on")
        localKeys(query.replace("(2, 0L)", "(NULL, 0L)"), eliminated = second == "=")
        val labeled = s"SELECT * FROM ids JOIN $labeledPairs $on"
        localKeys(labeled)
        localKeys(s"SELECT * FROM $labeledPairs JOIN ids $on")
        // A partial match must null out both build keys as well as the label.
        val outer = s"SELECT * FROM ids LEFT JOIN $labeledPairs $on"
        localKeys(outer)
        localKeys(s"SELECT * FROM $labeledPairs RIGHT JOIN ids $on")
        localKeys(outer.replace("(2, 9, 0L)", "(NULL, 9, 0L)"), eliminated = second == "=")
        localKeys(outer.replace("(2, 9, 0L)", s"(1, 9, ${Long.MaxValue}L)"),
          eliminated = false)
        // Payload differences cannot make duplicate keys unique.
        localKeys(labeled.replace("(2, 9, 0L)", "(NULL, 9, 0L)"), eliminated = second == "=")
        localKeys(labeled.replace("(2, 9, 0L)", s"(1, 9, ${Long.MaxValue}L)"),
          eliminated = false)
        for (kind <- Seq("SEMI", "ANTI")) {
          localKeys(s"SELECT * FROM ids LEFT $kind JOIN $localKeyPairs $on")
        }
      }
      // The last key distinguishes rows with identical prefixes, including
      // null-safe matches. Only duplicate complete keys prevent projection.
      val localTriples = "(VALUES (1, 2, 3, 7), (1, 2, NULL, 8), (2, 2, 3, NULL)) t(a, b, c, v)"
      val onTriple = "ON x = b AND (c <=> y AND g = a) ORDER BY g, x, y"
      localKeys(s"SELECT * FROM tuples JOIN $localTriples $onTriple")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $localTriples $onTriple")
      localKeys(s"SELECT * FROM $localTriples JOIN tuples $onTriple")
      val duplicateKey = localTriples.replace("NULL, 8", "3, 8")
      localKeys(s"SELECT * FROM tuples JOIN $duplicateKey $onTriple, v",
        eliminated = false)
      for (kind <- Seq("SEMI", "ANTI")) {
        localKeys(s"SELECT * FROM tuples LEFT $kind JOIN $duplicateKey $onTriple")
      }
      // The duplicate 0L key has a null bound and cannot match.
      val boundedLocalPairs = s"SELECT * FROM ids JOIN $localKeyPairs ON k = x AND g > y"
      localKeys(boundedLocalPairs)
      localKeys(boundedLocalPairs.replace("(NULL, 0L)", "(1, 0L)"), eliminated = false)
      localKeys(s"SELECT * FROM ids JOIN (VALUES $oversizedPayload) t(x, y) " +
        "ON k <=> x AND g <=> y", eliminated = false)

      // A key and both bounds must match the same row. UNKNOWN must keep an anti probe.
      val keyedBands = s"""(VALUES (0, 1, ${Long.MaxValue}L), (2, 4, ${Long.MaxValue}L),
         |(1, 3, NULL), (NULL, 2, 0L)) t(lo, hi, x)""".stripMargin
      for (kind <- Seq("SEMI", "ANTI"); op <- Seq("=", "<=>")) {
        val query = s"SELECT * FROM ids LEFT $kind JOIN $keyedBands ON "
        localKeys(query + s"k $op x AND g >= lo ORDER BY k, g")
        localKeys(query + s"x $op k AND lo <= g AND g < hi ORDER BY k, g")
        localKeys(query + s"k $op x OR (lo <= g AND g < hi) ORDER BY k, g")
        localKeys(query + s"k $op x AND lo <= g AND g < hi AND g <> lo ORDER BY k, g",
          eliminated = false)
      }

      // Bands may overlap across keys, but never within a matching key.
      val rates = "(VALUES (0L, 2, 4), (0L, 0, 2), (1L, 0, 4), (NULL, 1, 2)) t(x, lo, hi)"
      for (op <- Seq("=", "<=>")) {
        val on = s"ON lo <= g AND x $op k AND g < hi ORDER BY k, g, lo"
        val query = s"SELECT * FROM ids JOIN $rates $on"
        localKeys(query)
        localKeys(s"SELECT * FROM $rates JOIN ids $on")
        localKeys(s"SELECT * FROM ids LEFT JOIN $rates $on")
        localKeys(s"SELECT * FROM $rates RIGHT JOIN ids $on")
        localKeys(query.replace("g < hi", "g <= hi"), eliminated = false)
        localKeys(query.replace("(0L, 2, 4)", "(NULL, 0, 4)").replace("x = k", "x <=> k"),
          eliminated = false)
      }

      // Overlap and duplicate intervals never multiply a semi join result.
      // A missing bound cannot match, even when the other comparison is true.
      val localIntervals =
        "(VALUES (-2L, 0L), (0L, 1L), (0L, 1L), (4L, NULL), (NULL, 8L)) t(lo, hi)"
      for (kind <- Seq("SEMI", "ANTI")) {
        val query = s"SELECT * FROM ids LEFT $kind JOIN $localIntervals ON "
        localKeys(query + "k BETWEEN lo AND hi ORDER BY k, g")
        localKeys(query + "lo < k AND hi > k ORDER BY k, g")
        localKeys(query + "k >= lo AND k < hi AND g > lo ORDER BY k, g", eliminated = false)
        localKeys(s"""SELECT * FROM dates LEFT $kind JOIN
          |(VALUES (DATE '1969-12-31', DATE '2000-02-29')) t(lo, hi)
          |ON lo <= k AND k < hi ORDER BY k, g""".stripMargin)
      }
      // Null bounds cannot match. The three remaining intervals fit the expansion.
      localKeys(s"SELECT * FROM ids JOIN $localIntervals ON k BETWEEN lo AND hi ORDER BY k, g, lo")
      // Adjacent half-open ranges can share an endpoint. Restore the payload
      // from the original build row, including nulls, after sorting the bounds.
      val bands = "(VALUES (1L, 3L, 7), (-2L, 0L, 5), (0L, 1L, NULL)) t(lo, hi, label)"
      val bandJoin = s"SELECT * FROM ids JOIN $bands ON lo <= k AND k < hi ORDER BY k, g"
      localKeys(bandJoin)
      val outerBands = bandJoin.replace("ids JOIN", "ids LEFT JOIN")
      localKeys(outerBands)
      val bandLabels = bands.replace("3L, 7", "3L, 'high'").replace("0L, 5", "0L, ''")
      val labeledBands = outerBands.replace(bands, bandLabels)
      localKeys(labeledBands)
      localKeys(s"SELECT * FROM $bandLabels JOIN ids ON hi > k AND k >= lo ORDER BY k, g")
      // Shared endpoints and duplicate bands must emit every match. A null
      // probe still gets exactly one null-extended row on either join side.
      val overlappingBands = labeledBands.replace("k < hi", "k <= hi") + ", lo"
      localKeys(overlappingBands)
      localKeys(s"SELECT * FROM $bandLabels RIGHT JOIN ids ON hi >= k AND k >= lo " +
        "ORDER BY k, g, lo")
      localKeys(overlappingBands.replace("(-2L, 0L, '')", "(-2L, 0L, ''), (-2L, 0L, '')"))
      val repeatedBand = "(0L, 1L, NULL)"
      val fiveBands = overlappingBands.replace(repeatedBand,
        List.fill(3)(repeatedBand).mkString(","))
      localKeys(fiveBands, eliminated = false)
      localKeys(fiveBands.replace("LEFT JOIN", "JOIN"), eliminated = false)
      localKeys(labeledBands.replace("high", "é" * 16))
      localKeys(labeledBands.replace("high", "é" * 17), eliminated = false)
      localKeys(s"SELECT * FROM $bands RIGHT JOIN ids ON hi > k AND k >= lo ORDER BY k, g")
      localKeys(outerBands.replace("(1L, 3L, 7)", "(2L, 3L, 7)"))
      localKeys(outerBands.replace("k < hi", "k <= hi") + ", lo")
      localKeys(outerBands.replace("(1L, 3L, 7)", "(0L, 1L, 7)") + ", label")
      localKeys(outerBands.replace("LEFT JOIN", "FULL JOIN"), eliminated = false)
      // Adjacent cents near the Decimal64 limit are indistinguishable as doubles.
      val priceBands = """(VALUES (9999999999999999.98, 9999999999999999.99, 1.25),
        |(-0.01, 9999999999999999.98, NULL)) t(lo, hi, fee)""".stripMargin
      val priceJoin = s"SELECT * FROM amounts LEFT JOIN $priceBands " +
        "ON lo <= price AND price < hi ORDER BY g, x, price, lo"
      localKeys(priceJoin)
      localKeys(priceJoin.replace("LEFT JOIN", "JOIN"))
      localKeys(priceJoin.replace("price < hi", "price <= hi"), eliminated = false)
      localKeys(priceJoin.replace("price", "wide"), eliminated = false)
      for (kind <- Seq("SEMI", "ANTI")) {
        localKeys(s"SELECT * FROM amounts LEFT $kind JOIN $priceBands " +
          "ON price BETWEEN lo AND hi ORDER BY g, x, price")
      }
      localKeys("""SELECT * FROM dates LEFT JOIN (VALUES
        |(DATE '1969-12-31', DATE '1970-01-01')) t(lo, hi)
        |ON k BETWEEN lo AND hi ORDER BY k, g""".stripMargin)
      localKeys(s"SELECT * FROM $bands JOIN ids ON hi > k AND k >= lo ORDER BY k, g")
      // Inner joins retain duplicate matches but drop null and unmatched probes.
      localKeys(bandJoin.replace("k < hi", "k <= hi") + ", lo")
      localKeys(bandJoin.replace("(1L, 3L, 7)", "(0L, 1L, 7)") + ", label")
      localKeys(s"SELECT * FROM $bandLabels JOIN ids ON hi >= k AND k >= lo ORDER BY k, g, lo")
      localKeys(overlappingBands.replace("LEFT JOIN", "JOIN").replace(repeatedBand,
        s"$repeatedBand, $repeatedBand"))
      localKeys(bandJoin.replace("(1L, 3L, 7)", "(3L, 1L, 7)"), eliminated = false)
      localKeys(bandJoin.replace("k < hi", "g < hi"), eliminated = false)
      localKeys("""SELECT * FROM dates JOIN (VALUES
        |(DATE '1969-12-31', DATE '1970-01-01'), (DATE '2000-02-29', DATE '2000-03-01'))
        |t(lo, hi) ON k BETWEEN lo AND hi ORDER BY k, g""".stripMargin)
      // No single axis separates all pairs. The first and last boxes
      // overlap when the shared endpoint becomes inclusive.
      val boxes = """(VALUES (0, 3, 0, 4, 7), (0, 3, 4, 6, NULL),
        |(3, 6, 0, 6, 9)) t(x1, x2, y1, y2, label)""".stripMargin
      val inBox = "ON x1 <= x AND x < x2 AND y >= y1 AND y2 > y ORDER BY g, x, y, label"
      localKeys(s"SELECT * FROM tuples JOIN $boxes $inBox")
      localKeys(s"SELECT * FROM $boxes JOIN tuples $inBox")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $boxes $inBox")
      localKeys(s"SELECT * FROM $boxes RIGHT JOIN tuples $inBox")
      val touching = inBox.replace("x < x2", "x <= x2")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $boxes $touching")
      val overlappingBoxes = boxes.replace("3, 6, 0, 6", "2, 6, 0, 4")
      localKeys(s"SELECT * FROM tuples JOIN $overlappingBoxes $inBox")
      localKeys(s"SELECT * FROM $overlappingBoxes JOIN tuples $inBox")
      localKeys(s"SELECT * FROM $overlappingBoxes RIGHT JOIN tuples $inBox")
      // Duplicate build rows both match (2, 3). A null probe still produces
      // just one unmatched outer row. Five boxes exceed the expansion limit.
      val box = "(2, 6, 0, 4, 9)"
      val duplicate = overlappingBoxes.replace(box, s"$box, $box")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $duplicate $inBox")
      val five = overlappingBoxes.replace(box, s"$box, $box, $box")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $five $inBox", eliminated = false)
      // A probe matching both arms counts once per build row, including duplicates.
      // A null bound in the first arm does not rule out a match in the second.
      val eitherAxis = "ON (x1 <= x AND x < x2) OR (y1 <= y AND y < y2) ORDER BY g, x, y, label"
      localKeys(s"SELECT * FROM tuples LEFT JOIN $duplicate $eitherAxis")
      localKeys(s"SELECT * FROM $duplicate RIGHT JOIN tuples $eitherAxis")
      localKeys(s"SELECT * FROM tuples JOIN $overlappingBoxes $eitherAxis")
      val unknown = boxes.replace("0, 3, 0, 4", "NULL, 3, 0, 4")
      localKeys(s"SELECT * FROM $unknown JOIN tuples $eitherAxis")
      localKeys(s"SELECT * FROM tuples LEFT JOIN $five $eitherAxis", eliminated = false)
      val tooMany = (0 to 6).map(i => s"($i, ${i + 1}, 0, 1, 1)").mkString(", ")
      localKeys(s"SELECT * FROM tuples JOIN (VALUES $tooMany) t(x1, x2, y1, y2, label) $inBox",
        eliminated = false)
      // Membership checks the entire box per build row, even for overlapping
      // boxes. An unknown bound cannot disqualify an otherwise unmatched anti row.
      for (kind <- Seq("SEMI", "ANTI")) {
        def membership(boxes: String, predicate: String, eliminated: Boolean = true): Unit = {
          localKeys(s"SELECT * FROM tuples LEFT $kind JOIN $boxes ON $predicate ORDER BY g, x, y",
            eliminated)
        }
        val axes = "x >= x1 AND x < x2 AND y >= y1 AND y < y2"
        membership(overlappingBoxes, axes)
        membership(overlappingBoxes.replace("2, 6, 0, 4", "2, 6, NULL, 4"), axes)
        membership(overlappingBoxes, "(x >= x1 AND x < x2) OR (y >= y1 AND y < y2)")
        membership(overlappingBoxes, axes + " AND g > y1", eliminated = false)
        membership(s"(VALUES $tooMany) t(x1, x2, y1, y2, label)", axes, eliminated = false)
      }
      // Overlapping ranges collapse to a single predicate, up to the local build limit.
      def overlappingRanges(count: Int): String = {
        val rows = (0 until count).map(i => s"(${i}L, ${i + 1}L)").mkString(", ")
        s"SELECT * FROM ids LEFT SEMI JOIN (VALUES $rows) t(lo, hi) " +
          "ON k BETWEEN lo AND hi ORDER BY k, g"
      }
      localKeys(overlappingRanges(9))
      localKeys(overlappingRanges(256))
      localKeys(overlappingRanges(257), eliminated = false)

      // A delimiter separates the signed fields. Any null makes the entire
      // key null, so null-safe equality must still match different null tuples.
      def pair(k: String, g: String): String =
        s"concat(cast($k AS string), '/', cast($g AS string))"
      val pairJoin = s"SELECT a.k, b.k, a.g, b.g FROM ids a LEFT JOIN ids b " +
        s"ON ${pair("a.k", "a.g")} = ${pair("b.k", "b.g")} ORDER BY 1, 2, 3, 4"
      check(pairJoin, 2)
      assert(joinCasts(pairJoin) == 0)
      val nullSafe = pairJoin.replace(" = ", " <=> ")
      check(nullSafe, 2)
      assert(joinCasts(nullSafe) == 4)
      assert(joinCasts(pairJoin.replace("'/'", "'0'")) == 4)
      assert(joinCasts(pairJoin.replaceFirst("'/'", "'|'")) == 4)
      val negated = pairJoin.replace("ON ", "ON NOT (").replace(" ORDER BY", ") ORDER BY")
      check(negated, 2)
      assert(joinCasts(negated) == 4)
      assert(joinCasts(pairJoin.replace("b.k AS", "b.g AS")) == 4)
      val tripleJoin = pairJoin.replace("a.g AS", "a.g AS string), '/', cast(a.k AS")
        .replace("b.g AS", "b.g AS string), '/', cast(b.k AS")
      check(tripleJoin, 2)
      assert(joinCasts(tripleJoin) == 6)
      val extra = pairJoin.replace(" ORDER BY", " AND a.k = b.k ORDER BY")
      check(extra, 2)
      assert(joinCasts(extra) == 0)

      val priceSums = """SELECT count(*), sum(DISTINCT price),
        |sum(DISTINCT CASE WHEN x BETWEEN 2 AND 3 THEN price END),
        |sum(DISTINCT price) FILTER (WHERE x BETWEEN 3 AND 4),
        |count(DISTINCT price) FILTER (WHERE x BETWEEN 3 AND 4) FROM bands""".stripMargin
      val ratesPath = dir.resolve("rates").toString
      spark.sql("""SELECT g, x, cast(v AS decimal(8,2)) rate,
        |cast(v AS decimal(9,2)) wider, cast(x AS decimal(8,2)) amount
        |FROM VALUES (1, 2, 999999.99), (1, 4, 999999.99), (1, 3, 999999.98),
        |(2, 2, 999999.99), (2, 2, 999999.99), (2, 3, NULL), (NULL, 5, -999999.99),
        |(NULL, 4, -0.01) AS t(g, x, v)""".stripMargin)
        .write.parquet(ratesPath)
      spark.read.parquet(ratesPath).createOrReplaceTempView("rates")
      val averages = """SELECT avg(DISTINCT CASE WHEN x BETWEEN 2 AND 3 THEN rate END),
        |avg(DISTINCT rate) FILTER (WHERE x BETWEEN 3 AND 5) FROM rates""".stripMargin
      def checkAverages(): Unit = {
        val mixed = averages.replace("SELECT ",
          "SELECT count(*), count(DISTINCT rate), sum(DISTINCT rate), avg(DISTINCT rate), ")
        // One rate has several matching pairs. A null g excludes the pair
        // but must not exclude its rate from the unary measures.
        val nested = mixed.replace("SELECT ", """SELECT count(DISTINCT g, rate),
          |sum(DISTINCT rate) FILTER (WHERE x BETWEEN 3 AND 5), """.stripMargin)
        Seq(averages, mixed, mixed + " WHERE x < 0", mixed + " WHERE rate IS NULL",
          nested, nested + " WHERE x < 0", nested + " WHERE g IS NULL",
          nested.replace("SELECT ", "SELECT g, ") + " GROUP BY g ORDER BY g",
          mixed.replace("SELECT ", "SELECT g, ") + " GROUP BY g ORDER BY g").foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(!plan.exists(_.isInstanceOf[Expand]) &&
            plan.toString.contains("_tuple_mask"), plan)
        }
        // The same pair can have several matching triples. A null g
        // invalidates the triple but still allows the (rate, x) pair.
        val levels = mixed.replace("SELECT ", """SELECT count(DISTINCT x, g, rate),
          |count(DISTINCT rate, x) FILTER (WHERE x BETWEEN 2 AND 4),
          |count(DISTINCT x, if(x > 2, g, null), rate) AS eligible, """.stripMargin)
        Seq(levels, levels + " WHERE x < 0", levels + " WHERE g IS NULL",
          levels.replace("SELECT ", "SELECT g, ") + " GROUP BY g ORDER BY g").foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(!plan.exists(_.isInstanceOf[Expand]), plan)
          assert(plan.collect { case a: Aggregate => a }.size == 4, plan)
        }
        val nonNested = levels.replace("rate, x)", "g, x)")
        check(nonNested)
        assert(spark.sql(nonNested).queryExecution.optimizedPlan.exists(_.isInstanceOf[Expand]))
        val byRate = nested.replace("g, rate", "rate, x")
        check(byRate)
        assert(!spark.sql(byRate).queryExecution.optimizedPlan.exists(_.isInstanceOf[Expand]))
        val unrelated = nested.replace("g, rate", "g, x")
        check(unrelated)
        assert(!spark.sql(unrelated).queryExecution.optimizedPlan.toString.contains("_tuple_mask"))
        // Equal slot types do not make independent keys interchangeable.
        // Only rate values belong in the sum and average, even for null g.
        val independent = mixed.replace("SELECT ", """SELECT count(DISTINCT amount, g),
          |count(DISTINCT amount, if(x > 2, g, null)),
          |count(DISTINCT if(x < 4, amount, null), g), """.stripMargin)
        Seq(independent, independent + " WHERE x < 0", independent + " WHERE g IS NULL",
          independent.replace("SELECT ", "SELECT g, ") + " GROUP BY g ORDER BY g").foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(plan.collect { case e: Expand => e.projections.size } == Seq(2), plan)
          assert(plan.toString.contains("_tuple_id"), plan)
        }
        // Wider decimals and integral inputs can lose precision in a double accumulator.
        Seq("wider", "x").foreach { key =>
          val sql = averages.replace("rate END", s"$key END").replace("rate)", s"$key)")
          check(sql)
          assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_mask"))
        }
      }
      def checkPrices(): Unit = {
        Seq(priceSums, priceSums + " WHERE x < 0", priceSums + " WHERE price IS NULL",
          priceSums.replace("SELECT ", "SELECT g, ") + " GROUP BY g ORDER BY g").foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(!plan.exists(_.isInstanceOf[Expand]) &&
            plan.toString.contains("_tuple_mask"), plan)
        }
        val wideSums = priceSums.replace("price", "wide")
        check(wideSums)
        assert(!spark.sql(wideSums).queryExecution.optimizedPlan.toString.contains("_tuple_mask"))
      }
      val withSum = independentWidths + ", sum(y) FILTER (WHERE g = 1) FROM tuples"
      val independentSums = withSum.replace("count(DISTINCT x)", "sum(DISTINCT x)")
        .replace("sum(y)", "sum(DISTINCT x)")
      val ansi = spark.conf.get("spark.sql.ansi.enabled")
      try {
        spark.conf.set("spark.sql.ansi.enabled", "true")
        checkPrices()
        check(independentSums)
        assert(!spark.sql(independentSums).queryExecution.optimizedPlan.toString
          .contains("_tuple_id"))
        checkAverages()
        check(withSum)
        assert(!spark.sql(withSum).queryExecution.optimizedPlan.toString.contains("_tuple_id"))
        check(distinctSums)
        assert(!spark.sql(distinctSums).queryExecution.optimizedPlan.toString
          .contains("_tuple_mask"))
        check(cumulativeSum)
        assert(!spark.sql(cumulativeSum).queryExecution.optimizedPlan.toString
          .contains("_tuple_bound"))
        check(longUnion, scans = 2)
        check(sumUnion, scans = 2)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        checkPrices()
        checkAverages()
        Seq(withSum, withSum + " WHERE x < 0", groupedBands(withSum, "g"),
          independentSums, groupedBands(independentSums, "g")).foreach { sql =>
          check(sql)
          assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_id"))
        }
        Seq(distinctSums, distinctSums + " WHERE v IS NULL", distinctSums + " WHERE k < 0",
          groupedBands(distinctSums, "v"), groupedBands(distinctSums, "price"),
          distinctSums.replace("count(DISTINCT v)", "sum(DISTINCT v)")).foreach { sql =>
          check(sql)
          val plan = spark.sql(sql).queryExecution.optimizedPlan
          assert(!plan.exists(_.isInstanceOf[Expand]) &&
            plan.toString.contains("_tuple_mask"), plan)
        }
        val thresholdSums = distinctSums.replace("BETWEEN 3 AND 11", "< 11")
          .replace("BETWEEN 8 AND 15", "> 8")
        check(thresholdSums)
        assert(spark.sql(thresholdSums).queryExecution.optimizedPlan.toString
          .contains("_tuple_bound"))
        Seq("try_sum(DISTINCT v)", "sum(DISTINCT k)").foreach { measure =>
          val sql = distinctSums.replace("sum(DISTINCT v) total", s"$measure total")
          check(sql)
          assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_mask"))
        }
        Seq(cumulativeSum, cumulativeSum + " WHERE k < 0", groupedBands(cumulativeSum, "v"))
          .foreach { sql =>
            check(sql)
            assert(spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_bound"))
          }
        Seq("try_sum(k)", "sum(price)", "sum(cast(k AS DOUBLE))").foreach { measure =>
          val sql = cumulativeSum.replace("sum(k)", measure)
          check(sql)
          assert(!spark.sql(sql).queryExecution.optimizedPlan.toString.contains("_tuple_bound"))
        }
        check(longUnion)
        check(sumUnion)
        check(sumUnion.replace("sum(y)", "try_sum(y)"), scans = 2)
        check(sumUnion.replace("sum(y)", "sum(cast(y AS DOUBLE))"), scans = 2)
        check("""SELECT count(DISTINCT x, y), sum(y) FROM tuples WHERE g > 9
          |UNION ALL SELECT count(*), sum(y) FROM tuples WHERE y IS NULL ORDER BY 1""".stripMargin)
        check(s"""SELECT * FROM ($buyers) l LEFT JOIN
          |(SELECT g, sum(y) FILTER (WHERE x = 2) s FROM tuples GROUP BY g) r
          |ON l.g <=> r.g ORDER BY l.g""".stripMargin)
        // Wrap both within one distinct key and across the partial sums.
        val overflowPath = dir.resolve("overflow").toString
        spark.sql("""SELECT * FROM VALUES (1, 9223372036854775807L), (1, 1L),
          |(2, -1L), (NULL, 2L) AS t(k, v)""".stripMargin).write.parquet(overflowPath)
        spark.read.parquet(overflowPath).createOrReplaceTempView("overflow")
        check(distinctSums.replace("FROM fact", "FROM overflow"))
        check("""SELECT sum(DISTINCT v) FROM overflow WHERE k = 1
          |UNION ALL SELECT sum(DISTINCT v) FROM overflow ORDER BY 1""".stripMargin)
        check("""SELECT count(DISTINCT k), sum(v) FROM overflow WHERE k IS NOT NULL
          |UNION ALL SELECT count(*), sum(v) FROM overflow ORDER BY 1""".stripMargin)
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", ansi)
      }
      val unique = "SELECT v, count(DISTINCT k) n FROM fact GROUP BY v"
      check(s"""$byValue UNION ALL $byValue UNION ALL $unique UNION ALL
        |$byValue UNION ALL $byValue ORDER BY v, n""".stripMargin)
      // Totals survive empty input. An unsupported branch between runs
      // must retain its own scan and must not prevent either run from sharing.
      val total = "SELECT cast(null AS BIGINT) v, count(*) n FROM fact WHERE k > 100"
      val unsupported = "SELECT v, count(DISTINCT cast(price AS DOUBLE)) n FROM fact GROUP BY v"
      check(s"""$byValue UNION ALL $byValue UNION ALL $total UNION ALL $total
        |ORDER BY v, n""".stripMargin, scans = 2)
      check(s"""$byValue UNION ALL $byValue UNION ALL $unsupported UNION ALL
        |$byValue UNION ALL $byValue ORDER BY v, n""".stripMargin, scans = 3)
      val late = "SELECT count(*) n, sum(v) s FROM fact WHERE k >= 20"
      check(s"""$summary UNION ALL $summary AND k > 5 UNION ALL SELECT 1L, 2L UNION ALL
        |$late UNION ALL $late AND k < 60""".stripMargin, scans = 2)
      // Only keys present on all sides survive. Checking the filtered
      // measures for null or zero instead would lose matching groups.
      val left = "(SELECT v, count(*) n FROM fact WHERE k < 9 GROUP BY v) l"
      // Key-only branches still need a presence test per filter. UNION ALL
      // retains shared keys (including null) once for each matching branch.
      val distinct = "SELECT DISTINCT v FROM fact WHERE k < 5"
      check(s"""$distinct UNION ALL SELECT DISTINCT v FROM fact WHERE k >= 3
        |UNION ALL SELECT DISTINCT v FROM fact WHERE k < 0 ORDER BY v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN ($distinct) r ON l.v = r.v
        |ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM ($distinct) l JOIN (SELECT DISTINCT v FROM fact WHERE k > 1) r
        |ON l.v <=> r.v ORDER BY l.v""".stripMargin)
      val right = """(SELECT v, sum(k) FILTER (WHERE k > 50) s
        |FROM fact WHERE k < 12 GROUP BY v) r""".stripMargin
      check(s"""SELECT r.v, l.n, r.s, t.v, t.c FROM $left JOIN $right ON l.v = r.v
        |JOIN (SELECT v, count(*) FILTER (WHERE k < 0) c FROM fact WHERE k > 5 GROUP BY v) t
        |ON t.v = r.v ORDER BY r.v""".stripMargin)
      check(s"SELECT * FROM $left JOIN $right ON l.v = r.v ORDER BY l.v")
      check(s"SELECT * FROM $left JOIN $right ON l.v <=> r.v ORDER BY l.v")
      check(s"""SELECT * FROM $left JOIN $right ON l.v <=> r.v
        |JOIN (SELECT v, max(k) m FROM fact GROUP BY v) t ON t.v = r.v
        |ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left JOIN $right ON l.v <=> r.v
        |JOIN (SELECT v, max(k) m FROM fact WHERE v IS NOT NULL GROUP BY v) t
        |ON t.v <=> l.v ORDER BY l.v""".stripMargin)
      check(s"SELECT * FROM $left LEFT JOIN $right ON l.v = r.v ORDER BY l.v")
      // Match input columns even when both sides rename and reorder their keys.
      val renamed = """(SELECT v AS bucket, count(*) n, k AS id FROM fact
        |WHERE k < 12 GROUP BY k, v) l""".stripMargin
      val reordered = """(SELECT k AS ref, v AS tag, sum(k) s FROM fact
        |WHERE k >= 3 GROUP BY v, k HAVING s > 5 OR tag IS NULL) r""".stripMargin
      Seq("JOIN", "LEFT JOIN").foreach { kind =>
        check(s"""SELECT * FROM $renamed $kind $reordered
          |ON l.bucket <=> r.tag AND l.id = r.ref ORDER BY l.id""".stripMargin)
      }
      check(s"""SELECT * FROM $renamed JOIN $reordered
        |ON l.bucket = r.ref AND l.id = r.tag ORDER BY l.id""".stripMargin, scans = 2)
      // An unjoined grouping column can produce multiple matches per key.
      check(s"""SELECT * FROM $left JOIN (SELECT v AS tag, count(*) c FROM fact
        |GROUP BY v, k) r ON l.v = r.tag ORDER BY l.v""".stripMargin, scans = 2)
      // Missing groups null-extend even a non-nullable count. A matched
      // group with an empty measure filter still has count zero.
      val counted = """(SELECT v, count(*) FILTER (WHERE k < 0) c
        |FROM fact WHERE k < 4 GROUP BY v) t""".stripMargin
      check(s"""SELECT * FROM $left LEFT JOIN $right ON l.v = r.v
        |LEFT JOIN $counted ON t.v <=> l.v ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN $right ON l.v <=> r.v
        |LEFT JOIN $counted ON t.v = l.v ORDER BY l.v""".stripMargin)
      // HAVING can eliminate a group even when it has input rows. A rejected
      // optional group must null-extend the keys as well as all its measures.
      val frequent = """(SELECT v, count(*) n FROM fact WHERE k < 30
        |GROUP BY v HAVING n >= 3) f""".stripMargin
      val amounts = """(SELECT v, count(*) c, sum(k) FILTER (WHERE k > 4) s
        |FROM fact WHERE k < 10 GROUP BY v HAVING s > 6 OR v IS NULL) a""".stripMargin
      check(s"SELECT * FROM $frequent JOIN $amounts ON f.v <=> a.v ORDER BY f.v")
      check(s"""SELECT * FROM $frequent LEFT JOIN $amounts ON f.v <=> a.v
        |LEFT JOIN $counted ON f.v = t.v ORDER BY f.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN (SELECT v, count(*) c FROM fact
        |WHERE k > 50 GROUP BY v HAVING 100 DIV c > 1) r ON l.v = r.v
        |ORDER BY l.v""".stripMargin, scans = 2)
      // Required summaries can supply different keys and measures to later
      // optional joins. Keep HAVING, residual comparisons and null rejection.
      check(s"""SELECT * FROM $frequent JOIN $amounts
        |ON f.v <=> a.v AND (a.c < f.n OR f.v IS NULL)
        |LEFT JOIN $counted ON a.v <=> t.v AND a.c >= t.c
        |LEFT JOIN $right ON f.v = r.v ORDER BY f.v""".stripMargin)
      check(s"""SELECT l.v, r.s, t.c FROM $left JOIN $right ON l.v = r.v
        |LEFT JOIN $counted ON r.v <=> t.v ORDER BY l.v""".stripMargin)
      // A required match after null extension cannot be moved below it.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |JOIN $right ON t.v <=> r.v ORDER BY l.v""".stripMargin, scans = 2)
      // A later summary may exist even when its immediate or transitive
      // predecessor missed. Ordinary equality still rejects that match.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v = t.v LEFT JOIN $frequent ON r.v = f.v
        |ORDER BY l.v""".stripMargin)
      check(s"""SELECT l.v, a.s, t.c FROM $left LEFT JOIN $amounts
        |ON l.v <=> a.v AND a.c > l.n LEFT JOIN $counted ON a.v = t.v
        |ORDER BY l.v""".stripMargin)
      // Two optional inputs can supply different parts of a composite key.
      check(s"""SELECT l.id, r.s, a.n, b.n FROM $renamed LEFT JOIN $reordered
        |ON l.id = r.ref AND l.bucket <=> r.tag
        |LEFT JOIN (SELECT k, v, count(*) n FROM fact WHERE k < 8 GROUP BY k, v) a
        |ON l.id = a.k AND l.bucket = a.v
        |LEFT JOIN (SELECT k, v, count(*) n FROM fact GROUP BY k, v) b
        |ON r.ref = b.k AND a.v = b.v ORDER BY l.id""".stripMargin)
      // A reference to the optional side cannot be replaced by a reference
      // to the preserved key when the previous join missed.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v <=> t.v ORDER BY l.v""".stripMargin, scans = 2)
      // False and unknown ON terms null-extend the entire optional row.
      check(s"SELECT * FROM $left LEFT JOIN $right ON l.v = r.v AND l.n > r.s ORDER BY l.v")
      check(s"""SELECT * FROM $frequent LEFT JOIN $amounts
        |ON a.c < f.n AND f.v <=> a.v AND (a.s IS NULL OR f.n < a.s)
        |LEFT JOIN $counted ON t.v = f.v AND t.c < f.n ORDER BY f.v""".stripMargin)
      check(s"""SELECT * FROM $renamed LEFT JOIN $reordered
        |ON l.bucket <=> r.tag AND l.id = r.ref AND r.s > l.n AND l.id >= r.s
        |ORDER BY l.id""".stripMargin)
      // A row witnesses its own membership even when other rows share the key.
      // Ordinary equality rejects nulls. A null-safe match still needs a true filter.
      Seq("ANTI", "SEMI").foreach { kind =>
        val lookup = s"""SELECT a.k, a.v FROM fact a LEFT $kind JOIN
          |(SELECT v FROM fact WHERE v < 4) b ON b.v <=> a.v ORDER BY a.k""".stripMargin
        check(lookup)
        check(lookup.replace("SELECT v", "SELECT DISTINCT v"))
        check(lookup.replace("v < 4)", "v < 4 GROUP BY v HAVING count(*) > 1)"), scans = 2)
        check(lookup.replace("v < 4", "v < 4 OR v IS NULL"))
        check(lookup.replace("<=>", "="))
        check(lookup.replace("SELECT v", "SELECT v, k")
          .replace("ORDER BY", "AND a.k = b.k ORDER BY"))
        check(lookup.replace("v < 4", "k < 4"), scans = 2)
        check(lookup.replace("b.v <=> a.v", "b.v <=> a.k"), scans = 2)
        // A different duplicate may satisfy the bound even when this row does not.
        check(lookup.replace("SELECT v", "SELECT v, k")
          .replace("ORDER BY", "AND a.k > b.k ORDER BY"), scans = 2)
      }
      // DISTINCT prevents a self-lookup from multiplying probe rows. For outer
      // joins a failed or unknown filter nulls the entire build tuple.
      Seq("JOIN", "LEFT JOIN").foreach { kind =>
        val lookup = s"""SELECT a.k, a.v, b.v FROM fact a $kind
          |(SELECT DISTINCT v FROM fact WHERE v < 4) b ON b.v = a.v
          |ORDER BY a.k""".stripMargin
        check(lookup)
        check(lookup.replace("b.v = a.v", "a.v <=> b.v"))
        val tuple = s"""SELECT a.k, b.k, b.v FROM fact a $kind
          |(SELECT DISTINCT v, k FROM fact WHERE v < 4 OR v IS NULL) b
          |ON b.k = a.k AND a.v <=> b.v ORDER BY a.k""".stripMargin
        check(tuple)
        check(tuple.replace("<=>", "="))
        check(tuple.replace("v < 4 OR v IS NULL", "v < 4"))
        check(lookup.replace("DISTINCT ", ""), scans = 2)
        check(lookup.replace("DISTINCT v", "DISTINCT v, k"), scans = 2)
        check(lookup.replace("v < 4", "k < 4"), scans = 2)
      }
      // A later UNION branch can supply every matching key. Extra branches
      // cannot multiply rows after DISTINCT, but may fill holes in a filter.
      val unionLookup = """SELECT a.k, a.v, b.k FROM fact a LEFT JOIN
        |(SELECT DISTINCT k FROM (SELECT k FROM fact UNION ALL SELECT v FROM fact) u) b
        |ON a.v = b.k AND a.k < 50 ORDER BY a.k, a.v, b.k""".stripMargin
      check(unionLookup)
      check(unionLookup.replace("LEFT JOIN", "JOIN"))
      check(unionLookup.replace("a.v =", "a.v <=>"))
      check(unionLookup.replace("SELECT v FROM fact", "SELECT v FROM fact WHERE v < 3"),
        scans = 3)
      check(unionLookup.replace("a.v =", "a.v <=>")
        .replace("SELECT v FROM fact", "SELECT v FROM fact WHERE v IS NOT NULL"), scans = 3)
      check(unionLookup.replace("DISTINCT ", ""), scans = 3)
      // A group can span both branches. Its extremum can come from either.
      val groupedUnion = unionLookup.replace("fact a LEFT",
        "(SELECT k, max(v) v FROM (SELECT k, v FROM fact UNION ALL " +
          "SELECT v, k FROM fact) u GROUP BY k) a LEFT")
      check(groupedUnion, scans = 2)
      check(groupedUnion.replace("a.v =", "a.v <=>"), scans = 2)
      check(groupedUnion.replace("SELECT k FROM fact UNION",
        "SELECT k FROM fact WHERE k > 0 UNION"), scans = 4)
      // A preferred key and its fallback may come from different rows.
      val preferredKey = groupedUnion.replace("max(v)",
        "coalesce(max(v) FILTER (WHERE k > 2), min(v))")
      check(preferredKey, scans = 2)
      check(preferredKey.replace("min(v)", "min(k)"), scans = 4)
      check(preferredKey.replace("min(v)", "99L"), scans = 4)
      check(preferredKey.replace("min(v)", "min(v) FILTER (WHERE k < 0)")
        .replace("a.v =", "a.v <=>"), scans = 4)
      // The fallback row need not satisfy the preferred key's filter.
      check(preferredKey.replace("SELECT v FROM fact) u",
        "SELECT v FROM fact WHERE k > 2) u"), scans = 4)
      check(preferredKey.replace("coalesce", "greatest"), scans = 2)
      check(groupedUnion.replace("max(v)", "least(max(v), min(v))")
        .replace("a.v =", "a.v <=>"), scans = 2)
      val maskedUnion = groupedUnion.replace("max(v)", "min(v) FILTER (WHERE k > 2)")
        .replace("SELECT v FROM fact) u", "SELECT v FROM fact WHERE k > 1) u")
      check(maskedUnion, scans = 2)
      check(maskedUnion.replace("a.v =", "a.v <=>"), scans = 4)
      check(maskedUnion.replace("k > 1", "k > 3"), scans = 4)
      // The second branch supplies the grouping column from v, not k.
      val swappedMask = maskedUnion.replace("SELECT k FROM fact UNION",
        "SELECT k FROM fact WHERE v > 1 UNION")
      check(swappedMask, scans = 2)
      check(swappedMask.replace("v > 1", "k > 1"), scans = 4)
      // Different probe branches can require different build branches. Neither
      // the first branch alone nor a match for only one key proves coverage.
      val bothUnions = unionLookup.replace("fact a LEFT",
        "(SELECT k, v FROM fact UNION ALL SELECT v, k FROM fact) a LEFT")
      check(bothUnions, scans = 2)
      check(bothUnions.replace("a.v =", "a.v <=>"), scans = 2)
      check(bothUnions.replace("SELECT k FROM fact UNION", "SELECT k FROM fact WHERE k > 0 UNION"),
        scans = 4)
      check(bothUnions.replace("SELECT v, k FROM", "SELECT v, k + 1 FROM"), scans = 4)
      Seq("SEMI", "ANTI").foreach { kind =>
        val lookup = s"""SELECT a.k, a.v FROM fact a LEFT $kind JOIN
          |(SELECT v, k FROM fact UNION ALL SELECT k, v FROM fact) b
          |ON a.v <=> b.k AND a.k = b.v ORDER BY a.k, a.v""".stripMargin
        check(lookup)
        // Matching each key in a different branch does not prove tuple membership.
        check(lookup.replace("a.v <=>", "a.k <=>"), scans = 3)
      }
      // Keep the top rows and their rank, including ties and null keys.
      val rankedProbe = """SELECT a.k, a.v, a.pos, b.v FROM
        |(SELECT k, v, rank() OVER (PARTITION BY k ORDER BY v) pos FROM fact) a
        |LEFT JOIN (SELECT DISTINCT v FROM fact) b ON a.v <=> b.v AND a.pos > 1
        |WHERE a.pos <= 3 ORDER BY a.k, a.v, a.pos""".stripMargin
      check(rankedProbe)
      check(rankedProbe.replace("rank()", "row_number()").replace("<=>", "="))
      check(rankedProbe.replace("DISTINCT v FROM fact", "DISTINCT v FROM fact WHERE k > 1"),
        scans = 2)
      // A window value and the current row need not form an input pair.
      check(rankedProbe.replace("rank() OVER (PARTITION BY k ORDER BY v)",
        "lag(k) OVER (ORDER BY k, v)")
        .replace("DISTINCT v", "DISTINCT v, k").replace("a.pos > 1", "a.pos = b.k"), scans = 2)
      // The intervening join can multiply the rows, but every preserved key
      // still comes from the original scan. A null-extended key need not.
      val joinedProbe = """SELECT a.k, d.k, b.v FROM fact a LEFT JOIN fact d ON a.k = d.v
        |LEFT JOIN (SELECT DISTINCT v FROM fact WHERE v < 4 OR v IS NULL) b
        |ON a.v <=> b.v AND d.k < 5 ORDER BY a.k, d.k, b.v""".stripMargin
      check(joinedProbe, scans = 2)
      check(joinedProbe.replace("a.v <=>", "d.v <=>"), scans = 3)
      check(joinedProbe.replace("LEFT JOIN fact", "JOIN fact")
        .replace("a.v <=>", "d.v <=>"), scans = 2)
      // Null extension must not turn an absent key into a self-match.
      check("""SELECT a.k FROM fact a LEFT JOIN fact d ON a.k = d.v
        |LEFT ANTI JOIN fact b ON d.k <=> b.k ORDER BY a.k""".stripMargin, scans = 3)
      // Keys from two rows do not prove membership of their combination.
      check(joinedProbe.replace("DISTINCT v", "DISTINCT v, k")
        .replace("AND d.k < 5", "AND d.k = b.k"), scans = 3)
      // A hidden column can prove coverage, even when it is only filtered
      // inside the aggregate. Narrower build bounds leave possible gaps.
      val boundedUnion = """SELECT a.k, a.mx, b.k FROM
        |(SELECT k, max(v) FILTER (WHERE price > 1.00) mx
        | FROM fact WHERE k >= 2 GROUP BY k) a LEFT JOIN
        |(SELECT DISTINCT k FROM (SELECT k FROM fact UNION ALL
        | SELECT v FROM fact WHERE k > 0 AND price >= 1.00) u) b
        |ON a.mx = b.k ORDER BY a.k, a.mx""".stripMargin
      check(boundedUnion)
      check(boundedUnion.replace("k > 0", "k > 2"), scans = 3)
      check(boundedUnion.replace("a.mx =", "a.mx <=>"), scans = 3)
      check(boundedUnion.replace("k > 0", "v > 0"), scans = 3)
      // One unfiltered extremum and any direct grouping keys share a witness.
      val extreme = """SELECT a.k, a.mx, b.v FROM
        |(SELECT k, max(v) mx FROM fact GROUP BY k) a
        |LEFT JOIN (SELECT DISTINCT v FROM fact WHERE v < 4 OR v IS NULL) b
        |ON a.mx <=> b.v ORDER BY a.k, a.mx""".stripMargin
      check(extreme)
      check(extreme.replace("LEFT JOIN", "JOIN").replace("<=>", "="))
      check("""SELECT a.k FROM (SELECT k, max(v) mx FROM fact GROUP BY k) a
        |LEFT ANTI JOIN fact b ON a.mx <=> b.v ORDER BY a.k""".stripMargin)
      check(extreme.replace("max(v)", "min(v)").replace("<=>", "="))
      check(extreme.replace("DISTINCT v", "DISTINCT k, v")
        .replace("ON a.mx", "ON a.k <=> b.k AND a.mx"))
      check(extreme.replace("max(v)", "max(v) FILTER (WHERE v < 0)"), scans = 2)
      check(extreme.replace("max(v)", "max(v + 1)"), scans = 2)
      // A non-null extremum proves its row satisfied the aggregate filter.
      // An empty selection cannot match through ordinary equality.
      val filteredExtreme = extreme.replace("max(v)", "max(v) FILTER (WHERE k > 10)")
        .replace("<=>", "=").replace("v < 4 OR v IS NULL", "k > 10 AND v < 4")
      check(filteredExtreme)
      check(filteredExtreme.replace("k > 10 AND", "k >= 10 AND"))
      check(filteredExtreme.replace("k > 10 AND", "k > 20 AND"), scans = 2)
      check(filteredExtreme.replace("a.mx =", "a.mx <=>"), scans = 2)
      val maskedExtreme = filteredExtreme.replace("max(v) FILTER (WHERE k > 10)",
        "min(if(k > 10, v, null))")
      check(maskedExtreme)
      check(maskedExtreme.replace("v, null", "v, 1"), scans = 2)
      check(maskedExtreme.replace("a.mx =", "a.mx <=>"), scans = 2)
      check("""SELECT a.k FROM (SELECT k, min(v) FILTER (WHERE k > 10) mx
        |FROM fact GROUP BY k) a LEFT ANTI JOIN fact b ON a.mx = b.v
        |AND a.k <=> b.k ORDER BY a.k""".stripMargin)
      // Two extrema need not occur together in the same input row.
      check(extreme.replace("SELECT k, max(v)", "SELECT min(k) k, max(v)")
        .replace("GROUP BY k", "GROUP BY price").replace("DISTINCT v", "DISTINCT k, v")
        .replace("ON a.mx", "ON a.k <=> b.k AND a.mx"), scans = 2)
      // A subset of the grouping keys still identifies an input witness.
      val groupedSelfProbe = """SELECT a.k, a.v, a.n, b.v FROM
        |(SELECT k, v, count(*) n FROM fact GROUP BY k, v) a
        |LEFT JOIN (SELECT DISTINCT v FROM fact WHERE v < 4 OR v IS NULL) b
        |ON a.v <=> b.v AND a.n > 0 ORDER BY a.k, a.v, a.n""".stripMargin
      check(groupedSelfProbe)
      check(groupedSelfProbe.replace("<=>", "="))
      check(groupedSelfProbe.replace("DISTINCT v", "DISTINCT v, k")
        .replace("AND a.n > 0", "AND a.k = b.k"))
      // Grouping sets can introduce a null that was absent in the input.
      check(groupedSelfProbe.replace("GROUP BY k, v", "GROUP BY ROLLUP(k, v)"), scans = 2)
      check(groupedSelfProbe.replace("a.v <=>", "a.n <=>"), scans = 2)
      // A shared non-key filter can be below column pruning. A weaker probe
      // filter cannot prove membership, even if the join keys are identical.
      Seq("LEFT SEMI", "LEFT ANTI", "INNER", "LEFT").foreach { kind =>
        val cols = if (kind == "LEFT SEMI" || kind == "LEFT ANTI") "a.v" else "a.v, b.v"
        val lookup = s"""SELECT $cols FROM fact a $kind JOIN
          |(SELECT DISTINCT v FROM fact WHERE k < 8 AND v < 4) b
          |ON b.v <=> a.v WHERE a.k < 8 ORDER BY a.v""".stripMargin
        check(lookup)
        check(lookup.replace(" AND v < 4", ""))
        // The guard can be unknown, including when null-safe equality matches.
        val guarded = lookup.replace("WHERE a.k", "AND (a.k < b.v OR a.k = 3) WHERE a.k")
        check(guarded)
        check(guarded.replace("<=>", "="))
        check(lookup.replace("a.k < 8", "a.k < 10"), scans = 2)
        check(lookup.replace("a.k < 8", "a.k <= 7"))
        check(lookup.replace("a.k < 8", "a.k <= 8"), scans = 2)
        check(lookup.replace("a.k < 8", "a.k < 6 OR a.k > 9"), scans = 2)
        val band = lookup.replace("k < 8 AND", "k > 1 AND k < 9 AND")
        check(band.replace("a.k < 8", "a.k BETWEEN 2 AND 7"))
        check(band.replace("a.k < 8", "a.k BETWEEN 1 AND 7"), scans = 2)
        check(lookup.replace("k < 8 AND", "price < 8.00 AND")
          .replace("a.k < 8", "a.price <= 7.99"))
      }
      // Repeated build keys count once for membership. Null keys match only
      // with null-safe equality, even when the build has a qualifying null.
      val groupMembershipSql = """SELECT a.v, count(*) n, max(a.k) m FROM fact a
        |LEFT ANTI JOIN (SELECT v FROM fact WHERE k < 5) b ON a.v = b.v
        |GROUP BY a.v ORDER BY a.v""".stripMargin
      Seq("ANTI", "SEMI").foreach { kind =>
        val sql = groupMembershipSql.replace("ANTI", kind)
        check(sql)
        check(sql.replace("a.v = b.v", "b.v <=> a.v"))
        check(sql.replace("SELECT v", "SELECT DISTINCT v"))
      }
      // Different rows can witness each test. A null probe can also pass
      // ordinary exclusion and null-safe inclusion in the same chain.
      val membershipChain = groupMembershipSql.replace("GROUP BY",
        "LEFT SEMI JOIN (SELECT v FROM fact WHERE k > 5) c ON c.v <=> a.v GROUP BY")
      check(membershipChain)
      check(membershipChain.replace("SEMI", "ANTI"))
      check(membershipChain.replace("ANTI", "SEMI"))
      check(membershipChain.replace("GROUP BY",
        "LEFT ANTI JOIN (SELECT v FROM fact WHERE k = 8) d ON d.v = a.v GROUP BY"))
      check(membershipChain.replace("a.v = b.v", "a.k = b.v"), scans = 3)
      check(membershipChain.replace("c.v <=> a.v", "c.v = a.k"), scans = 3)
      val membershipTotal = """SELECT count(*) n, count(a.v) c, min(a.k) lo,
        |max(a.k) FILTER (WHERE a.k < 4) hi FROM fact a
        |LEFT ANTI JOIN (SELECT v FROM fact WHERE k < 5) b ON a.v = b.v""".stripMargin
      check(membershipTotal)
      check(membershipTotal.replace("ANTI", "SEMI"))
      // Null-safe exclusion of every key leaves no partial rows to reduce.
      check(membershipTotal.replace("k < 5", "k < 100").replace("a.v =", "a.v <=>"))
      check(membershipTotal + " LEFT SEMI JOIN (SELECT v FROM fact WHERE k > 5) d ON d.v <=> a.v")
      // A group may be absent, fail HAVING, or have an unknown HAVING result.
      // Only a true result establishes membership, including for null-safe keys.
      val qualified = membershipTotal.replace("k < 5)",
        "k < 12 GROUP BY v HAVING max(k) FILTER (WHERE k > 3) > 7)")
      check(qualified)
      check(qualified.replace("ANTI", "SEMI").replace("a.v =", "a.v <=>"))
      check(qualified + " LEFT ANTI JOIN (SELECT v FROM fact WHERE k < 8 " +
        "GROUP BY v HAVING count(*) > 1) d ON d.v <=> a.v")
      check(groupMembershipSql.replace("k < 5)", "k < 12 GROUP BY v HAVING count(*) > 1)"))
      check(qualified.replace("GROUP BY v", "GROUP BY v, k"), scans = 2)
      val inner = qualified.replace("LEFT ANTI", "INNER")
      check(inner)
      check(inner.replace("a.v =", "a.v <=>"))
      check(membershipTotal.replace("LEFT ANTI", "INNER").replace("k < 5)", "k < 5 GROUP BY v)"))
      // A finer grouping can multiply probe rows.
      check(inner.replace("GROUP BY v", "GROUP BY v, k"), scans = 2)
      // A raw inner join contributes one copy per matching build row.
      check(membershipTotal.replace("LEFT ANTI", "INNER"))
      val rawPairs = membershipTotal.replace("LEFT ANTI", "INNER").replace("k < 5", "k < 50")
      check(rawPairs)
      check(rawPairs.replace("a.v =", "a.v <=>"))
      check(rawPairs.replace("count(a.v)", "count(a.k) FILTER (WHERE a.k > 75)"))
      check(rawPairs.replace("k < 50", "k < 0"))
      check(rawPairs.replace("a.v = b.v", "a.k = b.v"), scans = 2)
      check(rawPairs.replace("count(a.v)", "count(b.v)"))
      // Each side has its own multiplicity. A measure filter must not
      // reduce the number of matches used to weight the opposite side.
      val pairMeasures = rawPairs.replace("SELECT v FROM", "SELECT v, k FROM")
        .replace("count(a.v)", "count(b.k) FILTER (WHERE b.k < 4)")
      check(pairMeasures)
      check(pairMeasures.replace("a.v =", "a.v <=>"))
      check(pairMeasures.replace("k < 50", "k < 0"))
      check(pairMeasures.replace("b.k < 4", "a.k < 4"))
      // Missing keys preserve one copy of each left row. Right counts are
      // zero and other right measures are null, even for an empty build.
      val outerPairs = pairMeasures.replace("INNER", "LEFT").replace("k < 50", "k < 5")
        .replace("count(*) n", "count(*) n, bit_xor(a.k) x, min(b.k) m")
      check(outerPairs)
      check(outerPairs.replace("k < 5", "k < 0"))
      check(outerPairs.replace("a.v =", "a.v <=>"))
      check(outerPairs + " GROUP BY a.v ORDER BY a.v")
      check(outerPairs + " GROUP BY b.v ORDER BY b.v")
      check(outerPairs + " AND a.k = b.k", scans = 2)
      val boundedPairs = """SELECT a.v, b.v, count(*) n, count(b.k) c, max(a.k) m
        |FROM (SELECT k, v FROM fact WHERE k IN (1, 2, 3, 4)) a
        |LEFT JOIN (SELECT k, v FROM fact WHERE k IN (2, 3, 5)) b
        |ON a.v = b.v AND b.k = a.k GROUP BY a.v, b.v ORDER BY a.v, b.v""".stripMargin
      check(boundedPairs)
      check(boundedPairs.replace("LEFT", "RIGHT"))
      check(boundedPairs.replace("LEFT", "FULL").replace("a.v =", "a.v <=>"))
      // A left join can infer the preserved key's IN list on the right.
      // A full join keeps the two domains independent.
      val bothSides = boundedPairs.replace("LEFT", "FULL")
      check(bothSides.replace("2, 3, 5", (1 to 12).mkString(", ")))
      check(bothSides.replace("2, 3, 5", (1 to 17).mkString(", ")), scans = 2)
      check(bothSides.replace("k IN (2", "v IN (2"), scans = 2)
      check(bothSides.replace("k IN (2", "k NOT IN (2"), scans = 2)
      check(bothSides.replace("k IN (2", "k > 50 OR k IN (2"), scans = 2)
      val keyRanges = bothSides.replace("k IN (1, 2, 3, 4)", "k BETWEEN 1 AND 16")
        .replace("k IN (2, 3, 5)", "k > 3 AND k < 20")
      check(keyRanges)
      check(keyRanges.replace("FULL", "LEFT").replace("a.v =", "a.v <=>"))
      check(keyRanges.replace("FULL", "RIGHT"))
      check(bothSides.replace("k IN (2, 3, 5)", "k >= 4 AND k < 20"))
      check(keyRanges.replace("k < 20", "k <= 20"), scans = 2)
      check(keyRanges.replace("k < 20", "v < 20"), scans = 2)
      check(keyRanges.replace("k > 3", "k > -9223372036854775808L"), scans = 2)
      val keyAlternatives = bothSides.replace("k IN (1, 2, 3, 4)",
        "k BETWEEN 1 AND 8 OR k BETWEEN 21 AND 28").replace("k IN (2, 3, 5)",
        "k IN (2, 3, 5) OR (k > 22 AND k < 36)")
      check(keyAlternatives)
      check(keyAlternatives.replace("FULL", "RIGHT"))
      check(keyAlternatives.replace("21 AND 28", "5 AND 12"))
      check(keyAlternatives.replace("k < 36", "k <= 36"), scans = 2)
      check(keyAlternatives.replace("k > 22", "v > 22"), scans = 2)
      check(keyAlternatives.replace("k > 22", "k > -9223372036854775808L"), scans = 2)
      val nullableKey = bothSides.replace("k IN (1, 2, 3, 4)", "v IS NULL OR v IN (1, 3)")
        .replace("k IN (2, 3, 5)", "v BETWEEN 2 AND 4 OR v IS NULL")
      check(nullableKey)
      check(nullableKey.replace("a.v =", "a.v <=>"))
      // The two secondary domains fit together only up to 16 tuples per side.
      val triples = """SELECT a.v, b.v, count(*) n, count(b.k) c, max(a.k) m
        |FROM (SELECT k, v, price FROM fact WHERE k BETWEEN 1 AND 4 AND v IN (1,2,3,4)) a
        |FULL JOIN (SELECT k, v, price FROM fact WHERE k IN (2,3,5) AND v BETWEEN 1 AND 5) b
        |ON a.v = b.v AND b.price = a.price AND b.k = a.k
        |GROUP BY a.v, b.v ORDER BY a.v, b.v""".stripMargin
      check(triples)
      check(triples.replace("FULL", "RIGHT"))
      check(triples.replace("FULL", "LEFT").replace("a.v =", "a.v <=>")
        .replace("v IN (1,2,3,4)", "(v IN (1,2,3) OR v IS NULL)"))
      check(triples.replace("1 AND 5", "1 AND 6"), scans = 2)
      check(triples.replace("1 AND 4", "1 AND 5"), scans = 2)
      check(triples.replace("v BETWEEN 1 AND 5", "price IN (1.00, 2.00)"), scans = 2)
      val filteredRows = outerPairs.replace("count(b.k)", "count(*)")
      check(filteredRows)
      check(filteredRows.replace("b.k < 4", "b.k IS NULL"))
      check(filteredRows.replace("b.k < 4", "a.k > 2 AND b.k IS NULL"))
      check(filteredRows.replace("b.k < 4", "a.k > 2 OR b.k IS NULL"))
      check(outerPairs.replace("min(b.k)", "min(coalesce(b.k, 0))"), scans = 2)
      check(outerPairs.replace("count(b.k)", "count(a.k, b.k)"))
      // Ordinary equality produces two unmatched groups for null keys.
      // Exercise both directions of null extension and an empty input.
      val fullPairs = outerPairs.replace("LEFT", "FULL")
        .replace("fact a", "(SELECT v, k FROM fact WHERE k > 95) a")
      val pairedBits = fullPairs.replace("count(b.k)", "bit_or(b.k & a.k)")
        .replace("bit_xor(a.k)", "bit_xor(a.k & b.k)")
        .replace("min(b.k)", "bit_and(a.k | b.k)")
        .replace("b.k < 4", "a.k > 97 AND b.k < 4")
      check(pairedBits)
      check(pairedBits.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(pairedBits.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
      check(pairedBits.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(pairedBits.replace("FULL", "INNER").replace("b.k & a.k", "b.k | a.k")
        .replace("a.k | b.k", "a.k & b.k"))
      val parity = pairedBits.replace("bit_xor(a.k & b.k)",
        "bit_xor(a.k | b.k), bit_xor(b.k ^ a.k) FILTER (WHERE b.k < 4 AND a.k > 97)")
      check(parity)
      check(parity.replace("FULL", "INNER").replace("a.v =", "a.v <=>"))
      check(parity.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(parity.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
      check(parity + " GROUP BY a.v, b.v ORDER BY a.v, b.v")
      check(parity.replace("b.k ^ a.k", "b.k | a.k").replace("a.k > 97", "a.k > 100"))
      val differences = parity.replace("bit_xor(b.k ^", "bit_or(b.k ^")
        .replace("bit_and(a.k | b.k)", "bit_and(a.k ^ b.k)")
      check(differences)
      // Both reductions of XOR share the same AND and OR partials. Keep
      // repeated operands within the buffer budget even for a wide rollup.
      val masks = Seq("bit_and", "bit_or").flatMap { fn =>
        (1 to 5).map(n => s"$fn(a.k ^ b.k) FILTER (WHERE a.k > $n)")
      }
      check(differences.replace("count(*) n", masks.mkString(", ")))
      check(differences.replace("FULL", "INNER").replace("a.v =", "a.v <=>"))
      check(differences.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(differences.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
      check(differences + " GROUP BY a.v, b.v ORDER BY a.v, b.v")
      check(differences.replace("a.k > 97", "a.k > 100"))
      check(differences.replace("b.k ^ a.k", "b.k ^ b.v"), scans = 2)
      check(pairedBits.replace("a.k > 97", "a.k > b.k"), scans = 2)
      check(pairedBits.replace("b.k & a.k", "b.k & b.v"), scans = 2)
      check(fullPairs)
      check(fullPairs.replace("a.v =", "a.v <=>"))
      check(fullPairs + " GROUP BY a.v ORDER BY a.v")
      check(fullPairs + " GROUP BY b.v ORDER BY b.v")
      check(fullPairs.replace("k > 95", "k > 100"))
      check(fullPairs.replace("k < 5", "k < 0"))
      check(fullPairs.replace("k > 95", "k > 100").replace("k < 5", "k < 0"))
      check(fullPairs.replace("min(a.k)", "min(coalesce(a.k, 0))"), scans = 2)
      val missingRows = fullPairs.replace("count(*) n", "count(*) FILTER (WHERE a.k IS NULL) n")
        .replace("count(b.k)", "count(*)").replace("b.k < 4", "b.k IS NULL OR b.k < 4")
      val rightPairs = missingRows.replace("FULL", "RIGHT")
      check(rightPairs)
      check(rightPairs.replace("k > 95", "k > 100"))
      check(rightPairs.replace("k < 5", "k < 0"))
      check(rightPairs + " GROUP BY a.v ORDER BY a.v")
      check(rightPairs.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(rightPairs + " AND a.k = b.k", scans = 2)
      check(rightPairs.replace("min(a.k)", "min(coalesce(a.k, 0))"), scans = 2)
      check(missingRows)
      check(missingRows.replace("k > 95", "k > 100"))
      check(missingRows.replace("k < 5", "k < 0"))
      check(missingRows.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      // A missing side supplies one null row. In contrast, an existing
      // group with no qualifying rows supplies a zero count.
      val mixedRows = missingRows.replace("a.k IS NULL", "b.k < 3 AND a.k IS NULL")
        .replace("b.k IS NULL OR b.k < 4", "(b.k IS NULL OR b.k < 3) AND a.k > 96")
      check(mixedRows)
      check(mixedRows.replace("k > 95", "k > 100"))
      check(mixedRows.replace("k < 5", "k < 0"))
      check(mixedRows.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
      check(fullPairs.replace("b.k < 4", "a.k IS NULL AND b.k < 3"))
      check(fullPairs.replace("count(b.k)", "count(a.k)"))
      // A missing opposite group can qualify once. An existing group with
      // zero qualifying rows contributes null even to SUM and XOR.
      val filteredValues = fullPairs.replace("count(b.k)", "max(a.k)")
        .replace("b.k < 4", "a.k > 96 AND (b.k IS NULL OR b.k < 3)")
        .replace("bit_xor(a.k)", "bit_xor(b.k) FILTER (WHERE a.k IS NULL OR a.k > 98)")
        .replace("min(b.k)", "min(b.k) FILTER (WHERE a.k > 98)")
      check(filteredValues)
      check(filteredValues.replace("FULL", "LEFT"))
      check(filteredValues.replace("k > 95", "k > 100"))
      check(filteredValues.replace("k < 5", "k < 0"))
      check(filteredValues.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(filteredValues.replace("max(a.k)", "max(coalesce(a.k, 0))"), scans = 2)
      val conditionalPairs = fullPairs.replace("count(b.k)", "count(IF(a.k > 96, b.k, NULL))")
        .replace("min(b.k)", "min(CASE WHEN a.k IS NULL THEN b.k END)")
        .replace("bit_xor(a.k)", "bit_xor(IF(b.k IS NULL OR b.k < 3, a.k, NULL))")
      check(conditionalPairs)
      check(conditionalPairs.replace("FULL", "LEFT"))
      check(conditionalPairs.replace("FULL", "INNER"))
      check(conditionalPairs.replace("k < 5", "k < 0"))
      check(conditionalPairs.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
      check(conditionalPairs.replace("THEN b.k END", "THEN b.k ELSE 0 END"), scans = 2)
      check(conditionalPairs.replace("a.k > 96", "a.k > b.k"), scans = 2)
      // Both operands must be present. A null-extended row can pass the
      // filter, but contributes zero to the pair count and no product.
      val fullCount = fullPairs.replace("count(b.k)", "count(a.k, b.k)")
        .replace("b.k < 4", "a.k > 96 AND (b.k < 4 OR b.k IS NULL)")
      check(fullCount)
      check(fullCount + " GROUP BY b.v ORDER BY b.v")
      check(fullCount.replace("a.v =", "a.v <=>").replace("a.k, b.k", "b.v, a.v"))
      check(fullCount.replace("k > 95", "k > 100"))
      check(fullCount.replace("a.k, b.k", "a.k, coalesce(b.k, 0)"), scans = 2)
      val split = pairMeasures.replace("count(b.k)", "count(a.k, b.k)")
      check(split)
      check(split.replace("b.k < 4", "a.k > 2 AND b.k < 4"))
      check(split.replace("b.k < 4", "a.k > 2 OR b.k < 4"))
      // Overlapping alternatives count a pair once. Null extension may
      // satisfy IS NULL even though a missing COUNT argument rejects it.
      val either = fullPairs.replace("count(*) n",
        "count(*) FILTER (WHERE b.k < 3 OR a.k IS NULL OR a.k > 97) n")
        .replace("b.k < 4", "a.k > 96 OR b.k IS NULL")
      check(either)
      check(either.replace("FULL", "RIGHT"))
      check(either.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(either.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
      check(either.replace("k > 95", "k > 100").replace("k < 5", "k < 0"))
      check(either.replace("a.k > 97", "a.k > b.k"), scans = 2)
      // Both the qualifying and the eligible counts must respect the
      // mandatory predicates, even for a single null-extended partner.
      val restrictedPairs = fullPairs
        .replace("b.k < 4", "a.k > 96 AND (a.k > 98 OR b.k < 3)")
        .replace("count(*) n", "count(*) FILTER (WHERE (a.k IS NULL OR a.k > 97) " +
          "AND b.k > 1 AND (a.k > 98 OR b.k < 4)) n")
      check(restrictedPairs)
      check(restrictedPairs.replace("FULL", "RIGHT"))
      check(restrictedPairs.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(restrictedPairs.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(restrictedPairs.replace("b.k > 1", "b.k > a.k"), scans = 2)
      check(restrictedPairs.replace("b.k > 1", "(b.k > 1 OR a.k < 99)"), scans = 2)
      check(split.replace("b.k < 4", "(a.k > 2 OR b.k < 4) AND b.k > 1 AND a.k < 75"))
      check(split.replace("b.k < 4", "a.k > b.k"), scans = 2)
      check(split.replace("k < 50", "k < 0"))
      val filteredMax = pairMeasures.replace("count(b.k)", "max(b.k)")
        .replace("b.k < 4", "a.k > 2 AND b.k < 4")
      check(filteredMax)
      // One qualifying partner admits every eligible value. Without
      // one, distinguish a rejected partner from a null-extended row.
      val eitherExtrema = fullPairs.replace("count(b.k)", "max(b.k)")
        .replace("b.k < 4", "b.k > 1 AND (a.k IS NULL OR a.k > 98 OR b.k < 3)")
        .replace("min(a.k)", "min(a.k) FILTER (WHERE b.k < 3 OR a.k > 97)")
      check(eitherExtrema)
      check(eitherExtrema.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
      check(eitherExtrema.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(eitherExtrema.replace("FULL", "INNER"))
      check(eitherExtrema.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(eitherExtrema.replace("max(b.k)", "bit_or(b.k)").replace("min(a.k)", "bit_and(a.k)"))
      check(eitherExtrema.replace("a.k > 98", "a.k > b.k"), scans = 2)
      val eitherXor = eitherExtrema.replace("max(b.k)", "bit_xor(b.k)")
        .replace("min(a.k)", "bit_xor(a.k)")
      check(eitherXor)
      check(eitherXor.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
      check(eitherXor.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
      check(eitherXor.replace("a.k > 98", "a.k > b.k"), scans = 2)
      check(filteredMax.replace("max(b.k)", "min(a.k)"))
      check(filteredMax.replace("max(b.k)", "bit_or(a.k)"))
      check(filteredMax.replace("a.k > 2", "a.k > b.k"), scans = 2)
      check(filteredMax.replace("max(b.k)", "max(coalesce(a.k, b.k))"), scans = 2)
      // Only the matching non-null pairs count, even in the null-key group.
      val nullablePairs = "SELECT count(a.v, b.v) FROM fact a JOIN fact b ON a.v <=> b.v"
      check(nullablePairs)
      check(nullablePairs + " GROUP BY a.v ORDER BY 1")
      check(nullablePairs.replace("a.v, b.v", "coalesce(a.v, b.v)"), scans = 2)
      // Keep grouped keys in their original positions and retain hidden keys
      // for the final reduction. An empty join must produce no groups.
      val byPairKey = pairMeasures.replace("count(*) n", "count(*) n, b.v bucket") +
        " GROUP BY b.v ORDER BY bucket"
      check(byPairKey)
      check(byPairKey.replace("a.v =", "a.v <=>"))
      check(byPairKey.replace("k < 50", "k < 0"))
      check(pairMeasures + " GROUP BY a.v ORDER BY n, c, lo, hi")
      check(byPairKey.replace("b.v bucket", "b.k bucket").replace("GROUP BY b.v", "GROUP BY b.k"),
        scans = 2)
      val bySubset = byPairKey.replace("a.v = b.v", "a.v <=> b.v AND a.k = b.k")
      check(bySubset)
      val distinctKeys = pairMeasures.replace("count(b.k) FILTER (WHERE b.k < 4)",
        "count(DISTINCT b.v)").replace("a.v =", "a.v <=>")
      check(distinctKeys)
      check(distinctKeys.replace("k < 50", "k < 0"))
      check(distinctKeys.replace("a.v <=> b.v", "a.v <=> b.v AND a.k = b.k"))
      check(distinctKeys.replace("DISTINCT b.v", "DISTINCT a.v, b.v"))
      check(distinctKeys.replace("DISTINCT b.v", "DISTINCT b.k"), scans = 2)
      check(distinctKeys.replace("DISTINCT b.v)", "DISTINCT b.v) FILTER (WHERE b.k < 4)"),
        scans = 2)
      check(bySubset.replace("b.v bucket", "a.v bucket").replace("GROUP BY b.v", "GROUP BY a.v"))
      check("SELECT count(b.k), max(b.v) FROM fact a JOIN fact b ON a.v <=> b.v")
      check(rawPairs.replace("count(a.v)", "count(100 DIV (a.k + 1))"), scans = 2)
      val repeatedSum = rawPairs.replace("count(a.v)", "sum(a.v)")
      try {
        spark.conf.set("spark.sql.ansi.enabled", "true")
        val eitherSum = eitherXor.replace("bit_xor", "sum")
        val eitherProduct = eitherSum.replace("sum(b.k)", "sum(b.k * a.k)")
          .replace("sum(a.k)", "sum(a.k * b.k)")
        check(eitherProduct, scans = 2)
        check(eitherSum, scans = 2)
        val filteredSum = filteredMax.replace("max(b.k)", "sum(b.k)")
        val products = filteredSum.replace("sum(b.k)", "sum(a.k * b.k)")
        val fullProduct = fullCount.replace("count(a.k, b.k)", "sum(b.k * a.k)")
        val difference = fullProduct.replace("b.k * a.k", "b.k - a.k")
        val conditionalProduct = fullProduct.replace("b.k * a.k",
          "CASE WHEN a.k > 97 AND b.k < 3 THEN b.k * a.k END")
        val indicators = fullPairs.replace("count(*) n",
          """sum(CASE WHEN a.k > 97 AND b.k < 4 THEN 1 ELSE 0 END) n,
            |sum(IF(a.k IS NULL AND b.k < 3, 1L, 0L)) absent""".stripMargin)
        check(indicators, scans = 2)
        check(conditionalProduct, scans = 2)
        check(difference, scans = 2)
        check(fullProduct, scans = 2)
        check(products, scans = 2)
        check(filteredSum, scans = 2)
        check(filteredValues.replace("max(a.k)", "sum(a.k)"), scans = 2)
        check(repeatedSum, scans = 2)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        check(eitherProduct)
        check(eitherProduct.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
        check(eitherProduct.replace("a.v =", "a.v <=>") + " GROUP BY b.v ORDER BY b.v")
        check(eitherProduct.replace("FULL", "INNER").replace("b.k < 3", "b.k < 0"))
        check(eitherProduct.replace("a.k > 98", "a.k > b.k"), scans = 2)
        check(eitherProduct.replace("b.k * a.k", "b.k * b.k"), scans = 2)
        check(eitherSum)
        check(eitherSum.replace("FULL", "RIGHT").replace("k > 95", "k > 100"))
        check(eitherSum.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
        check(eitherSum.replace("FULL", "INNER").replace("b.k < 3", "b.k < 0"))
        check(indicators)
        check(indicators.replace("FULL", "RIGHT"))
        check(indicators.replace(" AND ", " OR "))
        check(indicators.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
        check(indicators.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
        // Nonempty groups can have no true predicates. Empty totals must stay null.
        check(indicators.replace("a.k > 97", "a.k > 200"))
        check(indicators.replace("k > 95", "k > 100").replace("k < 5", "k < 0"))
        check(indicators.replace("END) n", "END) FILTER (WHERE b.k < 0) n"), scans = 2)
        check(indicators.replace("THEN 1", "THEN 2"), scans = 2)
        check(indicators.replace("a.k > 97", "a.k > b.k"), scans = 2)
        check(conditionalProduct)
        check(conditionalProduct.replace("FULL", "RIGHT"))
        check(difference.replace("FULL", "RIGHT"))
        check(conditionalProduct.replace("FULL", "LEFT").replace("k < 5", "k < 0"))
        check(conditionalProduct.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
        check(conditionalProduct.replace("b.k * a.k", "a.k + b.k"))
        check(conditionalProduct.replace("a.k > 97", "a.k > 200"))
        check(conditionalProduct.replace("b.k * a.k", "int(a.k) * int(b.k)"), scans = 2)
        check(conditionalProduct.replace("a.k > 97", "a.k > b.k"), scans = 2)
        check(conditionalProduct.replace("a.k END", "a.k ELSE 0 END"), scans = 2)
        check(difference.replace("b.k - a.k", "IF(b.k > 1, b.k - a.k, NULL)"))
        check(difference)
        check(difference.replace("FULL", "LEFT") + " GROUP BY a.v ORDER BY a.v")
        check(difference.replace("k < 5", "k < 0"))
        check(difference.replace("b.k - a.k", "coalesce(b.k, 0) - a.k"), scans = 2)
        check(difference.replace("b.k - a.k", "int(b.k) + int(a.k)"), scans = 2)
        check(products.replace("a.k * b.k", "a.k + b.k"))
        check(products.replace("a.k * b.k", "a.v - b.k").replace("a.v =", "a.v <=>"))
        check(products.replace("a.k * b.k", "a.k + b.k").replace("a.k > 2", "a.k > 200"))
        check(fullProduct)
        check(fullProduct.replace("FULL", "LEFT"))
        check(fullProduct.replace("k < 5", "k < 0"))
        check(fullProduct.replace("a.v =", "a.v <=>") + " GROUP BY a.v ORDER BY a.v")
        check(fullProduct.replace("b.k * a.k", "coalesce(b.k, 1) * a.k"), scans = 2)
        check(pairMeasures.replace("count(b.k)", "sum(b.k)").replace("min(a.k)", "sum(a.k)"))
        check(outerPairs.replace("min(b.k)", "sum(b.k)").replace("min(a.k)", "sum(a.k)"))
        check(fullPairs.replace("min(b.k)", "sum(b.k)").replace("min(a.k)", "sum(a.k)"))
        check(products)
        check(products.replace("a.k * b.k", "b.k * a.k"))
        check(products.replace("a.v =", "a.v <=>").replace("a.k * b.k", "a.v * b.v"))
        check(products.replace("a.v =", "a.v <=>").replace("b.k < 4", "b.k = 0"))
        check(products.replace("a.k * b.k", "coalesce(a.v, 9223372036854775807L) * b.k")
          .replace("a.v =", "a.v <=>"))
        check(products.replace("k < 50", "k < 0"))
        check(products.replace("a.k * b.k", "int(a.k) * int(b.k)"), scans = 2)
        check(products.replace("a.k * b.k", "a.k * a.v"), scans = 2)
        check(filteredSum)
        check(filteredValues.replace("max(a.k)", "sum(a.k)"))
        check(conditionalPairs.replace("min(CASE", "sum(CASE"))
        check(filteredSum.replace("a.v =", "a.v <=>").replace("sum(b.k)", "sum(a.v)"))
        check(filteredSum.replace("a.k > 2", "a.k > 200") + " GROUP BY a.v ORDER BY n, lo")
        check(filteredSum.replace("k < 50", "k < 0"))
        check(repeatedSum)
        check(repeatedSum.replace("sum(a.v)", "sum(9223372036854775807L)"))
        check(repeatedSum.replace("k < 50", "k < 0"))
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", ansi)
      }
      // A raw build can repeat probe rows without changing these totals.
      val rawInner = membershipTotal.replace("LEFT ANTI", "INNER").replace("k < 5", "k < 50")
        .replace("count(*)", "bit_and(a.k)").replace("count(a.v)", "bit_or(a.k)")
      check(rawInner)
      check(rawInner.replace("a.v =", "a.v <=>").replace("bit_or(a.k)", "count(DISTINCT a.v)"))
      check(rawInner.replace("k < 50", "k < 0"))
      check(rawInner.replace("bit_or(a.k)", "bit_xor(a.k)"))
      val xor = filteredMax.replace("max(b.k)", "bit_xor(b.k)").replace("a.v =", "a.v <=>") +
        " GROUP BY a.v ORDER BY a.v"
      check(xor)
      check(xor.replace("bit_xor(b.k)", "bit_xor(a.k)"))
      check(xor.replace("bit_xor(b.k)", "bit_xor(b.v)"))
      check(xor.replace("a.k > 2", "a.k > 200"))
      check(xor.replace("k < 50", "k < 0"))
      check(xor.replace("bit_xor(b.k)", "bit_xor(DISTINCT b.k)"), scans = 2)
      check(rawInner.replace("bit_or(a.k)", "count(a.k)"))
      check(rawInner.replace("a.k < 4", "b.v < 4"))
      check(inner.replace("count(a.v)", "count(b.v)"), scans = 2)
      check(qualified.replace("HAVING max(k) FILTER (WHERE k > 3) > 7",
        "HAVING 100 DIV count(*) > 1"), scans = 2)
      val bits = membershipTotal.replace("min(a.k)", "bit_xor(a.v)")
        .replace("count(a.v)", "bit_and(a.k)").replace("max(a.k)", "bit_or(a.k)")
      check(bits)
      check(bits.replace("ANTI", "SEMI"))
      check(bits.replace("a.v =", "a.v <=>").replace("k < 5", "k < 100"))
      check(bits.replace("bit_xor(a.v)", "bit_xor(DISTINCT a.k)"), scans = 2)
      check(bits.replace("a.v =", "a.v <=>").replace("bit_and(a.k)", "bit_and(100 DIV a.k)"),
        scans = 2)
      val keyTotal = membershipTotal.replace("count(a.v)", "count(DISTINCT a.v)")
      check(keyTotal)
      check(keyTotal.replace("ANTI", "SEMI").replace("a.v =", "a.v <=>"))
      check(keyTotal.replace("k < 5", "k < 100").replace("a.v =", "a.v <=>"))
      check(keyTotal.replace("DISTINCT a.v", "DISTINCT if(a.k < 10, a.v, null)"))
      check(keyTotal.replace("DISTINCT a.v)", "DISTINCT a.v) FILTER (WHERE a.k < 10)"))
      check(keyTotal + " LEFT ANTI JOIN (SELECT v FROM fact WHERE k = 9) d ON d.v = a.v")
      val composite = keyTotal.replace("SELECT v", "SELECT v, k")
        .replace("a.v = b.v", "a.v <=> b.v AND b.k = a.k")
      check(composite.replace("DISTINCT a.v", "DISTINCT a.k, a.v"))
      val subtotal = composite.replace("n, count", "n, a.v AS bucket, count")
        .replace("DISTINCT a.v", "DISTINCT a.k") + " GROUP BY a.v ORDER BY bucket"
      check(subtotal)
      check(subtotal.replace("ANTI", "SEMI"))
      check(subtotal.replace("DISTINCT a.k", "DISTINCT a.v, a.k"))
      check(subtotal.replace("DISTINCT a.k", "DISTINCT if(a.k < 10, a.k, null)"))
      check(subtotal.replace("k < 5", "k < 100"))
      check(subtotal.replace("count(DISTINCT a.k)", "count(a.k)"))
      check(subtotal.replace("a.v AS bucket, ", "").replace("ORDER BY bucket", "ORDER BY lo"))
      // A counted grouping column contributes zero for null and one otherwise.
      check(subtotal.replace("DISTINCT a.k", "DISTINCT a.v"))
      // Eliminating the join leaves the original grouping and measures intact,
      // even when they reference a non-key column.
      val priceGroup = subtotal.replace("a.v AS bucket", "a.price AS bucket")
        .replace("GROUP BY a.v", "GROUP BY a.price")
      check(priceGroup)
      check(priceGroup.replace("k < 5", "price < 5"), scans = 2)
      // Multiple surviving (v, k) pairs can contribute the same v.
      check(composite)
      check(composite.replace("ANTI", "SEMI").replace("k < 5", "k < 50"))
      check(composite.replace("k < 5", "k < 100"))
      val conditionalKey = composite.replace("DISTINCT a.v", "DISTINCT if(a.k < 20, a.v, null)")
      check(conditionalKey)
      check(conditionalKey.replace("ANTI", "SEMI"))
      check(conditionalKey.replace("a.k < 20", "a.k < 0"))
      check(conditionalKey.replace("k < 5", "k < 100"))
      check(conditionalKey.replace("if(a.k < 20, a.v, null)",
        "CASE WHEN a.price < 10 THEN a.v END"))
      check(composite.replace("DISTINCT a.v)", "DISTINCT a.v) FILTER (WHERE a.k < 20)"))
      check(subtotal.replace("DISTINCT a.k", "DISTINCT if(a.k < 20, a.v, null)"))
      val priceCount = composite.replace("DISTINCT a.v", "DISTINCT if(a.k < 20, a.price, null)")
      check(priceCount)
      check(priceCount.replace("k < 5", "price < 5"), scans = 2)
      check("""SELECT count(DISTINCT a.v) FROM fact a LEFT ANTI JOIN
        |(SELECT k, v FROM fact WHERE k < 5) b ON a.k = b.k AND a.v <=> b.v""".stripMargin)
      // A non-key field can take multiple values within the same group.
      check(keyTotal.replace("DISTINCT a.v", "DISTINCT a.v, a.k"), scans = 2)
      check(membershipTotal.replace("min(a.k)", "avg(a.k)"), scans = 2)
      // Conditional measures keep their own null and fallback behavior even
      // when a different row in the group witnesses membership.
      val conditionalMeasures = membershipTotal.replace("min(a.k)", "min(coalesce(a.v, a.k))")
        .replace("count(a.v)", "count(if(a.k < 10, a.v, null))")
        .replace("max(a.k)", "max(case when a.v > 2 then a.k else a.v end)")
      check(conditionalMeasures)
      check(conditionalMeasures.replace("ANTI", "SEMI"))
      check(conditionalMeasures.replace("a.v =", "a.v <=>").replace("k < 5", "k < 100"))
      check(conditionalMeasures.replace("a.v =", "a.v <=>")
        .replace("coalesce(a.v, a.k)", "if(a.v > 2, a.k, 100 DIV a.k)"),
        scans = 2)
      // Exclusion removes k = 0 before DIV. Evaluating it earlier could throw.
      check(membershipTotal.replace("a.v =", "a.v <=>")
        .replace("min(a.k)", "min(100 DIV a.k)"), scans = 2)
      check(membershipTotal.replace("a.v = b.v", "a.k = b.v"), scans = 2)
      try {
        val totalSum = membershipTotal.replace("min(a.k)", "sum(a.k)")
        spark.conf.set("spark.sql.ansi.enabled", "true")
        check(totalSum, scans = 2)
        val conditionalSum = totalSum.replace("sum(a.k)", "sum(if(a.v > 2, a.k, null))")
        check(conditionalSum, scans = 2)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        check(totalSum)
        check(conditionalSum)
      } finally {
        spark.conf.set("spark.sql.ansi.enabled", ansi)
      }
      check(groupMembershipSql.replace("k < 5", "k < 0"))
      check(groupMembershipSql.replace("a.v = b.v", "a.k = b.v"), scans = 2)
      check(groupMembershipSql.replace("max(a.k)", "max(a.k + 1)"), scans = 2)
      check(groupMembershipSql.replace("SELECT v", "SELECT v, k")
        .replace("a.v = b.v", "a.v = b.v AND a.k < b.k"), scans = 2)
      // Semi and anti joins test the same group without projecting it. A
      // null comparison must preserve the left row for an anti join.
      check(s"""SELECT * FROM $right LEFT ANTI JOIN $left
        |ON r.v <=> l.v AND r.s > l.n ORDER BY r.v""".stripMargin)
      check(s"""SELECT * FROM $frequent LEFT SEMI JOIN $amounts
        |ON f.v <=> a.v AND a.c <= f.n LEFT ANTI JOIN $counted
        |ON f.v = t.v AND t.c < f.n ORDER BY f.v""".stripMargin)
      check(s"""SELECT * FROM $renamed LEFT ANTI JOIN $reordered
        |ON l.bucket <=> r.tag AND l.id = r.ref AND r.s > l.n ORDER BY l.id""".stripMargin)
      check(s"""SELECT * FROM $renamed LEFT SEMI JOIN $reordered
        |ON l.bucket = r.tag AND r.s > l.n ORDER BY l.id""".stripMargin, scans = 2)
      check(s"""SELECT * FROM $left LEFT ANTI JOIN $counted
        |ON l.v = t.v AND 100 DIV l.n > t.c ORDER BY l.v""".stripMargin, scans = 2)
      // Membership predicates read the earlier null-extended measures. UNKNOWN
      // keeps the group for an anti join and rejects it for a semi join.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT ANTI JOIN $frequent ON l.v <=> f.v AND t.c < f.n
        |LEFT JOIN $right ON l.v <=> r.v ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT SEMI JOIN $frequent ON l.v <=> f.v AND coalesce(t.c, 0L) < f.n
        |ORDER BY l.v""".stripMargin)
      // A null-extended key alone cannot identify the group for null-safe equality.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT ANTI JOIN $frequent ON t.v <=> f.v ORDER BY l.v""".stripMargin, scans = 2)
      // The later predicate needs the null-extended count from the earlier side.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v = l.v AND t.c < r.s ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v <=> l.v AND r.s > t.c
        |LEFT JOIN $frequent ON f.v <=> l.v AND f.n <= r.s ORDER BY l.v""".stripMargin)
      // A missing count can still match through a default or null-safe equality.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v = l.v AND coalesce(t.c, 0L) < r.s
        |ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v
        |LEFT JOIN $right ON r.v = l.v AND t.c <=> r.s ORDER BY l.v""".stripMargin)
      // Missing or rejected groups can enable a later match. Reuse both
      // null-extended values in a subsequent comparison.
      check(s"""SELECT * FROM $left LEFT JOIN $counted ON l.v = t.v AND t.c > l.n
        |LEFT JOIN $right ON r.v <=> l.v AND (t.c IS NULL OR r.s < t.c)
        |LEFT JOIN $frequent ON f.v <=> l.v AND coalesce(r.s, t.c, 0L) < f.n
        |ORDER BY l.v""".stripMargin)
      check(s"""SELECT * FROM $left LEFT JOIN $frequent ON l.v = f.v
        |LEFT JOIN $right ON r.v = l.v AND 100 DIV f.n > r.s
        |ORDER BY l.v""".stripMargin, scans = 2)
      check(s"""SELECT * FROM $left LEFT JOIN $counted
        |ON l.v = t.v AND 100 DIV l.n > t.c ORDER BY l.v""".stripMargin, scans = 2)
      check(s"""SELECT * FROM $left JOIN (SELECT k, count(*) c FROM fact GROUP BY k) r
        |ON l.v = r.k ORDER BY l.v""".stripMargin, scans = 2)
      // Join all components, including a nullable one. The keys are in
      // different orders and the third branch uses IDs from both earlier inputs.
      val byPair = "(SELECT k, v, count(*) n FROM fact WHERE k < 30 GROUP BY k, v) l"
      val reversed = """(SELECT v, k, sum(k) FILTER (WHERE k > 50) s
        |FROM fact WHERE k >= 5 GROUP BY v, k) r""".stripMargin
      val pairs = s"SELECT * FROM $byPair JOIN $reversed ON "
      check(s"""SELECT * FROM $byPair LEFT JOIN $reversed
        |ON l.k = r.k AND r.v <=> l.v ORDER BY l.k""".stripMargin)
      check(s"SELECT * FROM $byPair LEFT JOIN $reversed ON l.v = r.v ORDER BY l.k, r.k",
        scans = 2)
      check(pairs + "l.k = r.k AND r.v = l.v ORDER BY l.k")
      check(pairs + """r.v = l.v AND l.k = r.k
        |JOIN (SELECT k, v, max(v) m FROM fact WHERE k < 10 GROUP BY k, v) t
        |ON t.k = r.k AND l.v = t.v ORDER BY t.k""".stripMargin)
      check(pairs + "l.k = r.k ORDER BY l.k", scans = 2)
      check(pairs + "l.k = r.v AND l.v = r.k ORDER BY l.k", scans = 2)
      check(pairs + "l.k = r.k AND l.v <=> r.v ORDER BY l.k")
      check(pairs + "r.v = l.v AND l.k <=> r.k ORDER BY l.k")
      check(pairs + "r.v <=> l.v AND l.k <=> r.k ORDER BY l.k")
      check(pairs + "l.k <=> r.v AND l.v <=> r.k ORDER BY l.k", scans = 2)
      check(pairs + "l.k = r.k AND l.v = r.v AND l.n > r.s ORDER BY l.k")
      // Both comparisons must survive, including the one on a hidden key.
      // A null measure rejects the group unless another disjunct is true.
      check(s"""SELECT f.v, a.s, l.n FROM $frequent JOIN $amounts
        |ON f.v <=> a.v AND (a.s > f.n OR f.n > a.v)
        |JOIN $left ON a.v <=> l.v AND a.c > l.n ORDER BY f.v""".stripMargin)
      check(s"""SELECT l.id, r.s FROM $renamed JOIN $reordered
        |ON l.bucket <=> r.tag AND l.id = r.ref AND r.s >= l.n
        |ORDER BY l.id""".stripMargin)
      // Do not move a potentially throwing comparison across a join.
      check(s"""SELECT * FROM $left JOIN $counted
        |ON l.v = t.v AND 100 DIV l.n > t.c ORDER BY l.v""".stripMargin, scans = 2)
      // Sixteen pairs fill the measure budget. Keep the last summary separate.
      val wide = Seq.fill(17)(summary).mkString(" UNION ALL ")
      val widePlan = spark.sql(wide).queryExecution.optimizedPlan
      assert(widePlan.isInstanceOf[Union] && widePlan.children.size == 2, widePlan)
      assert(spark.sql(wide).collect().length == 17)
      // A post-aggregate filter can remove the single row of a branch.
      check(s"SELECT n, s FROM ($empty) t WHERE n = 0")
      check("""SELECT count(DISTINCT v) FROM fact WHERE k < 5 UNION ALL
        |SELECT count(*) FROM fact WHERE k > 10""".stripMargin)
      check("""SELECT count(*) FROM fact WHERE k < 5 GROUP BY v UNION ALL
        |SELECT count(*) FROM fact WHERE k > 10""".stripMargin, scans = 2)
      check("""SELECT count(*) FROM fact WHERE k > 0 AND 10 DIV k > 1 UNION ALL
        |SELECT count(*) FROM fact WHERE k < 3""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE k < 10) n,
        |(SELECT sum(v) FROM fact WHERE k > 100) s,
        |(SELECT avg(price) FROM fact WHERE k > 20) a""".stripMargin)
      check("""SELECT * FROM (SELECT count(DISTINCT v) n, avg(v) a FROM fact WHERE k < 4)
        |CROSS JOIN (SELECT count(DISTINCT v) m, sum(v) s FROM fact WHERE k >= 4)""".stripMargin)
      check("""SELECT * FROM (SELECT count(*) n FROM fact WHERE k < 0)
        |CROSS JOIN (SELECT count(*) m FROM fact WHERE k > 200)""".stripMargin)
      check("""SELECT * FROM
        |(SELECT count(*) FILTER (WHERE v > 2) n, sum(v) FILTER (WHERE k < 3) s
        | FROM fact WHERE k > 10) CROSS JOIN
        |(SELECT max(k) FILTER (WHERE v IS NULL) m FROM fact WHERE k < 50)""".stripMargin)
      check("""SELECT (SELECT count(*) FILTER (WHERE v > 2) FROM fact),
        |(SELECT sum(k) FILTER (WHERE v > 2) FROM fact WHERE k < 10)""".stripMargin)
      check("""SELECT (SELECT count(*) FILTER (WHERE 100 DIV k > 1) FROM fact WHERE k > 0),
        |(SELECT sum(k) FROM fact WHERE k < 10)""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE v IN (1, 2, NULL)),
        |(SELECT sum(k) FILTER (WHERE v IN (1, 4)) FROM fact),
        |(SELECT max(v) FROM fact WHERE k IN (1,2,3,4,5,6,7,8,9,10,11,12))""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE k > 0 AND v IN (1, 10 DIV k)),
        |(SELECT sum(k) FROM fact WHERE k IN (0, 2))""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE v NOT IN (1, 2, NULL)),
        |(SELECT sum(k) FILTER (WHERE v NOT IN (1, 4)) FROM fact),
        |(SELECT max(v) FROM fact WHERE k NOT IN (1,2,3,4,5,6,7,8,9,10,11,12))""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE k > 0 AND v NOT IN (1, 10 DIV k)),
        |(SELECT sum(k) FROM fact WHERE k NOT IN (0, 2))""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE NOT (v IS NOT NULL AND v IN (1, 2))),
        |(SELECT count(*) FROM fact WHERE v NOT IN (3, 4))""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE v < 2 OR v > 4),
        |(SELECT sum(k) FROM fact WHERE v IS NULL OR v > 5),
        |(SELECT max(v) FROM fact WHERE v < 1 OR v BETWEEN 2 AND 4)""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE v <> 2),
        |(SELECT sum(k) FILTER (WHERE v <> 3) FROM fact),
        |(SELECT max(v) FROM fact WHERE k <> 10)""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE k > 0 AND 10 DIV k <> 1),
        |(SELECT sum(k) FROM fact WHERE k <> 2)""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE coalesce(v, 0) < 2),
        |(SELECT sum(k) FILTER (WHERE coalesce(v, k, 0) > 4) FROM fact),
        |(SELECT max(v) FROM fact WHERE coalesce(v, 7) > 6)""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE k > 0 AND coalesce(v, 10 DIV k) > 1),
        |(SELECT sum(k) FROM fact WHERE k < 2)""".stripMargin, scans = 2)
      check("""SELECT (SELECT count(*) FROM fact WHERE greatest(v, 1) < 2),
        |(SELECT sum(k) FILTER (WHERE least(v, 5) > 4) FROM fact),
        |(SELECT max(k) FROM fact WHERE greatest(least(v, 5), 2) = 2)""".stripMargin)
      check("""SELECT (SELECT count(*) FROM fact WHERE k > 0 AND least(v, 10 DIV k) > 1),
        |(SELECT sum(k) FROM fact WHERE greatest(v, 1) < 2)""".stripMargin, scans = 2)
      check("""SELECT (SELECT bit_and(v) FROM fact WHERE k < 10),
        |(SELECT bit_or(k) FILTER (WHERE v > 2) FROM fact WHERE k < 50),
        |(SELECT bit_xor(v) FROM fact WHERE k > 100)""".stripMargin)
      check("""SELECT (SELECT bit_or(10 DIV k) FROM fact WHERE k > 0),
        |(SELECT bit_xor(k) FROM fact WHERE k < 2)""".stripMargin, scans = 2)
      check("""SELECT (SELECT bool_and(v > 1) FROM fact WHERE k < 20),
        |(SELECT bool_or(v < 3) FILTER (WHERE k > 2) FROM fact WHERE k < 50),
        |(SELECT bool_or(v IS NULL) FROM fact WHERE k > 100)""".stripMargin)
      check("""SELECT (SELECT bool_and(10 DIV k > 0) FROM fact WHERE k > 0),
        |(SELECT bool_or(v > 5) FROM fact WHERE k < 2)""".stripMargin, scans = 2)
      val other = dir.resolve("other").toString
      spark.range(10).selectExpr("id k", "id % 2 flag").write.parquet(other)
      spark.read.parquet(other).createOrReplaceTempView("other")
      check("SELECT count(*) FROM fact UNION ALL SELECT count(*) FROM other", scans = 2)
      // SELECT * checks that both sets of interleaved totals stay in order.
      // A missing input row gives a null sum and a zero count.
      val interleaved = """SELECT * FROM (SELECT sum(v) s, count(*) n FROM fact WHERE k > 200)
        |CROSS JOIN (SELECT max(k) m FROM other WHERE flag = 1)
        |CROSS JOIN (SELECT count(DISTINCT v) c FROM fact WHERE k < 10)
        |CROSS JOIN (SELECT sum(k) t FROM other WHERE flag = 0)""".stripMargin
      check(interleaved, scans = 2)
      check(interleaved.replace("max(k) m", "max(k) m, min(flag) f"), scans = 2)
      // HAVING may suppress the only row, even if all other totals pass.
      // Exercise a hidden count, an unknown comparison and a null sum.
      val crossHaving = """SELECT * FROM (SELECT sum(v) s FROM fact WHERE k < 10
        |HAVING count(*) > 0) a CROSS JOIN (SELECT max(k) m FROM other) b
        |CROSS JOIN (SELECT sum(k) t FROM fact WHERE k > 200 HAVING t IS NULL) c""".stripMargin
      check(crossHaving, scans = 2)
      check(crossHaving.replace("count(*) > 0", "count(*) > 20"), scans = 2)
      check(crossHaving.replace("t IS NULL", "t > 0"), scans = 2)
      check(crossHaving.replace("t IS NULL", "100 DIV t > 1"), scans = 3)
      check("""SELECT * FROM (SELECT sum(v) s FROM fact HAVING s > 0) a
        |CROSS JOIN (SELECT count(*) n FROM fact WHERE k < 0 HAVING n = 0) b""".stripMargin)
      // A grouped relation can multiply rows. Leave the join tree intact.
      check("""SELECT * FROM (SELECT sum(k) s FROM fact)
        |CROSS JOIN (SELECT flag, max(k) m FROM other GROUP BY flag)
        |CROSS JOIN (SELECT min(k) t FROM fact) ORDER BY flag""".stripMargin, scans = 3)
      // The unrelated input can duplicate a group. Keep its comparisons
      // with later measures outside the shared scan, even across projections.
      val trailing = """SELECT o.k, a.v, b.n, c.m FROM other o
        |JOIN (SELECT v, sum(k) s FROM fact WHERE k < 70 GROUP BY v) a
        |  ON o.flag = a.v
        |JOIN (SELECT v, count(*) n FROM fact WHERE k > 20 GROUP BY v) b
        |  ON b.v <=> a.v AND o.k < b.n
        |JOIN (SELECT v, max(k) m FROM fact WHERE k < 90 GROUP BY v) c
        |  ON a.v = c.v AND a.s > c.m AND o.k < c.m
        |ORDER BY o.k""".stripMargin
      check(trailing, scans = 2)
      check(trailing.replace("k > 20", "k > 200"), scans = 2)
      // Without a connecting key inside the group, keep the last scan separate.
      check(trailing.replace("a.v = c.v", "o.flag = c.v"), scans = 3)
      // Both tables have k in the same position. Grouped branches can return
      // to an earlier table, while global summaries share only adjacent scans.
      val totals = Seq("fact", "fact", "other", "other", "fact").zipWithIndex.map {
        case (table, i) => s"SELECT $i tag, count(*) n FROM $table WHERE k > $i"
      }
      check(totals.mkString(" UNION ALL "), scans = 3)
      check(totals.map(_ + " GROUP BY k").mkString(" UNION ALL ") + " ORDER BY tag",
        scans = 2)
      // The first branch has no residual predicate after factoring out a shared filter.
      check("""SELECT (SELECT count(*) FROM fact WHERE v > 0) n,
        |(SELECT sum(k) FROM fact WHERE v > 0 AND k < 10) s""".stripMargin)
      check("""SELECT * FROM
        |(SELECT count(*) n FROM fact f JOIN other d ON f.k = d.k
        | WHERE f.v > 0 AND d.k < 4) CROSS JOIN
        |(SELECT count(*) m FROM fact f JOIN other d ON f.k = d.k
        | WHERE f.v > 0 AND d.k >= 4)""".stripMargin, scans = 2)
      // Both sides contribute grouping columns. Several dimension rows
      // match each fact row, and the branch predicates overlap.
      val joinedSummary = """SELECT f.v, d.flag, count(*) n FROM fact f JOIN other d
        |ON f.v = d.flag WHERE d.k < 7 GROUP BY f.v, d.flag""".stripMargin
      val flipped = """SELECT d.flag, f.v, sum(f.k) s FROM fact f JOIN other d
        |ON f.v = d.flag WHERE d.k > 3 GROUP BY d.flag, f.v""".stripMargin
      val combined = s"""SELECT * FROM ($joinedSummary) l JOIN ($flipped) r
        |ON l.v = r.v AND l.flag = r.flag ORDER BY l.v""".stripMargin
      check(combined, scans = 2)
      check(combined.replace("d.k > 3", "f.k > 50"), scans = 2)
      check(combined.replace("f.v = d.flag WHERE d.k >", "f.v = d.k WHERE d.k >"), scans = 4)
      check(combined.replace("l.v = r.v AND l.flag = r.flag",
        "l.v = r.flag AND l.flag = r.v"), scans = 4)
      check(s"""$joinedSummary UNION ALL
        |SELECT f.v, d.flag, count(*) n FROM fact f JOIN other d
        |ON f.v = d.flag WHERE d.k > 8 GROUP BY f.v, d.flag ORDER BY 1, 2, 3""".stripMargin,
        scans = 2)
      // Both lookups can duplicate fact rows. The branch filters use the
      // first lookup, so compute their masks below the second join.
      val lookups = combined.replace("d.flag WHERE",
        "d.flag JOIN other e ON f.v = e.flag WHERE")
      check(lookups, scans = 3)
      val nested = spark.sql(lookups).queryExecution.optimizedPlan
      assert(nested.exists {
        case j: Join => j.right.output.count(_.name.startsWith("_branch_filter_")) == 2
        case _ => false
      }, nested)
      check(lookups.replace(") l JOIN", ") l LEFT JOIN"), scans = 3)
      check(lookups.replace("e.flag WHERE d.k >", "e.k WHERE d.k >"), scans = 6)
      check(lookups.replace("f.v = e.flag", "f.v < e.k"), scans = 6)
      check(lookups.replace("d.k > 3", "e.k > 3"), scans = 3)
      // Duplicate build keys must preserve membership semantics. Vary the
      // lookup filter below an inner join that can multiply the probe rows.
      val membership = combined.replace("ON f.v = d.flag",
        "ON f.v = d.flag LEFT SEMI JOIN " +
          "(SELECT flag FROM other WHERE k < 6) e ON f.v = e.flag")
      check(membership, scans = 3)
      val filtered = membership.replaceFirst("k < 6", "k < 1")
      check(filtered, scans = 3)
      val decimals = filtered
        .replace("count(*) n", "sum(f.price) n").replace("sum(f.k) s", "sum(f.price) s")
      check(decimals, scans = 3)
      // Model an inlined CTE with different output aliases but the same
      // aggregate result ID in both branches. Use integral inputs so decimal
      // lowering in the optimized plan does not wrap the aggregates.
      enabled = false
      val slot = NamedExpression.newExprId
      val repeated = spark.sql(filtered).queryExecution.optimizedPlan.transformAllExpressions {
        case ae: AggregateExpression => ae.copy(resultId = slot)
      }
      enabled = true
      val merged = FuseScalarAggregates(repeated)
      val ids = merged.collect { case a: Aggregate =>
        a.aggregateExpressions.flatMap(_.collect { case ae: AggregateExpression => ae.resultId })
      }
      assert(ids.exists(_.size == 4) && ids.forall(xs => xs.distinct.size == xs.size), merged)
      check(filtered.replace("k < 1", "k < 0"), scans = 3)
      check(filtered.replace("f.v = d.flag LEFT", "f.k = d.k LEFT"), scans = 3)
      // A different enclosing join must prevent sharing even if the semi
      // joins themselves have compatible inputs and keys.
      check(filtered.replaceFirst("f.v = d.flag", "f.v = d.k"), scans = 6)
      check(membership.replaceFirst("f.v = e.flag", "f.k = e.flag"), scans = 6)
      // For a direct semi join, different filters may select different rows
      // of a duplicate key. A probe row still counts once per matching segment.
      def segment(id: Int, pred: String): String =
        s"""SELECT $id tag, f.v, count(*) n FROM fact f LEFT SEMI JOIN
          |(SELECT flag FROM other WHERE $pred) e ON f.v = e.flag
          |WHERE f.k > $id GROUP BY f.v""".stripMargin
      val segments = Seq(segment(0, "k < 1"), segment(1, "k > 4"),
        segment(2, "k > 20"), segment(3, "k = 3"))
      check(segments.mkString(" UNION ALL ") + " ORDER BY tag, v", scans = 2)
      check(segments.take(2).mkString(" UNION ALL ")
        .replaceFirst("f.v = e.flag", "f.k = e.flag") + " ORDER BY tag, v", scans = 4)
      // Duplicate pairs can satisfy different filters. Neither component
      // alone identifies the rows that qualify, and nulls must not match.
      val pairPath = dir.resolve("pairs").toString
      spark.sql("""SELECT * FROM VALUES (1L, 1L, 2), (1L, 1L, 8), (1L, 1L, 8),
        |(1L, 2L, 3), (8L, 1L, 9), (3L, NULL, 4), (3L, NULL, 9),
        |(3L, NULL, 9) AS t(x, y, score)""".stripMargin)
        .write.parquet(pairPath)
      spark.read.parquet(pairPath).createOrReplaceTempView("pairs")
      // Keep unmatched probes and duplicate matches. A condition on the
      // dimension in ON runs before null extension, unlike a WHERE filter.
      def outerTotals(where: String): String =
        s"""SELECT f.v, count(*) n, count(p.x) matches, sum(f.price)
          |FILTER (WHERE p.score IS NULL) s FROM fact f LEFT JOIN pairs p
          |ON f.k = p.x AND p.score > 3 WHERE $where GROUP BY f.v""".stripMargin
      val early = outerTotals("f.k < 20")
      val laterTotals = outerTotals("f.k >= 3 AND (p.score IS NULL OR f.k < 12)")
      check(s"""SELECT * FROM ($early) a LEFT JOIN ($laterTotals) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 2)
      val different = laterTotals.replace("p.score > 3", "p.score > 8")
      check(s"""SELECT * FROM ($early) a LEFT JOIN ($different) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 4)
      val restricted = early.replace("LEFT JOIN pairs",
        "LEFT SEMI JOIN other o ON f.v = o.k LEFT JOIN pairs")
      check(s"""SELECT * FROM ($restricted) a LEFT JOIN ($early) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 3)
      // An optional membership test precedes two joins that can each
      // replicate a probe. The second join also reads the first dimension.
      val chain = s"""SELECT * FROM ($restricted) a LEFT JOIN ($early) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin
        .replace("count(p.x)", "count(d.flag)")
        .replace("WHERE f.k", "LEFT JOIN other d ON p.x = d.flag WHERE f.k")
      check(chain, scans = 4)
      check(chain.replace("LEFT SEMI", "LEFT ANTI"), scans = 4)
      // Ordinary equality between summaries rejects null grouping keys
      // on the optional side only. Both dimensions still reject nulls.
      val groupedProbe = chain.replace("LEFT SEMI", "LEFT ANTI")
        .replace("p.x = d.flag", "f.v = d.flag").replace("a.v <=> b.v", "a.v = b.v")
      check(groupedProbe, scans = 4)
      check(chain.replaceFirst("p.x = d.flag", "f.k = d.flag"), scans = 7)
      check(chain.replaceFirst("p.score > 3", "p.score > 8"), scans = 7)
      def paired(id: Int, cond: String): String =
        s"""SELECT $id tag, f.v, count(*) n FROM fact f LEFT SEMI JOIN
          |(SELECT x, y FROM pairs WHERE $cond) d ON f.k = d.x AND d.y = f.v
          |GROUP BY f.v""".stripMargin
      val pairedUnion = paired(1, "score < 5") + " UNION ALL " +
        paired(2, "score > 6") + " ORDER BY tag, v"
      check(pairedUnion, scans = 2)
      check(pairedUnion.replaceFirst("d.y = f.v", "d.y = f.k"), scans = 4)
      check(pairedUnion.replace("d.y = f.v", "d.y <=> f.v"), scans = 2)
      check(pairedUnion.replace("d.y = f.v", "d.y > f.v"), scans = 2)
      // An absent pair (including a null probe key) survives every anti
      // join. Duplicate matches only remove the branches whose filters pass.
      val excluded = pairedUnion.replace("LEFT SEMI", "LEFT ANTI")
      check(excluded, scans = 2)
      check(excluded.replace("score > 6", "score > 20"), scans = 2)
      check(excluded.replace("d.y = f.v", "d.y <=> f.v"), scans = 2)
      // An anti join keeps a probe when its ON guard is false or unknown,
      // including the (3, null) pair that matches the null-safe lookup.
      val guardedPairs = excluded.replace("d.y = f.v", "d.y <=> f.v AND f.v > 0")
        .replaceFirst("f.v > 0", "f.k > 1 AND f.k < 5")
      check(guardedPairs, scans = 2)
      check(guardedPairs.replace("f.v, count(*) n", "count(*) n, sum(f.k) s")
        .replace("GROUP BY f.v", "").replace("ORDER BY tag, v", "ORDER BY tag"), scans = 2)
      // The guard is constant across matches of the same key tuple. When
      // d.y is null, the comparison is unknown and only the anti join keeps it.
      check(guardedPairs.replaceFirst("f.v > 0", "f.v > d.x"), scans = 2)
      val keyGuard = guardedPairs.replace("f.v > 0", "f.k > d.y")
      check(keyGuard, scans = 2)
      check(keyGuard.replace("LEFT ANTI", "LEFT SEMI"), scans = 2)
      check(keyGuard.replaceFirst("LEFT ANTI", "LEFT SEMI"), scans = 2)
      check(keyGuard.replace("f.k = d.x", "d.x = f.k")
        .replace("f.k > d.y", "(f.k > d.y OR d.y IS NULL)"), scans = 2)
      // Different duplicates supply the minimum and maximum. Restrict each
      // bound to its own branch, including empty and all-null groups.
      val ranges = excluded.replace("d.y = f.v", "d.y >= f.v")
        .replaceFirst("d.y >= f.v", "f.v > d.y")
      check(ranges, scans = 2)
      check(ranges.replaceFirst("LEFT ANTI", "LEFT SEMI"), scans = 2)
      check(ranges.replace("score > 6", "score > 20"), scans = 2)
      check(ranges.replace("f.v > d.y", "d.y <= f.v"), scans = 2)
      check(ranges.replace("f.v > d.y", "f.v > 0"), scans = 2)
      check(ranges.replace("d.y >= f.v", "d.y = f.v"), scans = 4)
      // Two range comparisons must agree on a single build row.
      check(ranges.replace("d.y >= f.v", "d.y >= f.v AND d.y < f.k"), scans = 4)
      // An implicit widening cast on score is outside direct integral bounds.
      check(keyGuard.replace("x, y FROM", "x, y, score FROM")
        .replace("f.k > d.y", "f.k > d.score"), scans = 4)
      check(guardedPairs.replaceFirst("f.v > 0", "f.v + 1 > 0"), scans = 4)
      // A missing pair contributes only to anti branches, regardless of
      // which branch supplies the shared join. Keep different keys separate.
      val includedFirst = excluded.replaceFirst("LEFT ANTI", "LEFT SEMI")
      check(includedFirst, scans = 2)
      check(includedFirst.replace("d.y = f.v", "d.y = f.v AND f.k < 3"), scans = 2)
      // The duplicate (3, null) tuple matches both filters only under <=>.
      // Only null-safe branches can see its bit, regardless of branch order.
      check(includedFirst.replace("d.y = f.v", "d.y <=> f.v"), scans = 2)
      check(includedFirst.replaceFirst("d.y = f.v", "d.y <=> f.v"), scans = 2)
      // Exercise the branch masks without inferred IS NOT NULL filters.
      val propagation = "spark.sql.constraintPropagation.enabled"
      val previous = spark.conf.get(propagation)
      spark.conf.set(propagation, false)
      try {
        check(includedFirst.replace("d.y = f.v", "d.y <=> f.v")
          .replaceFirst("d.y <=> f.v", "f.v = d.y"), scans = 2)
        check(excluded.replaceFirst("d.y = f.v", "d.y <=> f.v"), scans = 2)
        check(ranges.replace("f.k = d.x", "f.k <=> d.x"), scans = 2)
        check(pairedUnion.replaceFirst("d.y = f.v", "d.y <=> f.v"), scans = 2)
      } finally {
        spark.conf.set(propagation, previous)
      }
      check(pairedUnion.replaceFirst("LEFT SEMI", "LEFT ANTI"), scans = 2)
      check(includedFirst.replace("score > 6", "score > 20"), scans = 2)
      check(includedFirst.replaceFirst("d.y = f.v", "d.y = f.k"), scans = 4)
      check(segments.map(_.replace("LEFT SEMI", "LEFT ANTI"))
        .mkString(" UNION ALL ") + " ORDER BY tag, v", scans = 2)
      // Empty global branches still emit a count of zero and a null sum.
      // The anti branch also sees null probes and keys absent from the lookup.
      val lookupTotals = includedFirst.replace("f.v, count(*) n", "count(*) n, sum(f.k) s")
        .replace("GROUP BY f.v", "").replace("ORDER BY tag, v", "ORDER BY tag")
      check(lookupTotals, scans = 2)
      check(lookupTotals.replaceFirst("d.y = f.v", "d.y <=> f.v"), scans = 2)
      check(lookupTotals.replace("score < 5", "score < 0"), scans = 2)
      check(lookupTotals.replaceFirst("d.y = f.v", "d.y = f.k"), scans = 4)
      // Several dimension rows can match a single pair. Apply both filters
      // to the same joined row before testing membership, even for anti joins.
      val joinedPairs = includedFirst.replace("FROM pairs WHERE",
        "FROM pairs JOIN other ON x = flag WHERE")
        .replace("score < 5", "score < 5 AND k < 3")
        .replace("score > 6", "score > 6 AND k > 4")
      check(joinedPairs, scans = 3)
      check(joinedPairs.replace("f.v, count(*) n", "count(*) n, sum(f.k) s")
        .replace("GROUP BY f.v", "").replace("ORDER BY tag, v", "ORDER BY tag"), scans = 3)
      check(joinedPairs.replaceFirst("x = flag", "y = flag"), scans = 6)
      check(joinedPairs.replace("x = flag", "x > flag"), scans = 6)
      // Different duplicates of a pair can pass the nested membership
      // test and the score filter. Only a single row passing both qualifies.
      def nestedPair(id: Int, outer: String, inner: String, lookup: String, pred: String): String =
        s"""SELECT $id tag, f.v, count(*) n FROM fact f LEFT $outer JOIN
          |(SELECT x, y FROM pairs p LEFT $inner JOIN
          | (SELECT score FROM pairs WHERE $lookup) e ON p.score = e.score
          | WHERE $pred) d ON f.k = d.x AND d.y <=> f.v GROUP BY f.v""".stripMargin
      val nestedPairs = nestedPair(1, "SEMI", "SEMI", "x = 3", "score < 5") + " UNION ALL " +
        nestedPair(2, "ANTI", "ANTI", "x = 1", "score > 6") + " ORDER BY tag, v"
      check(nestedPairs, scans = 3)
      check(nestedPairs.replace("x = 3", "x = 1 AND score = 8"), scans = 3)
      check(nestedPairs.replace("f.v, count(*) n", "count(*) n, sum(f.k) s")
        .replace("GROUP BY f.v", "").replace("ORDER BY tag, v", "ORDER BY tag"), scans = 3)
      check(nestedPairs.replaceFirst("p.score = e.score", "p.score <=> e.score"), scans = 3)
      check(nestedPairs.replaceFirst("p.score = e.score", "p.score > e.score"), scans = 6)
      val positive = "SELECT count(*) n FROM fact f LEFT SEMI JOIN " +
        "(SELECT flag FROM other WHERE k < 1) d ON f.v = d.flag"
      val negative = positive.replace("LEFT SEMI", "LEFT ANTI").replace("k < 1", "k > 4")
      check(s"SELECT ($positive), ($negative)", scans = 2)
      check(s"SELECT a.n, b.n FROM ($positive) a CROSS JOIN ($negative) b", scans = 2)
      // Membership filters must not remove unmatched or null keys from
      // unrestricted totals, even when the lookup has duplicate build keys.
      val allCount = "SELECT count(*) n FROM fact"
      check(s"SELECT * FROM ($allCount) a CROSS JOIN ($positive) b", scans = 2)
      check(s"SELECT * FROM ($negative) a CROSS JOIN ($allCount) b", scans = 2)
      val allGroups = "SELECT v, count(*) n FROM fact GROUP BY v"
      val absent = segments(1).replace("LEFT SEMI", "LEFT ANTI")
      check(s"""SELECT * FROM ($allGroups) a
        |LEFT JOIN (${segments.head}) b ON a.v = b.v
        |LEFT JOIN ($absent) c ON a.v <=> c.v ORDER BY a.v""".stripMargin, scans = 2)
      check(s"SELECT * FROM (SELECT count(*) FROM other) a CROSS JOIN ($positive) b",
        scans = 3)
      // Both summaries require the final membership test. Only the
      // segment also checks the pairs table, which contains duplicate keys.
      val commonTotals = "SELECT f.v, count(*) n FROM fact f " +
        "LEFT SEMI JOIN other o ON f.v = o.flag GROUP BY f.v"
      val filteredTotals = commonTotals.replace("LEFT SEMI JOIN other",
        "LEFT SEMI JOIN pairs p ON f.k = p.x LEFT SEMI JOIN other")
      check(s"""SELECT * FROM ($commonTotals) a LEFT JOIN ($filteredTotals) b
        |ON a.v = b.v ORDER BY a.v""".stripMargin, scans = 3)
      val excludedSegment = filteredTotals.replaceFirst("SEMI", "ANTI")
      check(s"""SELECT * FROM ($excludedSegment) a LEFT JOIN ($commonTotals) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 3)
      // Unrestricted groups must survive both optional lookups. Exercise
      // missing, duplicate and null keys with the bare probe in either position.
      check(s"""SELECT * FROM ($allGroups) a LEFT JOIN ($filteredTotals) b
        |ON a.v = b.v LEFT JOIN ($excludedSegment) c ON a.v <=> c.v
        |ORDER BY a.v""".stripMargin, scans = 3)
      check(s"""SELECT * FROM ($excludedSegment) a LEFT JOIN ($allGroups) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 3)
      check(s"""SELECT * FROM (SELECT flag v, count(*) n FROM other GROUP BY flag) a
        |LEFT JOIN ($filteredTotals) b ON a.v = b.v ORDER BY a.v""".stripMargin, scans = 4)
      // A measure filter reads the enclosing inner join. Share the probe only
      // when that join still matches after removing the optional membership test.
      val joined = """SELECT f.v, sum(f.price) FILTER (WHERE o.flag > 0) -
        |sum(f.price) FILTER (WHERE f.k < 8) s FROM fact f
        |JOIN other o ON f.v = o.k GROUP BY f.v""".stripMargin
      val subset = joined.replace("JOIN other", "LEFT ANTI JOIN pairs p ON f.k = p.x JOIN other")
      check(s"""SELECT * FROM ($joined) a LEFT JOIN ($subset) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 3)
      val fromRight = joined.replace("fact f\nJOIN other o", "other o JOIN fact f")
      val rightSubset = fromRight.replace("fact f",
        "(SELECT * FROM fact t LEFT SEMI JOIN pairs p ON t.k = p.x) f")
      check(s"""SELECT * FROM ($rightSubset) a LEFT JOIN ($fromRight) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 3)
      // A duplicate inner match contributes only if the membership tests
      // on both sides agree on the branch. Include a branch with neither test.
      val both = """SELECT f.v, count(*) n, sum(o.k) s FROM fact f
        |LEFT ANTI JOIN pairs p ON f.k = p.x
        |JOIN (SELECT * FROM other d LEFT SEMI JOIN pairs q ON d.k = q.x) o
        |ON f.v = o.flag GROUP BY f.v""".stripMargin
      val opposite = both.replace("ANTI", "SEMI").replace("d LEFT SEMI", "d LEFT ANTI")
      val neither = "SELECT f.v, count(*) n FROM fact f JOIN other o ON f.v = o.flag GROUP BY f.v"
      val reports = s"""SELECT * FROM ($neither) a LEFT JOIN ($both) b ON a.v = b.v
        |LEFT JOIN ($opposite) c ON a.v <=> c.v ORDER BY a.v""".stripMargin
      check(reports, scans = 4)
      check(reports.replace("f.v = o.flag", "f.v = o.k"), scans = 4)
      check(s"""SELECT * FROM ($both) a LEFT JOIN ($opposite) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin.replaceFirst("f.v = o.flag", "f.v = o.k"),
        scans = 8)
      val changedKey = subset.replace("f.v = o.k", "f.k = o.k")
      check(s"""SELECT * FROM ($joined) a LEFT JOIN ($changedKey) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin, scans = 5)
      val otherKey = commonTotals.replace("o.flag", "o.k")
      check(s"""SELECT * FROM ($otherKey) a LEFT JOIN ($filteredTotals) b
        |ON a.v = b.v ORDER BY a.v""".stripMargin, scans = 5)
      // Each probe must pass both tests in the same branch. A match from
      // another branch cannot supply a missing key, even with duplicate pairs.
      val chained = paired(1, "score < 5").replace("GROUP BY",
        "LEFT SEMI JOIN (SELECT flag FROM other WHERE k < 3) e ON f.v = e.flag GROUP BY") +
        " UNION ALL " + paired(2, "score > 6").replace("LEFT SEMI", "LEFT ANTI")
          .replace("GROUP BY",
            "LEFT ANTI JOIN (SELECT flag FROM other WHERE k > 4) e ON f.v = e.flag GROUP BY") +
        " ORDER BY tag, v"
      check(chained, scans = 3)
      check(chained.replace("d.y = f.v", "d.y <=> f.v")
        .replace("f.v = e.flag", "f.v <=> e.flag"), scans = 3)
      check(chained.replace("f.v, count(*) n", "count(*) n, sum(f.k) s")
        .replace("GROUP BY f.v", "").replace("ORDER BY tag, v", "ORDER BY tag"), scans = 3)
      check(chained.replaceFirst("f.v = e.flag", "f.k = e.flag"), scans = 6)
      check(chained.replaceFirst("d.y = f.v", "d.y = f.k"), scans = 6)
      // Each matching pair contributes independently. A null bound rejects
      // the pair and a strict comparison excludes the equality boundary.
      val bounded = """SELECT f.k, count(*) n, sum(d.k) s FROM fact f
        |JOIN fact d ON f.v = d.v AND f.v <= d.k AND d.k < f.k
        |GROUP BY f.k""".stripMargin
      val atOrAfter = bounded.replace("f.v <= d.k AND d.k < f.k", "d.k >= f.k")
      val intervals = s"""SELECT * FROM ($atOrAfter) a LEFT JOIN ($bounded) b
        |ON a.k = b.k ORDER BY a.k""".stripMargin
      check(intervals, scans = 2)
      check(intervals.replace("JOIN fact d", "LEFT JOIN fact d"), scans = 4)
      check(intervals.replaceFirst("f.v = d.v", "f.k = d.k"), scans = 4)
      check(intervals.replace("f.v = d.v", "f.k = d.v"), scans = 2)
      // A null endpoint denotes an open interval. Both alternatives can
      // also be true for a single matching pair of duplicate keys.
      def period(condition: String): String =
        s"""SELECT f.k, count(*) n, sum(d.score) s FROM fact f
          |JOIN pairs d ON f.v = d.x AND ($condition) GROUP BY f.k""".stripMargin
      val open = period("d.y IS NULL OR d.y <= f.k")
      val overlap = period("d.y < f.k OR f.k > 10")
      val openIntervals = s"""SELECT * FROM ($open) a LEFT JOIN ($overlap) b
        |ON a.k = b.k ORDER BY a.k""".stripMargin
      check(openIntervals, scans = 2)
      check(openIntervals.replace("JOIN pairs d", "LEFT JOIN pairs d"), scans = 4)
      check(openIntervals.replaceFirst("f.v = d.x", "f.k = d.x"), scans = 4)
      check(openIntervals.replace("d.y <= f.k", "d.y + 1 <= f.k"), scans = 4)
      // Three dimension rows have a null key. Count each matching pair,
      // including duplicates, before joining the summaries on the null group.
      val nullable = """SELECT f.v, count(*) n, sum(d.score) s FROM fact f
        |JOIN pairs d ON f.v <=> d.y WHERE f.k < 50 GROUP BY f.v""".stripMargin
      val lateNullable = nullable.replace("f.k < 50", "f.k >= 30")
      val comparisons = s"""SELECT * FROM ($nullable) a LEFT JOIN ($lateNullable) b
        |ON a.v <=> b.v ORDER BY a.v""".stripMargin
      check(comparisons, scans = 2)
      check(comparisons.replace("a.v <=> b.v", "a.v = b.v"), scans = 2)
      check(comparisons.replaceFirst("f.v <=> d.y", "f.v = d.y"), scans = 4)
      check(s"$nullable UNION ALL $lateNullable ORDER BY v, n, s", scans = 2)
      val dimensionMasks =
        """SELECT * FROM
          |(SELECT count(*) n FROM fact f JOIN other d ON f.v = d.k WHERE d.flag = 0)
          |CROSS JOIN
          |(SELECT count(*) m FROM fact f JOIN other d ON f.v = d.k WHERE d.flag = 1)
          |""".stripMargin
      check(dimensionMasks, scans = 2)
      val optimized = spark.sql(dimensionMasks).queryExecution.optimizedPlan
      assert(optimized.exists {
        case j: Join => j.right.output.count(_.name.startsWith("_branch_filter_")) == 2
        case _ => false
      }, optimized)
      // Interleaved scalar groups retain their original column order. Leave
      // the unsupported expression on its own scan even with the same input.
      check("""SELECT (SELECT count(*) FROM fact WHERE k < 5),
        |(SELECT sum(flag) FROM other WHERE k < 3),
        |(SELECT sum(v + 2) FROM fact WHERE k > 30),
        |(SELECT max(v) FROM fact WHERE k > 10),
        |(SELECT count(*) FROM other WHERE k > 12)""".stripMargin, scans = 3)
      val mixed = spark.sql("SELECT (SELECT count(*) FROM fact WHERE k < 5), " +
        "(SELECT count(*) FROM other WHERE k > 1)").queryExecution.optimizedPlan
      assert(mixed.collectWithSubqueries { case r: LogicalRelation => r }.size == 2)
    } finally {
      spark.stop()
      Utils.deleteRecursively(dir.toFile)
    }
  }
}
