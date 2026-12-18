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

import scala.util.Using

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.execution.exchange.BroadcastKeyDomain
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.types.LongType

class BroadcastKeyDomainSuite extends AnyFunSuite {
  private def domain(values: Seq[Long]): BroadcastKeyDomain = {
    Using.resource(new OnHeapColumnVector(values.size + 1, LongType)) { col =>
      col.putNull(0)
      values.zipWithIndex.foreach { case (v, i) => col.putLong(i + 1, v) }
      BroadcastKeyDomain(col, values.size + 1)
    }
  }

  test("broadcast domains fuse direct key bounds but leave fallible checks separate") {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.canFuseWithDomain
    import org.apache.spark.sql.types.StringType

    val k = AttributeReference("k", LongType)()
    val text = AttributeReference("text", StringType)()
    val lower = GreaterThanOrEqual(k, Literal(Long.MinValue))
    val upper = LessThanOrEqual(k, Literal(42L))
    val checks = And(And(IsNotNull(k), lower), And(upper, IsNotNull(text)))
    assert(canFuseWithDomain(checks))
    assert(!canFuseWithDomain(Or(lower, upper)))
    assert(!canFuseWithDomain(LessThanOrEqual(text, Literal("z"))))
    val cast = Cast(text, LongType, evalMode = EvalMode.ANSI)
    assert(!canFuseWithDomain(And(checks, LessThanOrEqual(cast, Literal(42L)))))
    assert(!canFuseWithDomain(IsNotNull(cast)))
  }

  test("fuse strict and decimal scan bounds only on matching input types") {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.canFuseWithDomain
    import org.apache.spark.sql.types.{Decimal, DecimalType}

    val key = AttributeReference("key", LongType)()
    val price = AttributeReference("price", DecimalType(7, 2))()
    val bound = Literal.create(Decimal("10.00"), price.dataType)
    assert(canFuseWithDomain(And(LessThan(key, Literal(5L)), GreaterThan(price, bound))))
    assert(canFuseWithDomain(LessThanOrEqual(price, bound)))
    assert(!canFuseWithDomain(GreaterThan(price, Literal(Decimal("1.0")))))
    assert(!canFuseWithDomain(GreaterThan(Add(price, bound), bound)))
  }

  test("compact independent overlapping decimal and floating point scan ranges") {
    import org.apache.spark.sql.catalyst.expressions._
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.compactNumericRanges
    import org.apache.spark.sql.types.{Decimal, DecimalType, DoubleType}

    val amount = AttributeReference("amount", DecimalType(30, 2))()
    val price = AttributeReference("price", DoubleType)()
    def interval(key: Attribute, low: Literal, high: Literal): Expression =
      And(GreaterThanOrEqual(key, low), LessThanOrEqual(key, high))
    def money(cents: Int): Literal =
      Literal.create(Decimal(BigDecimal("10000000000000000000.00") +
        BigDecimal(cents, 2)), amount.dataType)
    def sales(l: Int, h: Int): Expression = interval(amount, money(l), money(h))
    def range(l: Double, h: Double): Expression = interval(price, Literal(l), Literal(h))

    val decimal = Or(sales(3, 8), Or(sales(1, 3), sales(2, 4)))
    val floating = Or(Or(range(0.0, 2.0), range(-1.0, -0.0)), range(2.0, 4.0))
    val extra = IsNotNull(price)
    assert(compactNumericRanges(And(extra, And(decimal, floating))) ==
      And(extra, And(sales(1, 8), range(-1.0, 4.0))))
    val tail = Or(sales(2, 3), sales(3, 6))
    Seq(sales(7, 8), sales(5, 4), range(1, 2), And(extra, sales(1, 2)),
        interval(amount, Literal.create(null, amount.dataType), money(3))).foreach { branch =>
      val original = Or(branch, tail)
      assert(compactNumericRanges(original) eq original)
    }
    val gap = Or(range(0, 1), Or(range(1, 2), range(Math.nextUp(2.0), 3)))
    assert(compactNumericRanges(gap) eq gap)
  }

  test("small broadcast tasks account for opening additional files without overflow") {
    import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils.fitsBroadcastTask

    val mib = 1024L * 1024L
    assert(fitsBroadcastTask(32 * mib - 1, 4 * mib, 1))
    assert(fitsBroadcastTask(4 * mib, 4 * mib, 7))
    assert(!fitsBroadcastTask(4 * mib, 4 * mib, 8))
    assert(!fitsBroadcastTask(1, Long.MaxValue, 3))
    assert(!fitsBroadcastTask(32 * mib, 1, fail("unexpected file listing")))
    assert(!fitsBroadcastTask(0, 1, fail("unexpected file listing")))
    assert(fitsBroadcastTask(1, 0, fail("unexpected file listing")))
  }

  test("nulls, duplicates and exact sets never imply uniqueness") {
    assert(domain(Nil).nonNullCount == 0)
    val small = domain(Seq(4, 1, 4))
    assert(small.exactSmallValues.contains(Seq(1, 4)))
    assert(!small.isDenseRange && small.nonNullCount == 3)
    val dense = domain(Seq(2, 3, 3, 4))
    assert(dense.isDenseRange && dense.nonNullCount == 4)
    assert(domain(0L until 32L).exactSmallValues.isDefined)
    assert(domain(0L until 33L).exactSmallValues.isEmpty)
  }

  test("only complete runs prove exact broadcast membership and uniqueness") {
    val keys = (0L until 64) ++ (1000L until 1064)
    val exact = domain(keys.reverse)
    assert(exact.unique && exact.runs == Seq((0L, 63L), (1000L, 1063L)))
    assert(!domain(keys :+ 42L).unique)

    // A scan range may cover keys missing from the build even when every key is unique.
    val fragmented = domain(keys.filterNot(_ % 10 == 1))
    val large = domain((0L until 4096) :+ 100000L)
    Seq(fragmented, large).foreach { d =>
      assert(d.scanRanges.nonEmpty && d.runs.isEmpty && !d.unique)
      assert(d.exactSmallValues.isEmpty)
    }
  }

  test("fragmented domains keep large gaps within the scan predicate budget") {
    val keys = (0L until 16).flatMap(i => (0L until 10).map(i * 1000 + _)) :+ 100000L
    val ranges = domain(keys).scanRanges
    assert(ranges.nonEmpty && ranges.size <= 8)
    assert(keys.forall(k => ranges.exists { case (l, h) => l <= k && k <= h }))
    assert(!ranges.exists { case (l, h) => l <= 50000 && h >= 50000 })
    assert(domain(0L until 1000L by 2).scanRanges.isEmpty)
  }

  test("outliers do not widen the edge clusters to a whole prefix") {
    val keys = (0L until 10000L) :+ (1L << 40)
    val positive = domain(keys).scanRanges
    assert(positive.head == (0L, 9999L))
    assert(positive.last == (keys.last, keys.last))
    val negative = domain(keys.map(v => -v - 1)).scanRanges
    assert(negative.head == (-keys.last - 1, -keys.last - 1))
    assert(negative.last == (-10000L, -1L))
  }

  test("interior clusters retain tight bounds with outliers on both sides") {
    val outlier = 1L << 40
    Seq(100L, 10000L).foreach { size =>
      val keys = Seq(-outlier, outlier) ++ (-size until size)
      val ranges = domain(keys).scanRanges
      assert(keys.forall(k => ranges.exists { case (lo, hi) => lo <= k && k <= hi }))
      assert(ranges.contains((-size, size - 1)))
    }
  }

  test("isolated extremes leave enough Bloom resolution to prune interior gaps") {
    val extremes = Seq(Long.MinValue, Long.MaxValue)
    Seq(100L, 5000L).foreach { n =>
      val clusters = (0L until n) ++ (100000L until 100000L + n)
      Seq(extremes, extremes.take(1), extremes.drop(1)).foreach { edges =>
        val keys = edges ++ clusters ++ edges
        val ranges = domain(keys).scanRanges
        assert(ranges == domain(keys.reverse).scanRanges)
        assert(ranges.size <= 8)
        assert(keys.forall(k => ranges.exists { case (l, h) => l <= k && k <= h }))
        assert(!ranges.exists { case (l, h) => l <= 50000 && h >= 50000 })
      }
    }
  }

  test("complete domains split interior gaps even with multiple keys at each extreme") {
    val left = Seq(Long.MinValue, Long.MinValue + 1)
    val right = Seq(Long.MaxValue - 1, Long.MaxValue)
    val clusters = (0L until 2046L) ++ (100000L until 102046L)
    val keys = left ++ clusters ++ right
    val expected = Seq((left.head, left.last), (0L, 2045L), (100000L, 102045L),
      (right.head, right.last))
    assert(domain(keys).scanRanges == expected)
    assert(domain(keys.reverse ++ left).scanRanges == expected)
  }

  test("large domains split a shared prefix without losing shuffled keys or signed edges") {
    val edges = Seq(Long.MinValue, Long.MinValue + 1, Long.MaxValue - 1, Long.MaxValue)
    val clusters = (0L until 3000L) ++ (100000L until 103000L)
    Seq(clusters, clusters.map(k => -k - 1)).foreach { values =>
      val keys = edges ++ values ++ values.take(20)
      val ranges = domain(keys).scanRanges
      assert(ranges == domain(new scala.util.Random(42).shuffle(keys)).scanRanges)
      assert(ranges.size <= 8)
      assert(keys.forall(k => ranges.exists { case (l, h) => l <= k && k <= h }))
      assert(!ranges.exists { case (l, h) => l <= 50000 && h >= 50000 })
      assert(!ranges.exists { case (l, h) => l <= -50000 && h >= -50000 })
    }
  }

  test("adjacent occupied prefixes can hide a large gap between build clusters") {
    val far = 1L << 22
    val edges = Seq(-far, -far + 1, far - 1, far)
    // The interior clusters fall in consecutive 16-bit buckets.
    val keys = edges ++ (0L until 3000L) ++ (97000L until 100000L)
    val expected = Seq((-far, -far + 1), (0L, 2999L), (97000L, 99999L), (far - 1, far))
    assert(domain(keys).scanRanges == expected)
    assert(domain(keys.map(k => -k - 1)).scanRanges ==
      expected.reverse.map { case (l, h) => (-h - 1, -l - 1) })
    assert(domain(0L until 10000L by 2).scanRanges.isEmpty)
  }

  test("multiple clusters in each half of a prefix retain their interior gaps") {
    val far = 1L << 40
    val edges = Seq(-far, -far + 1, far - 1, far)
    val starts = Seq(0L, 97000L, 262144L, 360000L)
    val keys = edges ++ starts.flatMap(k => k until k + 3000)
    val expected = Seq((-far, -far + 1)) ++ starts.map(k => (k, k + 2999)) :+ (far - 1, far)
    assert(domain(keys).scanRanges == expected)
    assert(domain(new scala.util.Random(42).shuffle(keys)).scanRanges == expected)
    assert(domain(keys.reverse.map(k => -k - 1)).scanRanges ==
      expected.reverse.map { case (l, h) => (-h - 1, -l - 1) })
  }

  test("clustered keys preserve gaps beyond two levels of prefix splits") {
    val left = Seq(Long.MinValue, Long.MinValue + 1)
    val right = Seq(Long.MaxValue - 1, Long.MaxValue)
    val keys = (97000L until 100000L) ++ left ++ (0L until 3000L) ++ right ++
      Seq(262144L, 1048576L)
    val expected = Seq((left.head, left.last), (0L, 2999L), (97000L, 99999L),
      (262144L, 262144L), (1048576L, 1048576L), (right.head, right.last))
    assert(domain(keys).scanRanges == expected)
    assert(domain(keys.reverse).scanRanges == expected)
    // An overlapping run cannot obscure keys earlier in the enclosing run.
    val overlap = keys ++ Seq(1L, 2L, 3L)
    assert(domain(overlap).scanRanges == expected)
    val extended = domain(keys ++ (2990L until 3100L))
    assert(extended.scanRanges == expected.updated(1, (0L, 3099L)))
    assert(extended.nonNullCount == keys.size + 110 && !extended.isDenseRange)
    // Repeated visits to earlier runs must not exhaust the eight-range budget.
    val repeated = keys ++ Seq.fill(10)(Seq(0L, 99999L, 2999L, 97000L)).flatten
    val revisited = domain(repeated)
    assert(revisited.scanRanges == expected)
    assert(revisited.nonNullCount == repeated.size)
  }

  test("interleaved ascending and descending runs preserve gaps across partitions") {
    val far = 1L << 40
    val edges = Seq(-far, -far + 1, far - 1, far, 262144L, 1048576L)
    val keys = (0L until 3000L).flatMap(i => Seq(i, 99999L - i)) ++ edges
    val expected = Seq((-far, -far + 1), (0L, 2999L), (97000L, 99999L),
      (262144L, 262144L), (1048576L, 1048576L), (far - 1, far))
    assert(domain(keys).scanRanges == expected)
    assert(domain(keys.reverse).scanRanges == expected)
  }

  test("Bloom prefix ranges retain every key across signed boundaries and large sets") {
    Seq((0L until 100L) ++ (10000L until 10100L),
      (-6000L until -3000L) ++ (3000L until 6000L),
      (Long.MinValue until Long.MinValue + 100) ++
        (Long.MaxValue - 100 to Long.MaxValue)).foreach { keys =>
      val d = domain(keys)
      assert(d.exactSmallValues.isEmpty && !d.isDenseRange)
      assert(d.minLong == keys.min && d.maxLong == keys.max)
      assert(d.scanRanges.size >= 2 && d.scanRanges.size <= 8)
      assert(keys.forall(v => d.scanRanges.exists { case (l, h) => l <= v && v <= h }))
      val gap = if (keys.head == 0L) 5000L else 0L
      assert(!d.scanRanges.exists { case (l, h) => l <= gap && gap <= h })
    }
  }
}
