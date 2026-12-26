/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{CudfException, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.mockito.Mockito._
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.aggregate.{CudfAggregate, CudfCount, CudfSum}
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}

class HashAggregateRetrySuite
    extends RmmSparkRetrySuiteBase
        with MockitoSugar {
  private def buildReductionBatch(): SpillableColumnarBatch = {
    val reductionTable = new Table.TestBuilder()
      .column(5L, null.asInstanceOf[java.lang.Long], 3L, 1L)
      .build()
    withResource(reductionTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  private def buildGroupByBatch(): SpillableColumnarBatch = {
    val groupByTable = new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 1, 1)
        .column(1L.asInstanceOf[java.lang.Long], 2L, 3L, 4L)
        .build()
    withResource(groupByTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(IntegerType, LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  test("decimal updates use one sum only with enough headroom and retain checked merges") {
    import java.math.BigInteger

    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.ExprId
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.rapids.GpuGreaterThan
    import org.apache.spark.sql.types.{Decimal, DecimalType}

    val in = DecimalType(28, 2)
    val out = DecimalType(38, 2)
    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", in)()
    val sum = GpuDecimal128Sum(value, out, failOnErrorOverride = true,
      forceWindowSumToNotBeReplaced = false)
    assert(sum.updateAggregates.size == 1)
    assert(sum.mergeAggregates.size == 6)
    assert(sum.copy(dt = DecimalType(37, 2)).updateAggregates.size == 5)
    assert(sum.copy(dt = DecimalType(38, 3)).updateAggregates.size == 5)
    def widened(source: DataType, scale: Int): GpuDecimal128Sum = {
      val target = DecimalType(38, scale)
      sum.copy(child = GpuCast(AttributeReference("source", source)(), target)(), dt = target)
    }
    assert(widened(LongType, 9).updateAggregates.size == 1)
    assert(widened(LongType, 10).updateAggregates.size == 5)
    assert(widened(DecimalType(27, 1), 2).updateAggregates.size == 1)
    assert(widened(in, 3).updateAggregates.size == 5)
    assert(widened(in, 1).updateAggregates.size == 5)
    assert(widened(org.apache.spark.sql.types.DoubleType, 2).updateAggregates.size == 5)
    val castSum = sum.copy(child = GpuCast(value, out)())
    assert(castSum.updateAggregates.size == 1)
    assert(castSum.mergeAggregates.size == 6)
    val avg = GpuDecimal128Average(value, out, failOnError = true)
    assert(avg.updateAggregates.size == 2)
    assert(avg.copy(child = castSum.child).updateAggregates.size == 2)
    assert(avg.copy(dt = DecimalType(37, 2)).updateAggregates.size == 5)
    assert(avg.copy(dt = DecimalType(38, 3)).updateAggregates.size == 5)
    assert(avg.mergeAggregates.size == 6)
    val selected = GpuGreaterThan(key, GpuLiteral(1, IntegerType))
    val zero = GpuLiteral(Decimal(0, 38, 2), out)
    val choice = GpuCaseWhen(Seq((selected, castSum.child)))
    val conditionalSum = sum.copy(child = choice)
    val filled = GpuCoalesce(Seq(GpuIf(selected, castSum.child, zero), zero))
    val conditionalAvg = avg.copy(child = filled)
    assert(conditionalSum.updateAggregates.size == 1)
    assert(conditionalAvg.updateAggregates.size == 2)
    assert(conditionalSum.mergeAggregates.size == 6)
    assert(conditionalAvg.mergeAggregates.size == 6)
    val unsafe = AttributeReference("wide", out)()
    val mixed = GpuCaseWhen(Seq((selected, castSum.child), (selected, unsafe)))
    assert(sum.copy(child = mixed).updateAggregates.size == 5)
    assert(sum.copy(child = GpuIf(selected, castSum.child, unsafe)).updateAggregates.size == 5)
    assert(avg.copy(child = GpuCoalesce(Seq(choice, unsafe))).updateAggregates.size == 5)
    assert(conditionalSum.copy(dt = DecimalType(37, 2)).updateAggregates.size == 5)
    val functions = Seq(sum, castSum, avg, conditionalSum, conditionalAvg)
    val aggs = functions.zipWithIndex.map { case (fn, i) =>
      GpuAggregateExpression(fn, Partial, isDistinct = false, None, ExprId(42 + i))
    }
    val helper = new AggHelper(Seq(key, value), Seq(key), aggs,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)

    val max = BigInteger.TEN.pow(28).subtract(BigInteger.ONE)
    withResource(ColumnVector.fromInts(1, 1, 2, 2, 3, 3)) { keys =>
      withResource(ColumnVector.decimalFromBigInt(-2, max, max, null, null,
          max.negate(), null)) { values =>
        withResource(new Table(keys, values)) { table =>
          val batch = GpuColumnVector.from(table, Array[DataType](IntegerType, in))
          val partial = GpuAggregateIterator.computeAggregateAndClose(metrics, batch, helper)
          withResource(partial) { result =>
            withResource(result.getColumnarBatch()) { cb =>
              assert(cb.numRows() == 3)
              withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                val expected = Map(1 -> max.shiftLeft(1), 2 -> BigInteger.ZERO, 3 -> max.negate())
                for (i <- 0 until cb.numRows()) {
                  val group = cols(0).getInt(i)
                  assert(cols(1).getBigDecimal(i).unscaledValue == expected(group))
                  assert(cols(2).getBoolean(i) == (group == 2))
                  assert(cols(3).getBigDecimal(i) == cols(1).getBigDecimal(i))
                  assert(cols(4).getBoolean(i) == cols(2).getBoolean(i))
                  assert(cols(5).getBigDecimal(i) == cols(1).getBigDecimal(i))
                  assert(cols(6).getLong(i) == Map(1 -> 2L, 2 -> 0L, 3 -> 1L)(group))
                  val subtotal = if (group == 3) max.negate() else BigInteger.ZERO
                  assert(cols(7).getBigDecimal(i).unscaledValue == subtotal)
                  assert(cols(8).getBoolean(i) == (group != 3))
                  assert(cols(9).getBigDecimal(i).unscaledValue == subtotal)
                  assert(cols(10).getLong(i) == 2L)
                }
              }
            }
          }
        }
      }
    }
  }

  test("decimal aggregates preserve empty groups and zero defaults") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.{GpuAdd, GpuDecimalDivide, GpuGreaterThan, GpuSubtract}
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuBasicMax, GpuBasicMin, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.{Decimal, DecimalType}

    val key = AttributeReference("k", IntegerType)()
    val price = AttributeReference("price", DecimalType(8, 2))()
    val wide = DecimalType(12, 2)
    val out = DecimalType(24, 2)
    val zero = GpuLiteral(Decimal(0, wide.precision, wide.scale), wide)
    val filled = GpuCoalesce(Seq(GpuCast(price, wide)(), zero))
    def sum(e: Expression) = GpuDecimal128Sum(e, out, failOnErrorOverride = true,
      forceWindowSumToNotBeReplaced = false)
    def add(a: Expression, b: Expression) = GpuAdd(a, b, failOnError = true)()
    val twice = add(price, price)
    val four = add(twice, twice)
    // Four 8-digit addends fit in 18 digits for Int.MaxValue rows, five may not.
    assert(sum(four).updateAggregates.head.dataType == LongType)
    assert(sum(add(four, price)).updateAggregates.head.dataType == out)
    val rescaled = sum(GpuCast(price, DecimalType(12, 3))()).copy(dt = DecimalType(24, 3))
    assert(rescaled.updateAggregates.head.dataType == rescaled.dt)
    val diff = GpuSubtract(filled, twice, failOnError = true)()
    val positive = GpuGreaterThan(price, GpuLiteral(Decimal(0, 8, 2), price.dataType))
    val selected = GpuCaseWhen(Seq((positive, four)))
    val defaulted = GpuIf(positive, GpuCast(four, wide)(), zero)
    val cancelled = GpuSubtract(twice, twice, failOnError = true)()
    // The bound is the larger of the two branch bounds, not their sum.
    val choice = GpuIf(positive, four, cancelled)
    val unknown = AttributeReference("unknown", wide)()
    assert(sum(GpuIf(positive, filled, unknown)).updateAggregates.head.dataType == out)
    val quotientType = DecimalType(12, 6)
    def divide(n: Int) = GpuDecimalDivide(price,
      GpuLiteral(Decimal(n, 1, 0), DecimalType(1, 0)), quotientType,
      failOnError = true, failOnDivideByZero = true)
    val scaledOut = DecimalType(22, 6)
    def dividedSum(e: Expression) = sum(e).copy(dt = scaledOut)
    // Division by 3 rounds, zero must still throw, and multiplying an eight-digit
    // numerator by 5 (for halves) can exceed the batch budget.
    Seq(3, 0, 2).foreach { n =>
      assert(dividedSum(divide(n)).updateAggregates.head.dataType == scaledOut)
    }
    val fifth = divide(5)
    val negative = GpuCaseWhen(Seq((positive, divide(-5))))
    val wider = DecimalType(16, 6)
    val orZero = GpuIf(positive, GpuCast(fifth, wider)(), GpuLiteral(Decimal(0, 16, 6), wider))
    val reduced = GpuCast(fifth, DecimalType(10, 6))()
    assert(dividedSum(reduced).updateAggregates.head.dataType == scaledOut)
    val highScale = DecimalType(38, 18)
    def widen(e: Expression) = GpuCast(e, highScale)()
    val fallback = GpuIf(positive, GpuLiteral(Decimal(0, 8, 2), price.dataType), price)
    val picked = GpuCaseWhen(Seq((positive, widen(price))), Some(widen(fallback)))
    def castSum(other: Expression, target: DecimalType = highScale) =
      sum(GpuIf(positive, GpuCast(price, target)(), GpuCast(other, target)())).copy(dt = target)
    assert(castSum(fallback).updateAggregates.head.dataType == LongType)
    val different = AttributeReference("other", DecimalType(8, 3))()
    assert(castSum(different).updateAggregates.head.dataType == highScale)
    Seq(DecimalType(30, 1), DecimalType(23, 18)).foreach { target =>
      assert(castSum(price, target).updateAggregates.size == 5)
    }
    val large = AttributeReference("large", DecimalType(9, 2))()
    val tooLarge = GpuIf(positive, widen(large), widen(large))
    assert(sum(tooLarge).copy(dt = highScale).updateAggregates.head.dataType == highScale)
    // Both predicates match positive rows. The second value would give zero
    // for those rows, so this also checks first-match order and omitted ELSE.
    val branches = Seq((positive, widen(price)), (GpuIsNotNull(price), widen(fallback)))
    val multi = GpuCaseWhen(branches)
    val withDefault = multi.copy(elseValue = Some(widen(GpuLiteral(Decimal(0, 8, 2),
      price.dataType))))
    val mixed = multi.copy(elseValue = Some(widen(different)))
    val unchecked = multi.copy(branches = branches :+ (positive, widen(large)))
    val wideZero = GpuLiteral(Decimal(0, 38, 18), highScale)
    val first = GpuIf(positive, price, GpuLiteral(null, price.dataType))
    val coalesced = GpuCoalesce(Seq(widen(first), widen(fallback)))
    val orDefault = GpuCoalesce(coalesced.children :+ wideZero)
    val orNull = GpuIf(positive, widen(price), GpuLiteral(null, highScale))
    val caseZero = multi.copy(elseValue = Some(wideZero))
    val nonzero = GpuLiteral(Decimal(1, 38, 18), highScale)
    Seq(mixed, unchecked, GpuCoalesce(Seq(widen(price), widen(different)))).foreach { e =>
      assert(sum(e).copy(dt = highScale).updateAggregates.head.dataType == highScale)
    }
    // A nonzero literal also prevents the direct decimal update.
    Seq(GpuCoalesce(Seq(widen(price), nonzero)), multi.copy(elseValue = Some(nonzero))).foreach {
      e => assert(sum(e).copy(dt = highScale).updateAggregates.size == 5)
    }
    val expressions = Seq(four, filled, diff, selected, defaulted, choice,
      fifth, negative, orZero, picked, multi, withDefault, coalesced, orDefault, orNull, caseZero)
    val aggs = expressions.zipWithIndex.map { case (e, i) =>
      val fn = e.dataType match {
        case `highScale` => sum(e).copy(dt = highScale)
        case `quotientType` => dividedSum(e)
        case `wider` => sum(e).copy(dt = DecimalType(26, 6))
        case _ => sum(e)
      }
      assert(fn.updateAggregates.head.dataType == LongType)
      assert(fn.mergeAggregates.size == 6)
      GpuAggregateExpression(fn, Partial, isDistinct = false, None, ExprId(42 + i))
    }
    def average(e: Expression) = GpuDecimal128Average(e, highScale, failOnError = true)
    assert(average(mixed).updateAggregates.head.dataType == highScale)
    assert(average(tooLarge).updateAggregates.head.dataType == highScale)
    assert(average(GpuCoalesce(Seq(widen(price), nonzero))).updateAggregates.size == 5)
    val averages = Seq(
      (average(multi), None),
      (average(orDefault), None),
      (average(orDefault), Some(positive)),
      (GpuDecimal128Average(fifth, scaledOut, failOnError = true), None))
    val avgAggs = averages.zipWithIndex.map { case ((fn, filter), i) =>
      assert(fn.updateAggregates.head.dataType == LongType)
      assert(fn.updateAggregates.last.isInstanceOf[CudfCount])
      assert(fn.mergeAggregates.size == 6)
      GpuAggregateExpression(fn, Partial, isDistinct = false, filter, ExprId(42 + aggs.size + i))
    }
    val cast = GpuCast(price, highScale, ansiMode = true)()
    val min = GpuBasicMin(cast)
    val maxPrice = GpuBasicMax(cast)
    // Scale loss or a smaller integral range can change nulls or raise an ANSI error.
    Seq(DecimalType(30, 1), DecimalType(23, 18)).foreach { target =>
      val unsafe = GpuCast(price, target, ansiMode = true)()
      assert(GpuBasicMin(unsafe).inputProjection == Seq(unsafe))
      assert(GpuBasicMax(unsafe).inputProjection == Seq(unsafe))
    }
    val extrema = Seq(min, maxPrice).zipWithIndex.map { case (fn, i) =>
      assert(fn.inputProjection == Seq(price))
      assert(fn.updateAggregates.head.dataType == price.dataType)
      assert(fn.postUpdate.head.dataType == highScale)
      assert(fn.mergeAggregates.head.dataType == highScale)
      assert(fn.windowInputProjection == Seq(cast))
      assert(fn.scanInputProjection(true) == Seq(cast))
      assert(fn.groupByScanInputProjection(true) == Seq(cast))
      GpuAggregateExpression(fn, Partial, isDistinct = false, if (i == 0) None else Some(positive),
        ExprId(42 + aggs.size + avgAggs.size + i))
    }
    val helper = new AggHelper(Seq(key, price), Seq(key), aggs ++ avgAggs ++ extrema,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val max = 99999999
    withResource(ColumnVector.fromInts(1, 1, 2, 2, 3, 3)) { keys =>
      withResource(ColumnVector.decimalFromBoxedInts(-2, max, max, null, null, -max, null)) {
        values =>
          withResource(new Table(keys, values)) { table =>
            val batch = GpuColumnVector.from(table, Array[DataType](IntegerType, price.dataType))
            withResource(GpuAggregateIterator.computeAggregateAndClose(metrics, batch, helper)) {
              result =>
                withResource(result.getColumnarBatch()) { cb =>
                  assert(cb.numRows() == 3)
                  withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                    for (i <- 0 until cb.numRows()) {
                      val group = cols(0).getInt(i)
                      val total = Map(1 -> 2L * max, 2 -> 0L, 3 -> -max.toLong)(group)
                      def value(j: Int) = cols(j).getBigDecimal(i).unscaledValue.longValueExact()
                      assert(value(1) == 4 * total && cols(2).getBoolean(i) == (group == 2))
                      assert(value(3) == total && !cols(4).getBoolean(i))
                      assert(value(5) == -total && cols(6).getBoolean(i) == (group == 2))
                      val selectedSum = if (group == 1) 4 * total else 0L
                      assert(value(7) == selectedSum && cols(8).getBoolean(i) == (group != 1))
                      assert(value(9) == selectedSum && !cols(10).getBoolean(i))
                      assert(value(11) == selectedSum && cols(12).getBoolean(i) == (group == 2))
                      val positiveTotal = if (group == 1) total else 0L
                      assert(value(13) == total * 2000 && cols(14).getBoolean(i) == (group == 2))
                      assert(value(15) == -positiveTotal * 2000 &&
                        cols(16).getBoolean(i) == (group != 1))
                      assert(value(17) == positiveTotal * 2000 && !cols(18).getBoolean(i))
                      val expected = BigInt(total) * BigInt(10).pow(16)
                      assert(cols(19).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(cols(20).getBoolean(i) == (group == 2))
                      assert(cols(21).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(cols(22).getBoolean(i) == (group == 2))
                      assert(cols(23).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(!cols(24).getBoolean(i))
                      assert(cols(25).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(cols(26).getBoolean(i) == (group == 2))
                      assert(cols(27).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(!cols(28).getBoolean(i))
                      val positiveOnly = BigInt(positiveTotal) * BigInt(10).pow(16)
                      assert(cols(29).getBigDecimal(i).unscaledValue == positiveOnly.bigInteger)
                      assert(cols(30).getBoolean(i) == (group != 1))
                      assert(cols(31).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(!cols(32).getBoolean(i))
                      val count = Map(1 -> 2L, 2 -> 0L, 3 -> 1L)(group)
                      assert(cols(33).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(cols(34).getLong(i) == count)
                      assert(cols(35).getBigDecimal(i).unscaledValue == expected.bigInteger)
                      assert(cols(36).getLong(i) == 2L)
                      assert(cols(37).getBigDecimal(i).unscaledValue == positiveOnly.bigInteger)
                      assert(cols(38).getLong(i) == (if (group == 1) 2L else 0L))
                      assert(value(39) == total * 2000)
                      assert(cols(40).getLong(i) == count)
                      assert(cols(41).isNull(i) == (group == 2))
                      assert(cols(42).isNull(i) == (group != 1))
                      if (group != 2) {
                        val minimum = BigInt(if (group == 1) max else -max) * BigInt(10).pow(16)
                        assert(cols(41).getBigDecimal(i).unscaledValue == minimum.bigInteger)
                        if (group == 1) {
                          assert(cols(42).getBigDecimal(i).unscaledValue == minimum.bigInteger)
                        }
                      }
                    }
                  }
                }
            }
          }
      }
    }
  }

  test("decimal product sums and averages narrow only bounded partials") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.ExprId
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.GpuDecimalMultiply
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuCount, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.DecimalType

    val key = AttributeReference("k", IntegerType)()
    val factor = AttributeReference("n", LongType)()
    val price = AttributeReference("p", DecimalType(7, 2))()
    val cast = GpuCast(factor, DecimalType(20, 0))()
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val n = 65536
    val maxPrice = 9999999
    val limit = 999999999999999999L / maxPrice / n
    val unit = AttributeReference("unit", DecimalType(5, 2))()
    val small = GpuDecimalMultiply(cast, unit, DecimalType(26, 2))
    val subtotal = GpuDecimal128Sum(small, DecimalType(36, 2), failOnErrorOverride = true,
      forceWindowSumToNotBeReplaced = false)
    val first = GpuAggregateExpression(subtotal, Partial, isDistinct = false, None, ExprId(40))
    val count = GpuAggregateExpression(GpuCount(Seq(GpuLiteral(1, IntegerType))),
      Partial, isDistinct = false, None, ExprId(41))
    for (reverse <- Seq(false, true); mixed <- Seq(false, true)) {
      val product = if (reverse) GpuDecimalMultiply(price, cast, DecimalType(28, 2))
        else GpuDecimalMultiply(cast, price, DecimalType(28, 2))
      val sum = GpuDecimal128Sum(product, DecimalType(38, 2), failOnErrorOverride = true,
        forceWindowSumToNotBeReplaced = false)
      val agg = GpuAggregateExpression(sum, Partial, isDistinct = false, None, ExprId(42))
      val avg = GpuAggregateExpression(GpuDecimal128Average(product, sum.dt, failOnError = true),
        Partial, isDistinct = false, None, ExprId(43))
      // Include a count between the two sum buffers and share the stricter bound with AVG.
      val aggs = if (mixed) Seq(first, count, agg, avg) else Seq(agg)
      val helper = new AggHelper(Seq(key, factor, price, unit), Seq(key), aggs,
        forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
      withResource(ColumnVector.fromInts(Array.tabulate(n)(_ % 2): _*)) { keys =>
        withResource(ColumnVector.decimalFromInts(-2, Array.fill(n)(-maxPrice): _*)) { prices =>
          for (x <- Seq(limit, -limit, limit + 1, -limit - 1, Long.MinValue, Long.MaxValue)) {
            val values = Array.tabulate[java.lang.Long](n)(i => if (i % 2 == 0) x else null)
            withResource(ColumnVector.fromBoxedLongs(values: _*)) { factors =>
              val inputTable = withResource(
                  ColumnVector.decimalFromInts(-2, Array.fill(n)(1): _*)) { units =>
                new Table(keys, factors, prices, units)
              }
              withResource(inputTable) { table =>
                def batch = GpuColumnVector.from(table,
                  Array[DataType](IntegerType, LongType, price.dataType, unit.dataType))
                val (selected, input) = helper.prepareProduct(batch)
                withResource(input) { _ =>
                  val narrow = x >= -limit && x <= limit
                  assert((selected ne helper) == narrow)
                  if (narrow) assert(selected.cudfAggregates.head.dataType == LongType)
                }
                val partial = GpuAggFirstPassIterator(Iterator.single(batch), helper, metrics)
                withResource(partial.next()) { result =>
                  withResource(result.getColumnarBatch()) { cb =>
                    assert(cb.numRows() == 2)
                    withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                      for (i <- 0 until cb.numRows()) {
                        val empty = cols(0).getInt(i) == 1
                        val expected = if (empty) BigInt(0) else BigInt(x) * -maxPrice * (n / 2)
                        if (mixed) {
                          val total = if (empty) BigInt(0) else BigInt(x) * (n / 2)
                          assert(cols(1).getBigDecimal(i).unscaledValue == total.bigInteger)
                          assert(cols(2).getBoolean(i) == empty)
                          assert(cols(3).getLong(i) == n / 2)
                        }
                        val pos = if (mixed) 4 else 1
                        assert(cols(pos).getBigDecimal(i).unscaledValue == expected.bigInteger)
                        assert(cols(pos + 1).getBoolean(i) == empty)
                        if (mixed) {
                          assert(cols(6).getBigDecimal(i).unscaledValue == expected.bigInteger)
                          assert(cols(7).getLong(i) == (if (empty) 0L else n / 2L))
                        }
                      }
                    }
                  }
                }
                if (!mixed) {
                  val global = new AggHelper(Seq(key, factor, price, unit), Nil, Seq(avg, agg),
                    forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
                  val (reducer, data) = global.prepareProduct(batch)
                  withResource(data) { _ =>
                    assert((reducer ne global) == (x >= -limit && x <= limit))
                    if (reducer ne global) {
                      assert(reducer.cudfAggregates.last.dataType == LongType)
                    }
                  }
                  val reduced = GpuAggFirstPassIterator(Iterator.single(batch), global, metrics)
                  withResource(reduced.next()) { result =>
                    withResource(result.getColumnarBatch()) { cb =>
                      withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) {
                        cols =>
                          val expected = BigInt(x) * -maxPrice * (n / 2)
                          assert(cols(0).getBigDecimal(0).unscaledValue == expected.bigInteger)
                          assert(cols(1).getLong(0) == n / 2)
                          assert(cols(2).getBigDecimal(0).unscaledValue == expected.bigInteger)
                          assert(!cols(3).getBoolean(0))
                      }
                    }
                  }
                  assert(!reduced.hasNext)
                }
                assert(!partial.hasNext)
              }
            }
          }
        }
      }
    }
  }

  test("independent decimal aggregates check a separate budget for each factor") {
    import ai.rapids.cudf.ColumnVector

    import org.apache.spark.sql.catalyst.expressions.ExprId
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.GpuDecimalMultiply
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.DecimalType

    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", LongType)()
    val price = AttributeReference("price", DecimalType(7, 2))()
    val unit = AttributeReference("unit", DecimalType(5, 2))()
    val total = GpuDecimal128Sum(
      GpuDecimalMultiply(GpuCast(a, DecimalType(20, 0))(), price, DecimalType(28, 2)),
      DecimalType(38, 2), failOnErrorOverride = true, forceWindowSumToNotBeReplaced = false)
    val mean = GpuDecimal128Average(
      GpuDecimalMultiply(unit, GpuCast(b, DecimalType(20, 0))(), DecimalType(26, 2)),
      DecimalType(36, 2), failOnError = true)
    val aggs = Seq(total, mean).zipWithIndex.map { case (fn, i) =>
      GpuAggregateExpression(fn, Partial, isDistinct = false, None, ExprId(i))
    }
    val attrs = Seq(a, b, price, unit)
    val helper = new AggHelper(attrs, Nil, aggs, forceMerge = false,
      new SQLConf(), isSorted = false, Map.empty)
    val n = 65536
    val maxSum = 999999999999999999L
    val x = maxSum / 9999999 / n
    val y = maxSum / 99999 / n
    withResource(ColumnVector.decimalFromInts(-2, Array.fill(n)(9999999): _*)) { prices =>
      withResource(ColumnVector.decimalFromInts(-2, Array.fill(n)(99999): _*)) { units =>
        for ((i, j) <- Seq((x, -y), (x + 1, -y), (x, -y - 1), (0L, Long.MinValue))) {
          withResource(ColumnVector.fromLongs(Array.fill(n)(i): _*)) { first =>
            withResource(ColumnVector.fromLongs(Array.fill(n)(j): _*)) { second =>
              withResource(new Table(first, second, prices, units)) { table =>
                val batch = GpuColumnVector.from(table, attrs.map(_.dataType).toArray)
                val (selected, input) = helper.prepareProduct(batch)
                withResource(input) { _ =>
                  assert((selected ne helper) == (i == x && j == -y))
                }
              }
            }
          }
        }
      }
    }
  }

  test("integer decimal partials check the row cast and the entire sum") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.ExprId
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.{GpuAdd, GpuMultiply, GpuSubtract}
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.DecimalType

    val amount = AttributeReference("amount", LongType)()
    val units = AttributeReference("units", IntegerType)()
    val dt = DecimalType(22, 2)
    val cast = GpuCast(amount, DecimalType(12, 2))()
    val widened = GpuCast(GpuCast(units, LongType)(), cast.dataType)()
    def sum(value: GpuCast, buffer: DecimalType) = GpuAggregateExpression(
      GpuDecimal128Sum(value, buffer, failOnErrorOverride = false,
        forceWindowSumToNotBeReplaced = false), Partial, isDistinct = false, None, ExprId(1))
    val avg = GpuAggregateExpression(GpuDecimal128Average(widened, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(2))
    def helper(aggs: GpuAggregateExpression*) =
      new AggHelper(Seq(amount, units), Nil, aggs.toList, forceMerge = false,
        new SQLConf(), isSorted = false, Map.empty)
    assert(helper(sum(cast, DecimalType(19, 2))).decimalProduct.isEmpty)
    val wide = helper(sum(GpuCast(amount, DecimalType(28, 0))(), DecimalType(38, 0)))
    val global = helper(sum(cast, dt), avg)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val n = 65536
    val rowLimit = 9999999999L
    val net = GpuSubtract(amount, widened.child, failOnError = true)()
    def adjusted(offset: Long) = GpuCast(
      GpuAdd(net, GpuLiteral(offset, LongType), failOnError = true)(), cast.dataType)()
    val computed = helper(sum(adjusted(7L), dt))
    val square = GpuMultiply(amount, amount, failOnError = true)()
    val squared = helper(sum(GpuCast(square, cast.dataType)(), dt))
    // Largest magnitude whose square fits ten digits.
    val squareLimit = 99999L
    val netLimit = (rowLimit - 7) / 2
    assert(helper(sum(adjusted(Long.MinValue), dt)).decimalProduct.isEmpty)
    assert(helper(sum(adjusted(1000000000L), dt)).decimalProduct.isEmpty)
    val batchLimit = 999999999999999999L / n
    val counts = Array.tabulate[java.lang.Integer](n)(i => if (i % 2 == 0) null else -3)
    withResource(ColumnVector.fromBoxedInts(counts: _*)) { ints =>
      for (x <- Seq(squareLimit, -squareLimit, squareLimit + 1, -squareLimit - 1,
          netLimit, -netLimit, netLimit + 1, -netLimit - 1,
          rowLimit, -rowLimit, rowLimit + 1, -rowLimit - 1, batchLimit,
          batchLimit + 1, Long.MinValue)) {
        withResource(ColumnVector.fromLongs(Array.fill(n)(x): _*)) { longs =>
          withResource(new Table(longs, ints)) { table =>
            def batch = GpuColumnVector.from(table, Array[DataType](LongType, IntegerType))
            for ((agg, limit) <- Seq(global -> rowLimit, wide -> batchLimit,
                computed -> netLimit, squared -> squareLimit)) {
              val (selected, input) = agg.prepareProduct(batch)
              withResource(input) { _ =>
                assert((selected ne agg) == (x >= -limit && x <= limit))
              }
            }
            val cases = Seq((computed, netLimit, (x + 3 + 7) * (n / 2)),
              (squared, squareLimit, x * x * n))
            for ((agg, limit, total) <- cases if x >= -limit && x <= limit) {
              val partial = GpuAggFirstPassIterator(Iterator.single(batch), agg, metrics)
              withResource(partial.next()) { result =>
                withResource(result.getColumnarBatch()) { cb =>
                  withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                    val expected = BigInt(total) * 100
                    assert(cols(0).getBigDecimal(0).unscaledValue == expected.bigInteger)
                    assert(!cols(1).getBoolean(0))
                  }
                }
              }
              assert(!partial.hasNext)
            }
            if (x >= -rowLimit && x <= rowLimit) {
              val partial = GpuAggFirstPassIterator(Iterator.single(batch), global, metrics)
              withResource(partial.next()) { result =>
                withResource(result.getColumnarBatch()) { cb =>
                  withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                    assert(cols(0).getBigDecimal(0).unscaledValue == BigInt(x * n * 100).bigInteger)
                    assert(!cols(1).getBoolean(0))
                    assert(cols(2).getBigDecimal(0).unscaledValue == BigInt(-150 * n).bigInteger)
                    assert(cols(3).getLong(0) == n / 2)
                  }
                }
              }
              assert(!partial.hasNext)
            }
          }
        }
      }
    }
  }

  test("decimal product partials defer only exact division and multiplication") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.{ExprId, Expression}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.{GpuDecimalDivide, GpuDecimalMultiply}
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.{Decimal, DecimalType}

    val factor = AttributeReference("factor", LongType)()
    val price = AttributeReference("price", DecimalType(7, 2))()
    val product = GpuDecimalMultiply(GpuCast(factor, DecimalType(20, 0))(), price,
      DecimalType(28, 2))
    val dt = DecimalType(38, 6)
    def divide(n: Int, precision: Int = 32) = GpuDecimalDivide(product,
      GpuLiteral(Decimal(n, 1, 0), DecimalType(1, 0)), DecimalType(precision, 6),
      failOnError = true, failOnDivideByZero = true)
    def sum(value: Expression) = GpuAggregateExpression(
      GpuDecimal128Sum(value, dt, failOnErrorOverride = true,
        forceWindowSumToNotBeReplaced = false), Partial, isDistinct = false, None, ExprId(1))
    def helper(aggs: GpuAggregateExpression*) =
      new AggHelper(Seq(factor, price), Nil, aggs.toList, forceMerge = false,
        new SQLConf(), isSorted = false, Map.empty)
    assert(helper(sum(divide(0))).decimalProduct.isEmpty)
    assert(helper(sum(divide(3))).decimalProduct.isEmpty)
    assert(helper(sum(divide(2, 21))).decimalProduct.isEmpty)
    val avg = GpuAggregateExpression(GpuDecimal128Average(divide(-4), dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(2))
    val rate = GpuLiteral(Decimal(BigDecimal("-0.8125")), DecimalType(4, 4))
    val scaled = GpuDecimalMultiply(product, rate, DecimalType(33, 6))
    val reverse = GpuDecimalMultiply(rate, product, scaled.dataType)
    val scaledAvg = GpuAggregateExpression(GpuDecimal128Average(reverse, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(3))
    assert(helper(sum(scaled)).decimalProduct.isDefined)
    assert(helper(scaledAvg).decimalProduct.isDefined)
    assert(helper(sum(GpuDecimalMultiply(product, rate, DecimalType(31, 6))))
      .decimalProduct.isEmpty)
    val rounded = GpuLiteral(Decimal(BigDecimal("0.81251")), DecimalType(5, 5))
    assert(helper(sum(GpuDecimalMultiply(product, rounded, DecimalType(34, 6))))
      .decimalProduct.isEmpty)
    val global = helper(sum(divide(2)), avg, sum(scaled), scaledAvg)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val n = 65536
    val limit = 999999999999999999L / n / 9999999
    for (x <- Seq(limit, -limit, limit + 1, -limit - 1, 0L)) {
      val prices = Array.tabulate[java.lang.Integer](n) { i =>
        if (x == 0 || i % 2 == 0) null else 9999999
      }
      withResource(ColumnVector.decimalFromBoxedInts(-2, prices: _*)) { amounts =>
        withResource(ColumnVector.fromLongs(Array.fill(n)(x): _*)) { factors =>
          withResource(new Table(factors, amounts)) { table =>
            def batch = GpuColumnVector.from(table, Array[DataType](LongType, price.dataType))
            val (selected, input) = global.prepareProduct(batch)
            withResource(input) { _ =>
              assert((selected ne global) == (math.abs(x) <= limit))
            }
            val partial = GpuAggFirstPassIterator(Iterator.single(batch), global, metrics)
            withResource(partial.next()) { result =>
              withResource(result.getColumnarBatch()) { cb =>
                withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                  val count = if (x == 0) 0 else n / 2
                  val total = BigInt(x) * 9999999 * count * 10000
                  assert(cols(0).getBigDecimal(0).unscaledValue == (total / 2).bigInteger)
                  assert(cols(1).getBoolean(0) == (count == 0))
                  assert(cols(2).getBigDecimal(0).unscaledValue == (total / -4).bigInteger)
                  assert(cols(3).getLong(0) == count)
                  val expected = (total * -8125 / 10000).bigInteger
                  assert(cols(4).getBigDecimal(0).unscaledValue == expected)
                  assert(cols(5).getBoolean(0) == (count == 0))
                  assert(cols(6).getBigDecimal(0).unscaledValue == expected)
                  assert(cols(7).getLong(0) == count)
                }
              }
            }
            assert(!partial.hasNext)
          }
        }
      }
    }
  }

  test("adjusted decimal products reserve space for every addend") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.{GpuAdd, GpuDecimalMultiply, GpuMultiply, GpuSubtract}
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.DecimalType

    val factor = AttributeReference("factor", LongType)()
    val price = AttributeReference("price", DecimalType(7, 2))()
    val amount = AttributeReference("amount", DecimalType(8, 2))()
    val product = GpuDecimalMultiply(GpuCast(factor, DecimalType(20, 0))(), price,
      DecimalType(28, 2))
    val plus = GpuAdd(product, amount, failOnError = true)()
    // Older Spark versions promote both operands before addition.
    assume(plus.dataType == DecimalType(29, 2))
    val dt = DecimalType(38, 2)
    def sum(child: Expression) = GpuAggregateExpression(
      GpuDecimal128Sum(child, dt, failOnErrorOverride = true,
        forceWindowSumToNotBeReplaced = false), Partial, isDistinct = false, None, ExprId(1))
    def helper(aggs: GpuAggregateExpression*) =
      new AggHelper(Seq(factor, price, amount), Nil, aggs.toList, forceMerge = false,
        new SQLConf(), isSorted = false, Map.empty)
    for (other <- Seq(DecimalType(9, 2), DecimalType(8, 1))) {
      val adjusted = GpuAdd(product, GpuCast(amount, other)(), failOnError = true)()
      assert(helper(sum(adjusted)).decimalProduct.isEmpty)
    }
    val second = GpuDecimalMultiply(amount, product.left, DecimalType(29, 2))
    val other = AttributeReference("other", LongType)()
    val independent = GpuDecimalMultiply(amount, GpuCast(other, DecimalType(20, 0))(),
      second.dataType)
    def scaled(value: Expression) =
      GpuDecimalMultiply(amount, GpuCast(value, DecimalType(20, 0))(), second.dataType)
    val doubled = scaled(GpuAdd(factor, factor, failOnError = true)())
    val net = scaled(GpuSubtract(factor, other, failOnError = true)())
    def shifted(n: Long) =
      scaled(GpuAdd(factor, GpuLiteral(n, LongType), failOnError = true)())
    assert(helper(sum(shifted(Long.MinValue))).decimalProduct.isEmpty)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val n = 65536
    val maxPrice = 9999999
    val maxAmount = 99999999
    val maxSum = 999999999999999999L
    val singleLimit = (maxSum - maxAmount.toLong * Int.MaxValue) / maxPrice / n
    val doubleLimit = (maxSum - 2L * maxAmount * Int.MaxValue) / maxPrice / n
    val twice = GpuAdd(plus, amount, failOnError = true)()
    val choice = GpuIf(GpuIsNull(amount), twice,
      GpuSubtract(plus, amount, failOnError = true)())
    assert(helper(sum(choice)).decimalProduct.get._1(0) / n == doubleLimit)
    // Five eight-digit adjustments can exhaust the entire partial sum budget.
    val excessive = (1 to 5).foldLeft[Expression](product) { (value, _) =>
      GpuAdd(value, amount, failOnError = true)()
    }
    assert(helper(sum(excessive)).decimalProduct.isEmpty)
    val pairLimit = maxSum / (maxPrice + maxAmount) / n
    val nested = GpuSubtract(independent, product, failOnError = true)()
    val nestedLimit = maxSum / (maxPrice * 2 + maxAmount) / n
    val squared = scaled(GpuMultiply(factor, factor, failOnError = true)())
    val unsupported = GpuSubtract(second, squared, failOnError = true)()
    assert(helper(sum(GpuAdd(product, unsupported, failOnError = true)())).decimalProduct.isEmpty)
    val computedLimit = maxSum / (maxPrice + 2 * maxAmount) / n
    val shift = shifted(-1)
    val shiftLimit = (maxSum - maxAmount.toLong * Int.MaxValue) / (maxPrice + maxAmount) / n
    val amounts = Array.tabulate[java.lang.Integer](n)(i => if (i % 2 == 0) maxAmount else null)
    withResource(ColumnVector.decimalFromBoxedInts(-2, amounts: _*)) { adjustments =>
      withResource(ColumnVector.decimalFromInts(-2, Array.fill(n)(maxPrice): _*)) { prices =>
        for {
          (base, addend, limit) <- Seq((product, amount, singleLimit),
            (plus, amount, doubleLimit), (product, second, pairLimit),
            (product, independent, pairLimit), (product, nested, nestedLimit),
            (product, doubled, computedLimit), (product, net, computedLimit),
            (product, shift, shiftLimit))
          x <- Seq(limit, -limit, limit + 1, -limit - 1)
          // Exercise either factor outside the budget, and both signs at the boundary.
          (left, right) <- if (addend == independent || addend == nested || addend == net) {
            Seq((x, -limit), (limit, x))
          } else {
            Seq((x, x))
          }
        } {
          val addition = GpuAdd(base, addend, failOnError = true)()
          val difference = GpuSubtract(addend, base, failOnError = true)()
          val avg = GpuAggregateExpression(
            GpuDecimal128Average(difference, dt, failOnError = true),
            Partial, isDistinct = false, None, ExprId(2))
          val attrs = Seq(factor, price, amount, other)
          val global = new AggHelper(attrs, Nil, Seq(sum(addition), avg), forceMerge = false,
            new SQLConf(), isSorted = false, Map.empty)
          val subtotal = left * maxPrice + (if (base == plus) maxAmount else 0)
          val adjustment = addend match {
            case `amount` => maxAmount.toLong
            case `nested` => right * maxAmount - left * maxPrice
            case `doubled` => 2 * left * maxAmount
            case `net` => (left - right) * maxAmount
            case `shift` => (left - 1) * maxAmount
            case _ => right * maxAmount
          }
          withResource(Seq(left, right).safeMap(v =>
              ColumnVector.fromLongs(Array.fill(n)(v): _*))) { factors =>
            withResource(new Table(factors.head, prices, adjustments, factors.last)) { table =>
              def batch = GpuColumnVector.from(table, attrs.map(_.dataType).toArray)
              val (selected, input) = global.prepareProduct(batch)
              withResource(input) { _ =>
                if (math.abs(x) <= limit) {
                  assert(selected ne global)
                  assert(selected.cudfAggregates.map(_.dataType) ==
                    Seq(LongType, LongType, IntegerType))
                } else {
                  assert(selected eq global)
                }
              }
              val partial = GpuAggFirstPassIterator(Iterator.single(batch), global, metrics)
              withResource(partial.next()) { result =>
                withResource(result.getColumnarBatch()) { cb =>
                  withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) {
                    cols =>
                      def total(v: Long) = BigInt(v * (n / 2)).bigInteger
                      assert(cols(0).getBigDecimal(0).unscaledValue ==
                        total(subtotal + adjustment))
                      assert(!cols(1).getBoolean(0))
                      assert(cols(2).getBigDecimal(0).unscaledValue ==
                        total(adjustment - subtotal))
                      assert(cols(3).getLong(0) == n / 2)
                  }
                }
              }
              assert(!partial.hasNext)
            }
          }
        }
      }
    }
  }

  test("bounded conditional products preserve zero and null partials") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.{GpuAdd, GpuDecimalMultiply, GpuNot, GpuSubtract}
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Average, GpuDecimal128Sum}
    import org.apache.spark.sql.types.{BooleanType, Decimal, DecimalType}

    val flag = AttributeReference("flag", BooleanType)()
    val factor = AttributeReference("factor", LongType)()
    val price = AttributeReference("price", DecimalType(7, 2))()
    val product = GpuDecimalMultiply(price, GpuCast(factor, DecimalType(20, 0))(),
      DecimalType(28, 2))
    val dt = DecimalType(38, 2)
    def literal(n: Int) = GpuLiteral(Decimal(n, 28, 2), product.dataType)
    def sum(child: Expression) = GpuAggregateExpression(
      GpuDecimal128Sum(child, dt, failOnErrorOverride = true,
        forceWindowSumToNotBeReplaced = false), Partial, isDistinct = false, None, ExprId(1))
    def helper(aggs: GpuAggregateExpression*) =
      new AggHelper(Seq(flag, factor, price), Seq(flag), aggs.toList,
        forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    assert(helper(sum(GpuIf(flag, product, literal(1)))).decimalProduct.isEmpty)
    val avg = GpuAggregateExpression(GpuDecimal128Average(
      GpuCaseWhen(Seq(flag -> product)), dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(2))
    // A null price must contribute neither to the subtotal nor to the AVG count.
    val nullablePrice = GpuIf(flag, price, GpuLiteral(null, price.dataType))
    val computed = GpuDecimalMultiply(nullablePrice, product.right, product.dataType)
    val computedAvg = GpuAggregateExpression(
      GpuDecimal128Average(computed, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(3))
    val defaulted = GpuCoalesce(Seq(computed, literal(0)))
    assert(helper(sum(GpuCoalesce(Seq(computed, literal(1))))).decimalProduct.isEmpty)
    val defaultedAvg = GpuAggregateExpression(
      GpuDecimal128Average(defaulted, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(5))
    def scaled(value: Expression) = GpuDecimalMultiply(value, price, product.dataType)
    def defaultFactor(n: Int) =
      GpuIf(flag, product.right, GpuLiteral(Decimal(n, 20, 0), product.right.dataType))
    assert(helper(sum(scaled(defaultFactor(1)))).decimalProduct.isEmpty)
    val zeroFactor = scaled(defaultFactor(0))
    val nullFactor = scaled(GpuCaseWhen(Seq(flag -> product.right)))
    val factorAvg = GpuAggregateExpression(
      GpuDecimal128Average(nullFactor, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(4))
    val other = AttributeReference("other", LongType)()
    val unrelated = scaled(GpuCast(other, DecimalType(20, 0))())
    val mixed = sum(GpuIf(flag, product, unrelated))
    val tiered = GpuCaseWhen(Seq(flag -> product, GpuIsNull(flag) -> unrelated), Some(product))
    val tieredAvg = GpuAggregateExpression(GpuDecimal128Average(tiered, dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(7))
    val difference = GpuSubtract(product, unrelated, failOnError = true)()
    val nested = GpuIf(flag, difference, GpuAdd(product, unrelated, failOnError = true)())
    val conditionalAvg = GpuAggregateExpression(GpuDecimal128Average(
      GpuSubtract(tiered, product, failOnError = true)(), dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(8))
    val independent = new AggHelper(Seq(flag, factor, price, other), Seq(flag),
      Seq(mixed, tieredAvg, sum(nested), conditionalAvg), forceMerge = false,
      new SQLConf(), isSorted = false, Map.empty)
    // Both additions and differences spend two price bounds, regardless of the arm.
    val budget = (BigInt(10).pow(18) - 1) / (2 * 9999999)
    assert(independent.decimalProduct.get._1 == Map(1 -> budget.toLong, 3 -> budget.toLong))
    val unsupported = GpuCaseWhen(Seq(flag -> product, GpuNot(flag) -> literal(1)))
    assert(helper(sum(unsupported)).decimalProduct.isEmpty)
    assert(helper(sum(GpuAdd(product, unsupported, failOnError = true)())).decimalProduct.isEmpty)
    // A null predicate selects the second product, including its validity.
    val choice = sum(GpuCaseWhen(Seq(flag -> computed), Some(product)))
    val choiceAvg = GpuAggregateExpression(
      GpuDecimal128Average(GpuIf(flag, product, computed), dt, failOnError = true),
      Partial, isDistinct = false, None, ExprId(6))
    val grouped = helper(sum(GpuIf(flag, product, literal(0))), avg, computedAvg,
      sum(zeroFactor), factorAvg, sum(defaulted), defaultedAvg, choice, choiceAvg)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)
    val n = 65536
    val flags = Array.tabulate[java.lang.Boolean](n)(i => if (i % 2 == 0) true else null)
    withResource(ColumnVector.fromBoxedBooleans(flags: _*)) { tests =>
      withResource(ColumnVector.fromLongs(Array.fill(n)(-3L): _*)) { factors =>
        withResource(ColumnVector.decimalFromInts(-2, Array.fill(n)(125): _*)) { prices =>
          // A null predicate falls through to the second factor. Its extrema must be
          // checked even though the first factor is always small.
          Seq(7L, Long.MinValue).foreach { second =>
            withResource(ColumnVector.fromLongs(Array.fill(n)(second): _*)) { others =>
              withResource(new Table(tests, factors, prices, others)) { table =>
                def batch = GpuColumnVector.from(table, Array[DataType](
                  BooleanType, LongType, price.dataType, LongType))
                val (selected, input) = independent.prepareProduct(batch)
                withResource(input) { _ =>
                  assert((selected eq independent) == (second == Long.MinValue))
                  if (selected ne independent) {
                    assert(selected.cudfAggregates.map(_.dataType) ==
                      Seq(LongType, LongType, IntegerType, LongType, LongType, IntegerType))
                  }
                }
                val outputs = GpuAggFirstPassIterator(Iterator.single(batch), independent, metrics)
                withResource(outputs.next()) { result =>
                  withResource(result.getColumnarBatch()) { cb =>
                    assert(cb.numRows() == 2)
                    withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { c =>
                      for (i <- 0 until cb.numRows()) {
                        val multiplier = if (c(0).isNull(i)) second else -3L
                        val expected = (BigInt(multiplier) * 125 * (n / 2)).bigInteger
                        assert(c(1).getBigDecimal(i).unscaledValue == expected)
                        assert(!c(2).getBoolean(i))
                        assert(c(3).getBigDecimal(i).unscaledValue == expected)
                        assert(c(4).getLong(i) == n / 2)
                        val delta = if (c(0).isNull(i)) BigInt(second) else -BigInt(second)
                        val total = (delta - 3) * 125 * (n / 2)
                        assert(c(5).getBigDecimal(i).unscaledValue == total.bigInteger)
                        assert(!c(6).getBoolean(i))
                        val diff = (BigInt(multiplier) + 3) * 125 * (n / 2)
                        assert(c(7).getBigDecimal(i).unscaledValue == diff.bigInteger)
                        assert(c(8).getLong(i) == n / 2)
                      }
                    }
                  }
                }
                assert(!outputs.hasNext)
              }
            }
          }
          withResource(new Table(tests, factors, prices)) { table =>
            def batch = GpuColumnVector.from(table, Array[DataType](
              BooleanType, LongType, price.dataType))
            val (selected, input) = grouped.prepareProduct(batch)
            withResource(input) { _ =>
              assert(selected ne grouped)
              val types = selected.cudfAggregates.map(_.dataType)
              assert(types == Seq(LongType, LongType, IntegerType, LongType, IntegerType,
                LongType, LongType, IntegerType, LongType, LongType, IntegerType,
                LongType, LongType, IntegerType))
            }
            val partial = GpuAggFirstPassIterator(Iterator.single(batch), grouped, metrics)
            withResource(partial.next()) { result =>
              withResource(result.getColumnarBatch()) { cb =>
                assert(cb.numRows() == 2)
                withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                  for (i <- 0 until cb.numRows()) {
                    val count = if (cols(0).isNull(i)) 0L else n / 2L
                    val total = BigInt(-375L * count).bigInteger
                    assert(cols(1).getBigDecimal(i).unscaledValue == total)
                    assert(!cols(2).getBoolean(i))
                    assert(cols(3).getBigDecimal(i).unscaledValue == total)
                    assert(cols(4).getLong(i) == count)
                    assert(cols(5).getBigDecimal(i).unscaledValue == total)
                    assert(cols(6).getLong(i) == count)
                    assert(cols(7).getBigDecimal(i).unscaledValue == total)
                    assert(!cols(8).getBoolean(i))
                    assert(cols(9).getBigDecimal(i).unscaledValue == total)
                    assert(cols(10).getLong(i) == count)
                    // The null prices contribute zero and count toward the average.
                    assert(cols(11).getBigDecimal(i).unscaledValue == total)
                    assert(!cols(12).getBoolean(i))
                    assert(cols(13).getBigDecimal(i).unscaledValue == total)
                    assert(cols(14).getLong(i) == n / 2L)
                    val full = BigInt(-375L * n / 2).bigInteger
                    assert(cols(15).getBigDecimal(i).unscaledValue == full)
                    assert(!cols(16).getBoolean(i))
                    assert(cols(17).getBigDecimal(i).unscaledValue == total)
                    assert(cols(18).getLong(i) == count)
                  }
                }
              }
            }
            assert(!partial.hasNext)
            // No flag is false, so every input to this global SUM is null.
            val empty = sum(GpuCaseWhen(Seq(GpuNot(flag) -> product)))
            val global = new AggHelper(Seq(flag, factor, price), Nil, Seq(empty),
              forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
            assert(global.decimalProduct.isDefined)
            val reduced = GpuAggFirstPassIterator(Iterator.single(batch), global, metrics)
            withResource(reduced.next()) { result =>
              withResource(result.getColumnarBatch()) { cb =>
                assert(cb.numRows() == 1)
                withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                  assert(cols(0).getBigDecimal(0).signum() == 0)
                  assert(cols(1).getBoolean(0))
                }
              }
            }
            assert(!reduced.hasNext)
          }
        }
      }
    }
  }

  test("grouped decimal merges recheck bounds and overflow markers for every batch") {
    import java.math.BigInteger

    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.ExprId
    import org.apache.spark.sql.catalyst.expressions.aggregate.Final
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuDecimal128Sum}
    import org.apache.spark.sql.types.{BooleanType, DecimalType}

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", DecimalType(28, 2))()
    val dt = DecimalType(38, 2)
    val sum = GpuDecimal128Sum(value, dt, failOnErrorOverride = false,
      forceWindowSumToNotBeReplaced = false)
    val agg = GpuAggregateExpression(sum, Final, isDistinct = false, None, ExprId(42))
    val attrs = key +: sum.aggBufferAttributes
    val helper = new AggHelper(attrs, Seq(key), Seq(agg),
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    val metrics = mock[GpuHashAggregateMetrics]
    when(metrics.computeAggTime).thenReturn(NoopMetric)
    when(metrics.opTime).thenReturn(NoopMetric)
    when(metrics.numAggOps).thenReturn(NoopMetric)

    val n = 65536
    val limit = BigInteger.TEN.pow(28)
    val max = limit.subtract(BigInteger.ONE)
    withResource(ColumnVector.fromInts(Array.tabulate(n)(_ % 2): _*)) { keys =>
      withResource(ColumnVector.fromBooleans(Array.tabulate(n)(_ % 4 != 0): _*)) { empty =>
        Seq(max, limit, null, limit.negate(), max.negate()).foreach { x =>
          val amounts = Array.tabulate(n)(i => if (i % 4 == 0) x else BigInteger.ZERO)
          withResource(ColumnVector.decimalFromBigInt(-2, amounts: _*)) { values =>
            withResource(new Table(keys, values, empty)) { table =>
              def batch = GpuColumnVector.from(table, Array[DataType](IntegerType, dt, BooleanType))
              val (selected, input) = helper.prepareMerge(batch)
              withResource(input) { _ =>
                val direct = x != null && x.abs() == max
                assert(selected.cudfAggregates.size == (if (direct) 2 else 6))
              }
              val merged = GpuAggFirstPassIterator(Iterator.single(batch), helper, metrics)
              withResource(merged.next()) { result =>
                withResource(result.getColumnarBatch()) { cb =>
                  assert(cb.numRows() == 2)
                  withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
                    for (i <- 0 until cb.numRows()) {
                      val allEmpty = cols(0).getInt(i) == 1
                      assert(cols(2).getBoolean(i) == allEmpty)
                      if (!allEmpty && x == null) {
                        assert(cols(1).isNull(i))
                      } else {
                        val expected = if (allEmpty) BigInteger.ZERO
                          else x.multiply(BigInteger.valueOf(n / 4))
                        assert(cols(1).getBigDecimal(i).unscaledValue == expected)
                      }
                    }
                  }
                }
              }
              assert(!merged.hasNext)
            }
          }
        }
      }
    }
  }

  test("identity aggregate post-processing transfers the spillable without materializing it") {
    val key = AttributeReference("key", LongType)()
    val helper = new AggHelper(Seq(key), Seq(key), Seq.empty,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    val metrics = mock[GpuHashAggregateMetrics]
    Seq(false, true).foreach { streaming =>
      val input = buildReductionBatch()
      val result = if (streaming) {
        helper.postProcess(Iterator.single(input), metrics).next()
      } else {
        helper.postProcess(input, metrics)
      }
      withResource(result) { output =>
        assert(output eq input)
        verify(input, never()).getColumnarBatch()
      }
    }
  }

  def doReduction(input: SpillableColumnarBatch): SpillableColumnarBatch = {
    val mockMetrics = mock[GpuHashAggregateMetrics]
    when(mockMetrics.opTime).thenReturn(NoopMetric)
    when(mockMetrics.concatTime).thenReturn(NoopMetric)
    when(mockMetrics.numAggOps).thenReturn(NoopMetric)
    val aggHelper = spy(new AggHelper(
      Seq.empty, Seq.empty, Seq.empty,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty[String, GpuMetric]))

    // mock out a reduction on the first column
    val aggs = new ArrayBuffer[CudfAggregate]()
    val aggOrdinals = new ArrayBuffer[Int]()
    aggs.append(new CudfSum(LongType))
    aggOrdinals.append(0)
    when(aggHelper.cudfAggregates).thenReturn(aggs)
    when(aggHelper.aggOrdinals).thenReturn(aggOrdinals)

    // attempt a cuDF reduction
    GpuAggregateIterator.aggregate(
      aggHelper, input, mockMetrics)
  }

  def makeGroupByAggHelper(forceMerge: Boolean): AggHelper = {
    val aggHelper = spy(new AggHelper(
      Seq.empty, Seq.empty, Seq.empty,
      forceMerge = forceMerge, new SQLConf(),
      isSorted = false, Map.empty[String, GpuMetric]))

    // mock out a group by with the first column as key, and second column
    // as a group by sum
    val groupingOrdinals = new Array[Int](1)
    groupingOrdinals(0) = 0 // groupby the 0th column
    val aggs = new ArrayBuffer[CudfAggregate]()
    aggs.append(new CudfSum(LongType))
    val aggOrdinals = new ArrayBuffer[Int]()
    aggOrdinals.append(1)
    val postStepDataTypes = new ArrayBuffer[DataType]()
    postStepDataTypes.append(IntegerType) // group by col
    postStepDataTypes.append(aggs(0).dataType) // sum

    when(aggHelper.cudfAggregates).thenReturn(aggs)
    when(aggHelper.aggOrdinals).thenReturn(aggOrdinals)
    when(aggHelper.groupingOrdinals).thenReturn(groupingOrdinals)
    when(aggHelper.postStepDataTypes).thenReturn(postStepDataTypes)
    aggHelper
  }

  def doGroupBy(
      input: SpillableColumnarBatch,
      forceMerge: Boolean = false): SpillableColumnarBatch = {
    val mockMetrics = mock[GpuHashAggregateMetrics]
    when(mockMetrics.opTime).thenReturn(NoopMetric)
    when(mockMetrics.concatTime).thenReturn(NoopMetric)
    when(mockMetrics.numAggOps).thenReturn(NoopMetric)

    // attempt a cuDF group by
    GpuAggregateIterator.aggregate(
      makeGroupByAggHelper(forceMerge = false),
      input,
      mockMetrics)
  }

  test("computeAndAggregate reduction with retry") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9)(hcv.getLong(0))
          }
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      // why is this invoking the underlying method
      verify(reductionBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with two retries") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 2,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9)(hcv.getLong(0))
          }
        }
      }
      // we need to request a ColumnarBatch three times, because of 1 regular attempt,
      // and two retries
      verify(reductionBatch, times(3)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with cudf exception") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceCudfException(RmmSpark.getCurrentThreadId)
      assertThrows[CudfException] {
        doReduction(reductionBatch)
      }
      // columnar batch was obtained once, but since this was not a retriable exception
      // we don't retry it
      verify(reductionBatch, times(1)).getColumnarBatch
    }
  }

  test("grouped literal counts include null keys without projecting a constant") {
    import com.nvidia.spark.rapids.RapidsPluginImplicits._

    import org.apache.spark.sql.catalyst.expressions.{ExprId, Expression}
    import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
    import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuCount}

    val key = AttributeReference("k", IntegerType)()
    val value = AttributeReference("v", LongType)()
    def count(child: Expression, id: Long): GpuAggregateExpression =
      GpuAggregateExpression(GpuCount(Seq(child), failOnError = false),
        Partial, isDistinct = false, None, ExprId(id))

    val rows = count(GpuLiteral(1, IntegerType), 1)
    val counts = Seq(rows, count(value, 2), count(GpuLiteral(null, IntegerType), 3))
    val helper = new AggHelper(Seq(key, value), Seq(key), counts,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty)
    assert(helper.aggOrdinals.toList == List(0, 1, 2))
    assert(helper.preStepBound.outputExprs.size == 3)
    val table = new Table.TestBuilder()
      .column(null.asInstanceOf[java.lang.Integer], null, 1, 1, 1)
      .column(1L, null.asInstanceOf[java.lang.Long], 3L, 4L, 5L)
      .build()
    withResource(table) { t =>
      withResource(GpuColumnVector.from(t, Array[DataType](IntegerType, LongType))) { cb =>
        withResource(helper.preStepBound.project(cb)) { input =>
          withResource(helper.performGroupByAggregation(input)) { output =>
            assert(output.numRows() == 2)
            withResource(GpuColumnVector.extractBases(output).safeMap(_.copyToHost())) { cols =>
              for (i <- 0 until output.numRows()) {
                val nullKey = cols(0).isNull(i)
                assert(cols(1).getInt(i) == (if (nullKey) 2 else 3))
                assert(cols(2).getInt(i) == (if (nullKey) 1 else 3))
                assert(cols(3).getInt(i) == 0)
              }
            }
          }
        }
      }
    }
  }

  test("grouped counts share null-free inputs only within each batch") {
    val helper = makeGroupByAggHelper(forceMerge = false)
    val counts = ArrayBuffer.fill[CudfAggregate](3)(new CudfCount(IntegerType))
    when(helper.cudfAggregates).thenReturn(counts)
    when(helper.aggOrdinals).thenReturn(ArrayBuffer(1, 2, 3))
    when(helper.postStepDataTypes).thenReturn(ArrayBuffer.fill[DataType](4)(IntegerType))

    Seq[java.lang.Integer](5, null).foreach { last =>
      val table = new Table.TestBuilder()
        .column(Integer.valueOf(1), 1, 1)
        .column(Integer.valueOf(1), 2, 3)
        .column(4L, null.asInstanceOf[java.lang.Long], 6L)
        .column(3, 4, last)
        .build()
      val types = Array[DataType](IntegerType, IntegerType, LongType, IntegerType)
      withResource(table) { t =>
        withResource(GpuColumnVector.from(t, types)) { input =>
          withResource(helper.performGroupByAggregation(input)) { output =>
            val cols = GpuColumnVector.extractColumns(output)
            val actual = cols.tail.map(c => withResource(c.copyToHost())(_.getInt(0)))
            assert(actual.toSeq == Seq(3, 2, if (last == null) 2 else 3))
            assert((cols(1).getBase eq cols(3).getBase) == (last != null))
          }
        }
      }
    }
  }

  test("computeAndAggregate group by with retry") {
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with split and retry") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]

          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9L)(hcv.getLong(0))
          }
        }
      }
      // the second time we access this batch is to split it
      verify(reductionBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate group by with split retry") {
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // the second time we access this batch is to split it
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate group by with retry and forceMerge") {
    // with forceMerge we expect 1 batch to be returned at all costs
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      // we force a split because that would cause us to compute two aggs
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch, forceMerge = true)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }
}
