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

package org.apache.spark.sql.execution.exchange

import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Average, Complete, Count, StddevPop, StddevSamp, Sum, VariancePop, VarianceSamp}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, LogicalPlan}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.types.{ByteType, DecimalType, DoubleType, IntegerType, LongType, ShortType}

/** Optional pre-CBO rewrite for reductions that can accumulate without rounding partials. */
private[sql] object IntegralAccumulation {
  private val fallback = TreeNodeTag[Boolean]("integralAccumulationFallback")
  private val wide = DecimalType(28, 0)

  private def sum(e: Expression): Expression =
    Sum(Cast(e, wide)).toAggregateExpression()

  private def count(e: Expression): Expression = Count(Seq(e)).toAggregateExpression()

  private def original(a: AggregateExpression): Expression = {
    val copy = a.copy()
    copy.setTagValue(fallback, true)
    copy
  }

  // Split each input into three signed base-2^30 digits. Scaling a binary
  // fraction by a power of two introduces no rounding. Reject the group if
  // any input fails to round-trip, including NaNs and infinities.
  private def total(a: AggregateExpression, x: Expression, mean: Boolean): Expression = {
    val radix = 1L << 30
    val factor = Literal(radix.toDouble)
    // Each accepted digit fits in an int. SUM widens to long, so only
    // the partial buffers need 64 bits. Rejected inputs can exceed int
    // range and must not throw before the per-group check.
    def digit(e: Expression): Expression = Cast(e, IntegerType, evalMode = EvalMode.LEGACY)
    def remainder(e: Expression, d: Expression): Expression =
      Multiply(Subtract(e, Cast(d, DoubleType)), factor)

    val whole = digit(x)
    val fraction = remainder(x, whole)
    val middle = digit(fraction)
    val residual = remainder(fraction, middle)
    val low = digit(residual)
    val valid = And(LessThan(Abs(x), factor), EqualTo(residual, Cast(low, DoubleType)))
    val n = count(x)
    val allValid = EqualTo(n, count(If(valid, Literal(1), Literal.create(null, IntegerType))))

    // Every digit has magnitude < 2^30. Up to 2^33 non-null rows, every
    // partial fits in a signed long and the recombined result in 38 digits.
    // Spark also computes sums for rejected groups. Their unused buffers
    // must never raise overflow even in ANSI mode.
    def limb(e: Expression): Expression =
      Cast(Sum(e, NumericEvalContext(EvalMode.LEGACY)).toAggregateExpression(), wide)
    def append(high: Expression, next: Expression): Expression =
      Add(Multiply(high, Cast(Literal(radix), wide)), limb(next))

    val safe = And(allValid, LessThanOrEqual(n, Literal(1L << 33)))
    val fixed = append(append(limb(whole), middle), low)
    val scale = Literal((radix * radix).toDouble)
    val value = Divide(Cast(fixed, DoubleType), scale)
    val result = if (mean) {
      // Rounding the sum before dividing can move the mean by one ULP. When the scaled
      // mean has magnitude >= 2^54, every binary64 rounding midpoint is an even integer.
      // Preserve those integers and map each open interval between them to its odd center.
      // The decimal division then has an exact integral quotient, even for negative sums.
      val size = Cast(n, wide)
      val twoN = Add(size, size)
      val rem = Cast(Remainder(fixed, twoN), wide)
      val zero = Cast(Literal(0L), wide)
      val offset = If(EqualTo(rem, zero), zero, If(LessThan(rem, zero), UnaryMinus(size), size))
      val adjusted = Add(Subtract(fixed, rem), offset)
      // The count is bounded by 2^33. Use its ten-digit bound so the decimal division
      // retains enough integer digits even with decimalOperations.allowPrecisionLoss=false.
      val quotient = Cast(Divide(adjusted, Cast(n, DecimalType(10, 0))), wide)
      val limit = Multiply(size, Cast(Literal(1L << 54), wide))
      If(GreaterThanOrEqual(Abs(fixed), limit),
        Divide(Cast(quotient, DoubleType), scale), Divide(value, Cast(n, DoubleType)))
    } else {
      value
    }
    // Share the fallback SUM and the existing count across SUM and AVG of the same
    // double expression. Avoid a separate pair of per-row average inputs and buffers.
    val nonEmpty = GreaterThan(n, Literal(0L))
    val rejected = if (mean) {
      val total = original(Sum(x).toAggregateExpression())
      If(nonEmpty, Divide(total, Cast(n, DoubleType)), Literal.create(null, DoubleType))
    } else {
      original(a)
    }
    If(And(nonEmpty, safe), result, rejected)
  }

  // With n <= 2^32 and |x| <= 2^31 both products fit in 126 bits and
  // 38 decimal digits. Subtract before conversion to avoid cancellation.
  private def moment(a: AggregateExpression, x: Expression): Expression = x match {
    case c: Cast if c.dataType == DoubleType && c.child.isInstanceOf[Attribute] &&
        Seq(ByteType, ShortType, IntegerType).contains(c.child.dataType) =>
      val v = Cast(c.child, LongType)
      val n = count(c.child)
      val s = sum(v)
      val ss = sum(Multiply(v, v))
      val numerator = Subtract(Multiply(Cast(n, wide), ss), Multiply(s, s))
      val sample = a.aggregateFunction match {
        case _: StddevSamp | _: VarianceSamp => true
        case _ => false
      }
      val d = Cast(n, DoubleType)
      val denominator = Multiply(d, if (sample) Subtract(d, Literal(1.0)) else d)
      val variance = Divide(Cast(numerator, DoubleType), denominator)
      val result = a.aggregateFunction match {
        case _: StddevSamp | _: StddevPop => Sqrt(variance)
        case _ => variance
      }
      // Preserve legacy single-row NaN and empty-input behavior.
      If(And(GreaterThan(n, Literal(if (sample) 1L else 0L)),
        LessThanOrEqual(n, Literal(1L << 32))), result, original(a))
    case _ => a
  }

  private def simple(e: Expression): Boolean = e.dataType == DoubleType && (e match {
    case _: Attribute | _: Literal => true
    case _: Multiply | _: Add | _: Subtract => e.children.forall(simple)
    // The input appears in multiple partials. Do not duplicate arbitrary
    // predicates, casts, UDFs or expressions that can throw.
    case CaseWhen(Seq((condition, value)), otherwise) =>
      val supported = condition match {
        case _: EqualTo | _: StartsWith => condition.children.forall {
          case _: Attribute | _: Literal => true
          case _ => false
        }
        case _ => false
      }
      supported && simple(value) && otherwise.forall(simple)
    case _ => false
  })

  private def membershipCandidate(agg: Aggregate): Boolean =
    agg.groupingExpressions.size == 1 && RapidsPipelinedExchangeUtils.simpleSum(agg) &&
      !agg.child.exists(node => node.isInstanceOf[Aggregate] || node.children.size > 1)

  def apply(plan: LogicalPlan): LogicalPlan = plan.transformUp {
    // A membership subquery is optimized before its parent. Expanding a
    // key and one direct SUM here prevents foldSelfMembership from proving
    // equivalence and can duplicate a scan and a high-cardinality shuffle.
    // Sums above joins or other aggregates cannot match that scan pattern.
    case agg: Aggregate if agg.resolved && !agg.isStreaming && !membershipCandidate(agg) =>
      agg.transformExpressionsUp {
        case a: AggregateExpression if a.mode == Complete && !a.isDistinct &&
            a.filter.isEmpty && a.getTagValue(fallback).isEmpty =>
          a.aggregateFunction match {
            case s: Sum if simple(s.child) => total(a, s.child, mean = false)
            case avg: Average if simple(avg.child) => total(a, avg.child, mean = true)
            case _: StddevSamp | _: StddevPop | _: VarianceSamp | _: VariancePop =>
              moment(a, a.aggregateFunction.children.head)
            case _ => a
          }
      }
  }
}
