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

import org.apache.spark.sql.catalyst.expressions.{Add, And, Attribute, AttributeSet, BinaryArithmetic, BinaryComparison, CaseWhen, Cast, Coalesce, EvalMode, Expression, Greatest, If, In, InSet, IsNotNull, IsNull, Least, Literal, Multiply, Not, Or, Subtract, UnscaledValue}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, BitAndAgg, BitOrAgg, BitXorAgg, Count, Max, Min, Partial, Sum}
import org.apache.spark.sql.catalyst.optimizer.BuildRight
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.execution.{ProjectExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.joins.HashJoin
import org.apache.spark.sql.types.{BooleanType, ByteType, DecimalType, IntegerType, LongType, ShortType, StringType}

/**
 * Group the probe by its narrow equi-keys before GPU conversion. Keep the original
 * buffer attributes and Final aggregate. Each matching build row replicates a buffer
 * exactly as it would replicate each input row, even for duplicate dimension keys.
 */
private[sql] object PreJoinPartialAggregate {
  // DecimalAggregates can lower a narrow decimal sum to a legacy long sum.
  // Restrict arithmetic to non-throwing decimal operations on the probe.
  private def safeDecimal(e: Expression): Boolean = e.dataType.isInstanceOf[DecimalType] &&
    (e match {
      case _: Attribute | _: Literal => true
      case Add(l, r, ctx) if ctx.evalMode == EvalMode.LEGACY =>
        safeDecimal(l) && safeDecimal(r)
      case Subtract(l, r, ctx) if ctx.evalMode == EvalMode.LEGACY =>
        safeDecimal(l) && safeDecimal(r)
      case _ => false
    })

  // Filters are evaluated before the join too. Only move predicates that cannot
  // throw or depend on row order when evaluated on an unmatched probe row.
  private def safeFilter(e: Expression): Boolean = e match {
    // Catalyst converts longer literal lists to InSet. Leave membership
    // evaluation (including nulls and negation) to the original predicate.
    case In(value, list) => safeFilter(value) && list.forall(_.isInstanceOf[Literal])
    case in: InSet => safeFilter(in.child)
    case _: Not | _: BinaryComparison | _: IsNull | _: IsNotNull | _: And | _: Or =>
      e.children.forall(safeFilter)
    // A computed comparison operand must satisfy the same non-throwing
    // rules as a measure, including the evaluation mode of nested arithmetic.
    case value => safeMeasure(value)
  }

  private def safeIntegral(op: BinaryArithmetic): Boolean =
    (op.dataType == IntegerType || op.dataType == LongType) &&
      op.evalMode == EvalMode.LEGACY && op.children.forall(safeMeasure)

  // Conditional measures can move with the aggregate when both the condition
  // and every possible result are safe on unmatched probe rows.
  private def safeMeasure(e: Expression): Boolean = e match {
    case _: Attribute | _: Literal => true
    // Spark widens mixed integral operands before arithmetic. A widening
    // cast is exact even in ANSI mode, but its input must also be safe.
    case c: Cast => (c.child.dataType, c.dataType) match {
      case (ByteType | ShortType, IntegerType) |
           (ByteType | ShortType | IntegerType, LongType) => safeMeasure(c.child)
      case _ => false
    }
    // Legacy integral arithmetic wraps on overflow, so evaluating it on a
    // probe row without a dimension match cannot introduce an overflow error.
    case op: Add => safeIntegral(op)
    case op: Subtract => safeIntegral(op)
    case op: Multiply => safeIntegral(op)
    // Integral bounds skip null operands and cannot overflow. Check every
    // operand since even an unmatched probe row will evaluate them all.
    case _: Least | _: Greatest =>
      (e.dataType == IntegerType || e.dataType == LongType) && e.children.forall(safeMeasure)
    case Coalesce(values) => values.forall(safeMeasure)
    case If(cond, yes, no) => safeFilter(cond) && safeMeasure(yes) && safeMeasure(no)
    case CaseWhen(branches, otherwise) =>
      branches.forall { case (cond, value) => safeFilter(cond) && safeMeasure(value) } &&
        otherwise.forall(safeMeasure)
    case UnscaledValue(child) => safeDecimal(child)
    case _ => false
  }

  private def supported(a: AggregateExpression): Boolean = {
    // Never evaluate throwing expressions on rows that would fail the join, or
    // reassociate floating point, checked or order-dependent aggregates.
    a.mode == Partial && !a.isDistinct && a.filter.forall(safeFilter) &&
      a.aggregateFunction.children.forall(safeFilter) && (a.aggregateFunction match {
        case _: Count => true
        // Bitwise buffers merge with the same associative operation. Duplicate
        // matches must replicate the buffer even for XOR, where parity matters.
        case _: BitAndAgg | _: BitOrAgg | _: BitXorAgg => true
        // Catalyst lowers bool_and and bool_or to min and max of a predicate.
        case m @ (_: Min | _: Max) =>
          m.dataType == BooleanType || m.dataType == IntegerType || m.dataType == LongType
        case s: Sum => s.dataType == LongType && s.evalContext.evalMode == EvalMode.LEGACY
        case _ => false
      })
  }

  def apply(plan: SparkPlan): SparkPlan = plan.transformUp {
    case agg: HashAggregateExec if !agg.isStreaming &&
        agg.requiredChildDistributionExpressions.isEmpty &&
        agg.groupingExpressions.forall(_.isInstanceOf[Attribute]) &&
        agg.aggregateExpressions.nonEmpty && agg.aggregateExpressions.forall(supported) =>
      agg.child match {
        case j: HashJoin => push(agg, j)
        case ProjectExec(cols, j: HashJoin) if cols.forall(_.isInstanceOf[Attribute]) =>
          push(agg, j)
        case _ => agg
      }
  }

  private def push(agg: HashAggregateExec, join: HashJoin): SparkPlan = {
    val right = join.buildSide == BuildRight
    val probe = if (right) join.left else join.right
    val build = if (right) join.right else join.left
    val keys = if (right) join.leftKeys else join.rightKeys
    val groups = agg.groupingExpressions.map(_.toAttribute)
    val buffers = agg.aggregateExpressions.flatMap(_.aggregateFunction.inputAggBufferAttributes)
    val wide = groups.exists(a => build.outputSet.contains(a) &&
      a.dataType.isInstanceOf[StringType])
    if (!wide || join.joinType != Inner || join.condition.nonEmpty || keys.isEmpty ||
        !keys.forall {
          case a: Attribute => a.dataType == IntegerType || a.dataType == LongType
          case _ => false
        } || probe.outputSet.intersect(build.outputSet).nonEmpty ||
        !agg.aggregateExpressions.forall(_.references.subsetOf(probe.outputSet)) ||
        agg.resultExpressions != groups ++ buffers) {
      agg
    } else {
      val narrow = AttributeSet(keys ++ groups.filter(probe.outputSet.contains)).toSeq
      val partial = agg.copy(groupingExpressions = narrow,
        resultExpressions = narrow ++ buffers, child = probe)
      val children = if (right) Seq(partial, build) else Seq(build, partial)
      val result = ProjectExec(groups ++ buffers, join.withNewChildren(children))
      result.copyTagsFrom(agg)
      result
    }
  }
}
