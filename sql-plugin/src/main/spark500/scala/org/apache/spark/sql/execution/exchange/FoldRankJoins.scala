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
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Sum}
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint, LogicalPlan, Project, Window}
import org.apache.spark.sql.catalyst.trees.TreePattern.WINDOW
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.types.{DecimalType, IntegerType, IntegralType}

/** Read adjacent grouped values in the original window instead of joining ranked copies. */
private[sql] object FoldRankJoins extends PredicateHelper {
  private def exactSum(e: NamedExpression): Boolean = e match {
    case Alias(a: AggregateExpression, _) => a.aggregateFunction match {
      case s: Sum => s.dataType.isInstanceOf[IntegralType] ||
        s.dataType.isInstanceOf[DecimalType]
      case _ => false
    }
    case _ => false
  }

  // The grouping tuple must be the complete partition and ordering tuple. Otherwise
  // ties can duplicate a join row, and a rank gap does not mean a missing input row.
  private def unique(w: Window, agg: Aggregate): Boolean = {
    val keys = w.partitionSpec ++ w.orderSpec.map(_.child)
    w.partitionSpec.nonEmpty && w.orderSpec.nonEmpty && keys.forall(_.isInstanceOf[Attribute]) &&
      agg.groupingExpressions.corresponds(keys)(_.semanticEquals(_)) &&
      agg.aggregateExpressions.take(keys.size).corresponds(keys)(_.semanticEquals(_)) &&
      agg.aggregateExpressions.drop(keys.size).forall(exactSum)
  }

  // Limit, sampling and order-sensitive aggregates can produce different rows
  // on two evaluations even when the plans have the same canonical form.
  private def repeatable(plan: LogicalPlan): Boolean = !plan.exists {
    case _: Project | _: Filter | _: Join | _: LogicalRelation => false
    case _ => true
  }

  private def direction(
      condition: Expression,
      left: Window,
      right: Window): Option[Boolean] = {
    val keys = left.partitionSpec.zip(right.partitionSpec).map {
      case (l, r) => EqualTo(l, r)
    }
    val predicates = splitConjunctivePredicates(condition)
    val lRank = left.windowExpressions.head.toAttribute
    val rRank = right.windowExpressions.head.toAttribute
    val (matches, remaining) = predicates.partition(p => keys.exists(_.semanticEquals(p)))
    if (remaining.size == 1 && keys.forall(k => matches.exists(_.semanticEquals(k)))) {
      remaining.headOption.collect {
        case EqualTo(l, Add(r, Literal(1, _), ctx))
            if ctx.evalMode == EvalMode.LEGACY && l.semanticEquals(lRank) &&
              r.semanticEquals(rRank) => true
        case EqualTo(l, Subtract(r, Literal(1, _), ctx))
            if ctx.evalMode == EvalMode.LEGACY && l.semanticEquals(lRank) &&
              r.semanticEquals(rRank) => false
      }
    } else {
      None
    }
  }

  private def fold(
      project: Project,
      join: Join,
      condition: Expression,
      right: Window,
      grouped: Aggregate): Option[LogicalPlan] = {
    val value = grouped.output.last
    val marker = AttributeReference("_neighbor", IntegerType)()
    // The center branch may retain additional aggregate outputs for other windows.
    // Compare the whole ranked input after pruning those extra outputs.
    def visit(plan: LogicalPlan): Option[LogicalPlan] = plan match {
      case w @ Window(Seq(rank @ Alias(WindowExpression(_: Rank, _), _), _*),
          _, _, agg: Aggregate, _) if unique(w, agg) =>
        val width = grouped.output.size
        val common = agg.copy(aggregateExpressions = agg.aggregateExpressions.take(width))
        val ranked = w.copy(windowExpressions = Seq(rank), child = common)
        direction(condition, w, right).filter(_ => ranked.sameResult(right)).map { previous =>
          def offset(input: Expression): WindowExpression = {
            val empty = Literal.create(null, input.dataType)
            val fn = if (previous) {
              Lag(input, Literal(1), empty, ignoreNulls = false)
            } else {
              Lead(input, Literal(1), empty, ignoreNulls = false)
            }
            WindowExpression(fn, WindowSpecDefinition(w.partitionSpec, w.orderSpec, fn.frame))
          }
          val shifted = Alias(offset(common.output.last), value.name)(exprId = value.exprId)
          // A neighbor can exist even if its aggregate is NULL.
          val present = Alias(offset(Literal(1)), marker.name)(exprId = marker.exprId)
          w.copy(windowExpressions = w.windowExpressions ++ Seq(shifted, present))
        }
      case p: Project if p.projectList.forall(_.isInstanceOf[Attribute]) =>
        visit(p.child).map(c => p.copy(projectList = p.projectList ++ Seq(value, marker),
          child = c))
      case f: Filter => visit(f.child).map(c => f.copy(child = c))
      case w: Window => visit(w.child).map(c => w.copy(child = c))
      case _ => None
    }

    if (grouped.output.size == grouped.groupingExpressions.size + 1 &&
        project.references.intersect(join.right.outputSet) == AttributeSet(Seq(value)) &&
        unique(right, grouped) && join.deterministic && repeatable(grouped.child)) {
      visit(join.left).map { child =>
        val keys = splitConjunctivePredicates(condition).collect {
          case EqualTo(l: Attribute, r: Attribute) =>
            IsNotNull(if (join.left.outputSet.contains(l)) l else r)
        }
        val valid = (keys :+ IsNotNull(marker)).reduceLeft[Expression](And)
        project.copy(child = Filter(valid, child))
      }
    } else {
      None
    }
  }

  def apply(plan: LogicalPlan): LogicalPlan = plan.transformUpWithPruning(
      _.containsPattern(WINDOW)) {
    case p @ Project(_, j @ Join(_, Project(cols, w @ Window(
        Seq(Alias(WindowExpression(_: Rank, _), _)), _, _, a: Aggregate, _)),
        Inner, Some(cond), JoinHint.NONE)) if cols.forall(_.isInstanceOf[Attribute]) =>
      fold(p, j, cond, w, a).getOrElse(p)
  }
}
