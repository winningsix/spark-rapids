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
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint, LogicalPlan, Project, Window, WindowGroupLimit}
import org.apache.spark.sql.catalyst.trees.TreePattern.{PLAN_EXPRESSION, WINDOW}
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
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

  // A positive top-N per key always contains that key when the input is nonempty.
  // Only discard ordering by simple sums whose evaluation cannot raise overflow.
  private def rankedInput(query: ListQuery): Option[(Attribute, LogicalPlan)] = {
    def simple(e: Expression): Boolean = e match {
      case _: Attribute => true
      case a: Alias => simple(a.child)
      case MakeDecimal(child, _, _, true) => simple(child)
      case AggregateExpression(s: Sum, _, false, None, _)
          if s.evalContext.evalMode == EvalMode.LEGACY =>
        s.child.isInstanceOf[Attribute] || (s.child match {
          case UnscaledValue(_: Attribute) => true
          case _ => false
        })
      case _ => false
    }

    query.plan match {
      case Project(Seq(out: Attribute), Filter(LessThanOrEqual(r, Literal(n: Int, _)),
          Window(Seq(rank @ Alias(WindowExpression(_: Rank, _), _)),
            Seq(key: Attribute), order, child, _)))
          if n >= 1 && r.semanticEquals(rank.toAttribute) &&
            order.forall(_.child.isInstanceOf[Attribute]) =>
        val input = child match {
          case limit: WindowGroupLimit if limit.partitionSpec == Seq(key) &&
              limit.limit > 0 => limit.child
          case other => other
        }
        input match {
          case a: Aggregate if a.groupingExpressions == Seq(key) &&
              a.aggregateExpressions.forall(simple) && a.aggregateExpressions.exists {
                case alias @ Alias(k: Attribute, _) =>
                  alias.toAttribute.semanticEquals(out) && k.semanticEquals(key)
                case k: Attribute => k.semanticEquals(out) && k.semanticEquals(key)
                case _ => false
              } => Some(key -> a.child)
          case _ => None
        }
      case _ => None
    }
  }

  // Check that every surviving outer tuple is also a witness for the inner key.
  // Join order and projected columns may differ, but each relation must bind
  // unambiguously and every inner predicate must hold on the same outer tuple.
  private def witnessed(
      outer: Join,
      probe: Attribute,
      inner: LogicalPlan,
      key: Attribute): Boolean = {
    def supported(p: LogicalPlan, allowSemi: Boolean): Boolean = !p.exists {
      case Project(cols, _) => !cols.forall(_.isInstanceOf[Attribute])
      case Join(_, _, Inner, _, _) | _: Filter => false
      case Join(_, _, LeftSemi, _, _) if allowSemi => false
      case r: LogicalRelation => !r.relation.isInstanceOf[HadoopFsRelation]
      case _ => true
    }
    def predicates(p: LogicalPlan): Seq[Expression] = p.collect {
      case Filter(cond, _) => splitConjunctivePredicates(cond)
      case Join(_, _, _, Some(cond), _) => splitConjunctivePredicates(cond)
    }.flatten

    def safe(e: Expression): Boolean = e match {
      case _: Attribute | _: Literal => true
      case _: BinaryComparison | _: IsNotNull | _: IsNull => e.children.forall(safe)
      case _ => false
    }

    supported(outer, allowSemi = false) && supported(inner, allowSemi = true) &&
        inner.deterministic && {
      val sources = outer.collectLeaves()
      val leaves = inner.collectLeaves()
      val mapping = AttributeMap(leaves.flatMap { leaf =>
        sources.filter(_.sameResult(leaf)) match {
          case Seq(source) => leaf.output.zip(source.output)
          case _ => Nil
        }
      })
      val terms = predicates(outer)
      leaves.forall(_.output.forall(mapping.contains)) &&
        mapping.get(key).exists(_.semanticEquals(probe)) && predicates(inner).forall { cond =>
          safe(cond) && cond.references.forall(mapping.contains) && {
            val bound = cond.transformUp { case a: Attribute => mapping(a) }
            terms.exists(_.semanticEquals(bound))
          }
        }
    }
  }

  private def removeMembership(join: Join): LogicalPlan = {
    def simplify(cond: Expression): Expression = cond match {
      case And(l, r) => And(simplify(l), simplify(r))
      case InSubquery(Seq(probe: Attribute), q) if q.outerAttrs.isEmpty &&
          q.joinCond.isEmpty && q.hint.isEmpty && rankedInput(q).exists {
            case (key, input) => witnessed(join, probe, input, key)
          } => IsNotNull(probe)
      case other => other
    }
    join.transformUpWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
      case f: Filter if f.condition.containsPattern(PLAN_EXPRESSION) =>
        f.copy(condition = simplify(f.condition))
    }
  }

  def apply(plan: LogicalPlan): LogicalPlan = plan.transformUpWithPruning(
      p => p.containsPattern(WINDOW) || p.containsPattern(PLAN_EXPRESSION)) {
    case j: Join if j.containsPattern(PLAN_EXPRESSION) && j.joinType == Inner =>
      removeMembership(j)
    case p @ Project(_, j @ Join(_, Project(cols, w @ Window(
        Seq(Alias(WindowExpression(_: Rank, _), _)), _, _, a: Aggregate, _)),
        Inner, Some(cond), JoinHint.NONE)) if cols.forall(_.isInstanceOf[Attribute]) =>
      fold(p, j, cond, w, a).getOrElse(p)
  }
}
