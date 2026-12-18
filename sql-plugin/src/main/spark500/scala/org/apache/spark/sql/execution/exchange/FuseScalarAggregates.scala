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
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Average, Complete, Count, Max, Min, Sum}
import org.apache.spark.sql.catalyst.optimizer.{BooleanSimplification, PushDownPredicates}
import org.apache.spark.sql.catalyst.plans.{Cross, Inner}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint, LogicalPlan, OneRowRelation, Project}
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat

/** Share one scan and one global aggregation across differently filtered scalar branches. */
private[sql] object FuseScalarAggregates {
  private case class Input(base: LogicalPlan, predicate: Expression)

  // Moving a predicate out of a scan can expose it to additional rows. In particular
  // casts, UDFs and arithmetic can throw, or depend on evaluation order.
  private def safe(e: Expression): Boolean = e match {
    case _: Attribute | _: Literal => true
    case _: And | _: Or | _: IsNotNull | _: IsNull | _: BinaryComparison =>
      e.children.forall(safe)
    case _ => false
  }

  private def input(plan: LogicalPlan): Option[Input] = plan match {
    case l: LogicalRelation if l.relation.isInstanceOf[HadoopFsRelation] &&
        l.relation.asInstanceOf[HadoopFsRelation].fileFormat.isInstanceOf[ParquetFileFormat] =>
      Some(Input(l, Literal.TrueLiteral))
    case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => input(child)
    case Filter(cond, child) if safe(cond) =>
      input(child).map(i => i.copy(predicate = And(i.predicate, cond)))
    case j @ Join(left, right, Inner, Some(cond), JoinHint.NONE) if safe(cond) =>
      for {
        l <- input(left)
        r <- input(right)
        if l.base.outputSet.intersect(r.base.outputSet).isEmpty
      } yield Input(j.copy(left = l.base, right = r.base), And(l.predicate, r.predicate))
    case _ => None
  }

  private def supported(e: Expression): Boolean = e match {
    case Alias(child, _) => supported(child)
    // Decimal optimization can already have run inside a scalar subquery.
    case c: Cast => supported(c.child)
    case d: Divide if d.right.isInstanceOf[Literal] => supported(d.left)
    case a: AggregateExpression =>
      a.mode == Complete && a.filter.isEmpty && a.aggregateFunction.children.forall {
        case _: Literal | _: Attribute | UnscaledValue(_: Attribute) => true
        case _ => false
      } && (a.aggregateFunction match {
        case _: Count | _: Sum | _: Min | _: Max | _: Average => true
        case _ => false
      })
    case _ => false
  }

  private def merge(branches: Seq[LogicalPlan]): Option[Aggregate] = {
    val aggs = branches.collect {
      case a: Aggregate if a.groupingExpressions.isEmpty && a.hint.isEmpty &&
          a.aggregateExpressions.forall(supported) => a
    }
    if (aggs.length < 2 || aggs.length != branches.length) {
      None
    } else {
      val inputs = aggs.flatMap(a => input(a.child))
      val outputs = aggs.flatMap(_.output)
      if (inputs.size != aggs.size || outputs.map(_.exprId).distinct.size != outputs.size ||
          !inputs.tail.forall(_.base.sameResult(inputs.head.base))) {
        None
      } else {
        val base = inputs.head.base
        val aligned = aggs.zip(inputs).map { case (a, i) =>
          val mapping = AttributeMap(i.base.output.zip(base.output))
          def align(e: Expression): Expression = e.transformUp {
            case attr: Attribute => mapping(attr)
          }
          val pred = align(i.predicate)
          val cols = a.aggregateExpressions.map { col =>
            align(col).transformUp {
              case ae: AggregateExpression => ae.copy(filter = Some(pred))
            }.asInstanceOf[NamedExpression]
          }
          (pred, cols)
        }
        // Keep the combined filter below the aggregate for partition and row-group pruning.
        val any = aligned.map(_._1).distinct.reduceLeft(Or)
        val filtered = PushDownPredicates(BooleanSimplification(Filter(any, base)))
        Some(Aggregate(Nil, aligned.flatMap(_._2), filtered))
      }
    }
  }

  private def branches(plan: LogicalPlan): Seq[LogicalPlan] = plan match {
    case Join(l, r, Inner | Cross, None, JoinHint.NONE) => branches(l) ++ branches(r)
    case _ => Seq(plan)
  }

  def apply(plan: LogicalPlan): LogicalPlan = plan.transformDown {
    case j @ Join(_, _, Inner | Cross, None, JoinHint.NONE) =>
      merge(branches(j)).getOrElse(j)
    case p @ Project(cols, child) if cols.forall(_.deterministic) =>
      val subs = cols.flatMap(_.collect {
        case s: ScalarSubquery if !s.isCorrelated && s.joinCond.isEmpty && s.hint.isEmpty &&
            s.plan.output.size == 1 => s
      }).distinctBy(_.exprId)
      merge(subs.map(_.plan)).filter(_.outputSet.intersect(child.outputSet).isEmpty)
        .map { agg =>
          val replacements = subs.map(_.exprId).zip(agg.output).toMap
          val source = child match {
            case _: OneRowRelation => agg
            case _ => Join(child, agg, Cross, None, JoinHint.NONE)
          }
          p.copy(child = source).transformExpressionsUp {
            case s: ScalarSubquery if replacements.contains(s.exprId) => replacements(s.exprId)
          }
        }.getOrElse(p)
  }
}
