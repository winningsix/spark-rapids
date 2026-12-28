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
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, AggregateFunction, Average, BitAndAgg, BitOrAgg, BitXorAgg, Complete, Count, Max, Min, Partial, Sum}
import org.apache.spark.sql.catalyst.optimizer.{BooleanSimplification, PushDownPredicates}
import org.apache.spark.sql.catalyst.plans.{Cross, FullOuter, Inner, JoinType, LeftAnti, LeftOuter, LeftSemi, QueryPlan, RightOuter}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, BROADCAST, Expand, Filter, Join, JoinHint, LocalRelation, LogicalPlan, OneRowRelation, Project, Union, Window, WindowGroupLimit}
import org.apache.spark.sql.catalyst.trees.TreePattern.{CAST, SCALAR_SUBQUERY}
import org.apache.spark.sql.catalyst.util.TypeUtils
import org.apache.spark.sql.execution.{FileSourceScanExec, FilterExec, ProjectExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types.{BooleanType, DateType, Decimal, DecimalType, DoubleType, IntegerType, IntegralType, LongType, StringType}

/** Share one scan and one aggregation across differently filtered branches. */
private[sql] object FuseScalarAggregates extends PredicateHelper {
  private case class Input(base: LogicalPlan, predicate: Expression)

  // Catalyst can replace a literal IN list with InSet before the fusion rule.
  // Keep the whole probe so a computed key cannot be mistaken for a
  // null-rejecting lookup on its input column in simplifyScan.
  private def membership(e: Expression): Option[Expression] = e match {
    // NOT IN preserves unknown for null keys only with a nonempty list.
    // Keep the predicate intact, including null elements, in the branch mask.
    case Not(child) => membership(child)
    case In(key, list) if list.nonEmpty && list.forall(_.isInstanceOf[Literal]) =>
      Option.when(safeIntegralValue(key))(key)
    case InSet(key, set) if set.nonEmpty => Option.when(safeIntegralValue(key))(key)
    case _ => None
  }

  private def safeIntegralValue(key: Expression): Boolean =
    // A conditional or default can match even when its input is null. Validate
    // every arm for evaluation on other branches' rows, keeping the probe intact.
    key.dataType.isInstanceOf[IntegralType] && safeValue(key)

  // Moving a predicate out of a scan can expose it to additional rows. In particular
  // casts, UDFs and arithmetic can throw, or depend on evaluation order.
  private def safe(e: Expression): Boolean = e match {
    case _: Attribute | _: Literal => true
    // COALESCE may select a null key through its default. Keep it in the
    // branch mask and out of simplifyScan's null-rejecting comparisons.
    case Coalesce(values) => values.forall(safe)
    // Integral LEAST and GREATEST also skip null operands. Their other
    // arguments can select a row even when the input column is null.
    case _: Least | _: Greatest if e.dataType.isInstanceOf[IntegralType] =>
      e.children.forall(safe)
    // SQL <> is represented as NOT over equality. Do not unwrap a
    // negated conjunction, which may select null keys.
    case Not(eq: EqualTo) => safe(eq)
    case _: And | _: Or | _: IsNotNull | _: IsNull | _: BinaryComparison =>
      e.children.forall(safe)
    case _ => membership(e).isDefined
  }

  // Orient each direct equality from build to probe, regardless of SQL operand order.
  private def lookupKey(
      term: Expression,
      left: LogicalPlan,
      right: LogicalPlan): Option[(Attribute, Attribute)] = {
    def pair(x: Attribute, y: Attribute): Option[(Attribute, Attribute)] = {
      if (left.outputSet.contains(x) && right.outputSet.contains(y)) Some(y -> x)
      else if (left.outputSet.contains(y) && right.outputSet.contains(x)) Some(x -> y)
      else None
    }

    term match {
      case EqualTo(x: Attribute, y: Attribute) => pair(x, y)
      case EqualNullSafe(x: Attribute, y: Attribute) => pair(x, y)
      case _ => None
    }
  }

  private case class Bound(column: Attribute, minimum: Boolean)
  private case class LookupConditions(
      keys: Option[Expression],
      guard: Option[Expression] = None,
      bound: Option[Bound] = None)

  // For a fixed equality tuple, x > ANY(y) is equivalent to x > min(y).
  // The same holds for inclusive comparisons and for maximum in the other
  // direction. Two inequalities could need different witnesses, so only
  // allow one term that still depends on the build row.
  private def lookupBound(term: Expression, join: Join): Option[Bound] = {
    def ordered(low: Expression, high: Expression): Option[Bound] = (low, high) match {
      case (x: Attribute, y: Attribute) if x.dataType.isInstanceOf[IntegralType] &&
          x.dataType == y.dataType =>
        lookupKey(EqualTo(x, y), join.left, join.right).map { case (key, _) =>
          Bound(key, key.semanticEquals(x))
        }
      case _ => None
    }

    term match {
      case LessThan(x, y) => ordered(x, y)
      case LessThanOrEqual(x, y) => ordered(x, y)
      case GreaterThan(x, y) => ordered(y, x)
      case GreaterThanOrEqual(x, y) => ordered(y, x)
      case _ => None
    }
  }

  private def lookupConditions(join: Join): LookupConditions = {
    val terms = join.condition.toSeq.flatMap(splitConjunctivePredicates)
    val keyed = terms.map(e => e -> lookupKey(e, join.left, join.right))
    val residual = keyed.collect { case (e, None) => e }
    if (residual.isEmpty) {
      LookupConditions(join.condition)
    } else {
      // On a match each integral build key equals its probe, including a pair of
      // nulls under <=>. A guard using only those keys and probe columns has the
      // same value for every matching duplicate.
      val mapping = AttributeMap(keyed.flatMap(_._2).filter {
        case (key, _) => key.dataType.isInstanceOf[IntegralType]
      })
      val guards = residual.map(_.transformUp {
        case a: Attribute => mapping.getOrElse(a, a)
      })
      val dependent = guards.filterNot(_.references.subsetOf(join.left.outputSet))
      val bound = dependent match {
        case Seq(term) => lookupBound(term, join)
        case _ => None
      }
      if ((dependent.isEmpty || bound.isDefined) && guards.forall(safe)) {
        LookupConditions(keyed.collect { case (e, Some(_)) => e }.reduceLeftOption(And),
          Some(guards.reduceLeft(And)), bound)
      } else {
        LookupConditions(join.condition)
      }
    }
  }

  // Keep the complete build join in the canonical source. Branch filters may
  // reference either side, so compute membership on joined rows before folding
  // duplicate keys. Require an equijoin at each step to avoid a cross product.
  private def lookupBuild(
      base: LogicalPlan,
      allowLeftOuter: Boolean = false): Boolean = base match {
    case _: LogicalRelation => true
    // input has already checked the nested equality and its build side.
    case Join(l, _, LeftSemi | LeftAnti, _, _) => lookupBuild(l, allowLeftOuter)
    // Only union masks run on the complete tuple after null extension. Keep
    // each optional lookup in place, even below a required join. input has
    // already checked its dimension and retained its filters and ON condition.
    case Join(l, _, LeftOuter, _, _) if allowLeftOuter => lookupBuild(l, allowLeftOuter)
    case Join(l, r, Inner, Some(cond), JoinHint.NONE) =>
      splitConjunctivePredicates(cond).forall(lookupKey(_, l, r).isDefined) &&
        lookupBuild(l, allowLeftOuter) && lookupBuild(r, allowLeftOuter)
    case _ => false
  }

  // Spark can infer a different range on the dimension key for every probe
  // range. A matching row has equal keys, so only discard a dimension term
  // when the probe already enforces that exact predicate on an integral key.
  private def outerDimension(
      keys: Seq[(Attribute, Attribute)],
      probe: Input,
      dimension: Input): LogicalPlan = {
    val mapping = AttributeMap(keys.filter(_._1.dataType.isInstanceOf[IntegralType]))
    val enforced = splitConjunctivePredicates(probe.predicate)
    val remaining = splitConjunctivePredicates(dimension.predicate).filterNot {
      // Ordinary equality can infer IS NOT NULL on every dimension but
      // only some probes. Keep that common filter on the build side.
      case _: IsNotNull => false
      case term =>
        term == Literal.TrueLiteral || (term.references.nonEmpty &&
          term.references.forall(mapping.contains) && enforced.exists(_.semanticEquals(
            term.transformUp { case a: Attribute => mapping(a) })))
    }
    remaining.reduceLeftOption(And).map(Filter(_, dimension.base)).getOrElse(dimension.base)
  }

  private def widensIntegral(c: Cast): Boolean =
    c.child.dataType.isInstanceOf[IntegralType] && c.dataType.isInstanceOf[IntegralType] &&
      Cast.canUpCast(c.child.dataType, c.dataType)

  // Keep each uncorrelated scalar in the branch mask as well as the combined
  // scan predicate so overlapping ranges still count independently.
  private def threshold(e: Expression): Boolean = e match {
    case s: ScalarSubquery if !s.isCorrelated && s.joinCond.isEmpty && s.hint.isEmpty &&
        s.deterministic && s.plan.output.size == 1 =>
      s.plan match {
        case a: Aggregate => a.groupingExpressions.isEmpty
        // For a filtered column lookup, retain the ScalarSubquery itself.
        // Spark returns null for no match and rejects multiple matches.
        case Project(Seq(_: Attribute), Filter(cond, relation: LogicalRelation)) =>
          safe(cond) && input(relation).isDefined
        case _ => false
      }
    // Spark can combine several bounds into one struct-valued subquery.
    case GetStructField(s: ScalarSubquery, _, _) => threshold(s)
    // A missing lookup or empty aggregate can still select rows. Keep the
    // default in each branch mask and require a non-throwing fallback.
    case Coalesce(Seq(bound, _: Literal)) => threshold(bound)
    case c: Cast if widensIntegral(c) => threshold(c.child)
    case c: Cast if c.dataType.isInstanceOf[DecimalType] &&
        (Cast.canUpCast(c.child.dataType, c.dataType) ||
          (c.evalMode == EvalMode.LEGACY && c.child.dataType.isInstanceOf[DecimalType])) =>
      // Retain scale reduction on the scalar, including legacy null on overflow.
      threshold(c.child)
    case _ => false
  }

  private def safeWithThreshold(e: Expression): Boolean = e match {
    // Inner joins infer a null check on the computed key below its projection.
    case IsNotNull(key) if shareableKey(key) => true
    // Catalyst can push a comparison into IF or CASE. Check the resulting
    // predicates in each arm without moving a conditional scalar subquery.
    case If(cond, yes, no) if !e.containsPattern(SCALAR_SUBQUERY) =>
      safe(cond) && safeWithThreshold(yes) && safeWithThreshold(no)
    case c: CaseWhen if c.dataType == BooleanType && !c.containsPattern(SCALAR_SUBQUERY) =>
      c.branches.forall { case (cond, value) => safe(cond) && safeWithThreshold(value) } &&
        c.elseValue.forall(safeWithThreshold)
    case And(l, r) => safeWithThreshold(l) && safeWithThreshold(r)
    // Keep each disjunction intact in the branch mask. Overlapping alternatives
    // contribute a row once, and a null scalar need not reject the other arm.
    case Or(l, r) => safeWithThreshold(l) && safeWithThreshold(r)
    // For <> the negation stays outside the conditional after pushdown.
    case Not(child @ (_: EqualTo | _: If | _: CaseWhen)) => safeWithThreshold(child)
    case c: BinaryComparison =>
      // Spark may widen either operand. Validate the entire value beneath
      // the cast, preserving the cast and any null defaults in the mask.
      c.children.forall { operand =>
        val value = operand match {
          case cast: Cast if widensIntegral(cast) => cast.child
          case other => other
        }
        safe(value) || safeIntegralValue(value) || threshold(value)
      }
    case _ => safe(e)
  }

  // Keep null defaults and lossless key widening inside the lookup. Comparing
  // the whole filter ensures that branches agree on the default as well.
  private def lookupProbe(key: Expression): Boolean = key match {
    case _: Attribute => true
    case Coalesce(Seq(value, _: Literal)) => lookupProbe(value)
    case c: Cast if widensIntegral(c) => lookupProbe(c.child)
    case _ => false
  }

  // Keep NOT IN intact so Spark can apply its null-aware anti join. In
  // particular, a null single key passes NOT IN only for an empty build.
  private def commonLookup(e: Expression): Boolean = e match {
    case Not(in: InSubquery) => commonLookup(in)
    case InSubquery(keys, q) if keys.nonEmpty && keys.forall(lookupProbe) =>
      !q.isCorrelated && q.joinCond.isEmpty && q.deterministic &&
        q.hint.forall(_.strategy.contains(BROADCAST))
    case _ => false
  }

  private def input(
      plan: LogicalPlan,
      allowThresholds: Boolean = false): Option[Input] = plan match {
    case l: LogicalRelation if l.relation.isInstanceOf[HadoopFsRelation] &&
        l.relation.asInstanceOf[HadoopFsRelation].fileFormat.isInstanceOf[ParquetFileFormat] =>
      Some(Input(l, Literal.TrueLiteral))
    case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
      input(child, allowThresholds)
    case Filter(cond, child) if safe(cond) || (allowThresholds && safeWithThreshold(cond)) =>
      input(child, allowThresholds).map(i => i.copy(predicate = And(i.predicate, cond)))
    // Keep the complete lookup on the scan so sameResult must match its
    // polarity, ordered probe tuple and subquery across all branches.
    case Filter(cond, relation: LogicalRelation) if allowThresholds =>
      val (lookups, filters) = splitConjunctivePredicates(cond).partition(commonLookup)
      for {
        lookup <- lookups.reduceLeftOption(And)
        if filters.forall(safeWithThreshold) && input(relation).isDefined
      } yield Input(Filter(lookup, relation), filters.reduceLeftOption(And)
        .getOrElse(Literal.TrueLiteral))
    // A semi or anti join exposes only the probe columns. Keep the entire lookup
    // (including its filters) in the plan compared by sameResult. Only the
    // probe predicates can become branch masks after the membership test.
    case j @ Join(left, right, LeftSemi | LeftAnti, Some(_), _)
        if lookupConditions(j).keys.exists { cond =>
          splitConjunctivePredicates(cond).forall(lookupKey(_, left, right).isDefined)
        } =>
      for {
        // Scalar bounds on the probe commute with membership. Keep the build
        // filters intact since they determine whether a match exists.
        l <- input(left, allowThresholds)
        r <- input(right)
        if lookupBuild(r.base) && l.base.outputSet.intersect(r.base.outputSet).isEmpty
      } yield Input(j.copy(left = l.base), l.predicate)
    // Only filters on the preserved side commute with a left outer join.
    // Keep independent dimension filters and the complete ON condition
    // in the shared input. Moving either into a mask could lose unmatched
    // rows or change the number of matches for a duplicate dimension key.
    case j @ Join(left, right, LeftOuter, Some(cond), JoinHint.NONE) if safe(cond) =>
      val keys = splitConjunctivePredicates(cond).flatMap(lookupKey(_, left, right))
      for {
        l <- if (keys.nonEmpty) input(left, allowThresholds) else None
        r <- input(right)
        if r.base.isInstanceOf[LogicalRelation]
        if l.base.outputSet.intersect(r.base.outputSet).isEmpty
      } yield Input(j.copy(left = l.base, right = outerDimension(keys, l, r)), l.predicate)
    case j @ Join(left, right, Inner, Some(cond), JoinHint.NONE) if safe(cond) =>
      for {
        l <- input(left, allowThresholds)
        r <- input(right, allowThresholds)
        if l.base.outputSet.intersect(r.base.outputSet).isEmpty
      } yield {
        val joined = j.copy(left = l.base, right = r.base)
        val predicate = And(l.predicate, r.predicate)
        // Keep the connecting equality in the shared join. Test each branch's
        // range on the actual joined pair so duplicate keys and multiple bounds
        // use the same row. This is only valid for an inner join.
        // An open-ended range can also match through IS NULL. Move the
        // entire disjunction into the mask so overlapping alternatives
        // still contribute the joined pair exactly once.
        val (bounds, common) = splitConjunctivePredicates(cond).partition { term =>
          splitDisjunctivePredicates(term).exists(lookupBound(_, j).isDefined)
        }
        if (bounds.nonEmpty && common.exists(lookupKey(_, left, right).isDefined)) {
          Input(joined.copy(condition = Some(common.reduceLeft(And))),
            bounds.foldLeft[Expression](predicate)(And))
        } else {
          Input(joined, predicate)
        }
      }
    case _ => None
  }

  private def supported(e: Expression): Boolean = e match {
    case Alias(child, _) => supported(child)
    // Decimal optimization can already have run inside a scalar subquery.
    case c: Cast => supported(c.child)
    case d: Divide if d.right.isInstanceOf[Literal] => supported(d.left)
    case a: AggregateExpression =>
      a.mode == Complete && a.filter.forall(safe) && supportedFunction(a)
    case _ => false
  }

  // Fusion can evaluate a measure on rows admitted only by another branch.
  // Keep conditionals intact (including a missing ELSE) and reject arms that
  // could throw on those extra rows, such as ANSI arithmetic or casts.
  private def safeValue(e: Expression): Boolean = e match {
    case _: Attribute | _: Literal => true
    // Spark can widen operands to a common decimal type before choosing a value.
    case c: Cast if c.dataType.isInstanceOf[DecimalType] =>
      (c.child.dataType.isInstanceOf[IntegralType] || c.child.dataType.isInstanceOf[DecimalType]) &&
        Cast.canUpCast(c.child.dataType, c.dataType) && safeValue(c.child)
    // Fixed-width buckets can be evaluated on every branch's rows. A positive
    // divisor rules out both division by zero and Long.MinValue DIV -1 overflow.
    case d: IntegralDivide if d.left.dataType == LongType => d.right match {
      case Literal(width: Long, LongType) if width > 0 => safeValue(d.left)
      case _ => false
    }
    case op: BinaryArithmetic => safeArithmetic(op, safeValue)
    // Integral LEAST and GREATEST can cap measures without overflowing.
    // They skip nulls, so keep the branch filter outside the entire expression.
    case _: Least | _: Greatest if e.dataType.isInstanceOf[IntegralType] =>
      e.children.forall(safeValue)
    // A fallback can become reachable on a row selected only by another branch.
    case Coalesce(values) => values.forall(safeValue)
    case If(cond, yes, no) => safe(cond) && safeValue(yes) && safeValue(no)
    case CaseWhen(branches, otherwise) =>
      branches.forall { case (cond, value) => safe(cond) && safeValue(value) } &&
        otherwise.forall(safeValue)
    case _ => false
  }

  // Sharing can evaluate an expression on another branch's rows or groups.
  // Keep integer operations at their original width and on the same side of
  // the aggregate. Legacy overflow wraps, while ANSI overflow can throw.
  private def safeArithmetic(
      e: BinaryArithmetic,
      valid: Expression => Boolean): Boolean = e match {
    // Bit masks cannot overflow, even in ANSI mode. Keep the original
    // operand widths and check nested expressions for throwing operations.
    case _: BitwiseAnd | _: BitwiseOr | _: BitwiseXor =>
      e.dataType.isInstanceOf[IntegralType] &&
        e.children.forall(arg => arg.isInstanceOf[Literal] || valid(arg))
    // An extra row or group can have a zero divisor. Legacy remainder
    // returns null in that case, while ANSI remainder raises an error.
    case op @ (_: Add | _: Subtract | _: Multiply | _: Remainder)
        if op.dataType.isInstanceOf[IntegralType] =>
      op.evalContext.evalMode == EvalMode.LEGACY && op.children.forall(valid)
    // Check each decimal intermediate before Spark caps its precision.
    // An extra row could overflow even if the final value fits.
    case op @ (_: Add | _: Subtract | _: Multiply) =>
      val x = op.children.head
      val y = op.children.last
      (x.dataType, y.dataType) match {
        case (l: DecimalType, r: DecimalType) if l.scale >= 0 && r.scale >= 0 =>
          val precision = op match {
            case _: Multiply => l.precision + r.precision + 1
            // Align the decimal points and reserve one digit for a carry.
            case _ => math.max(l.precision - l.scale, r.precision - r.scale) +
              math.max(l.scale, r.scale) + 1
          }
          precision <= DecimalType.MAX_PRECISION && valid(x) && valid(y)
        case _ => false
      }
    case _ => false
  }

  private def supportedFunction(a: AggregateExpression): Boolean =
    a.aggregateFunction.children.forall {
      case UnscaledValue(_: Attribute) => true
      case value if safeValue(value) => true
      // Boolean aggregates can evaluate their predicate on other branches'
      // rows. Apply the same non-throwing checks as for branch filters.
      case predicate if predicate.dataType == BooleanType => safe(predicate)
      case _ => false
    } && (a.aggregateFunction match {
      case _: Count | _: Sum | _: Min | _: Max | _: Average => true
      case _: BitAndAgg | _: BitOrAgg | _: BitXorAgg => true
      case _ => false
    })

  // A grouped condition can depend on filtered measures, but never on a
  // raw input column. Check both arms even when a condition looks constant.
  private def groupedCondition(e: Expression): Boolean = e match {
    case _: And | _: Or => e.children.forall(groupedCondition)
    case _: BinaryComparison | _: IsNull | _: IsNotNull => e.children.forall(groupedValue)
    case _ => groupedValue(e)
  }

  private def groupedValue(e: Expression): Boolean = e match {
    case _: Literal => true
    // Spark widens MIN/MAX when the other arm is a decimal SUM.
    case c: Cast if c.child.dataType.isInstanceOf[DecimalType] &&
        c.dataType.isInstanceOf[DecimalType] && Cast.canUpCast(c.child.dataType, c.dataType) =>
      groupedMeasure(c.child)
    case _ => groupedMeasure(e)
  }

  // Compute the result after aggregation. A group admitted only by another
  // branch still evaluates this expression before the missing side is nulled.
  private def groupedMeasure(e: Expression): Boolean = e match {
    // DecimalAggregates may have optimized a scalar subquery before its
    // parent. Keep the decimal conversion around the masked unscaled sum.
    case d: MakeDecimal => d.child match {
      case a: AggregateExpression if a.aggregateFunction.isInstanceOf[Sum] =>
        !a.isDistinct && supported(a)
      case _ => false
    }
    // Keep division above both filtered totals. A zero denominator (including
    // an empty filtered count) yields null in legacy mode but can throw in ANSI.
    case d: Divide if d.dataType == DoubleType && d.evalContext.evalMode == EvalMode.LEGACY =>
      d.children.forall {
        case c: Cast if c.child.dataType.isInstanceOf[IntegralType] => groupedMeasure(c.child)
        case _ => false
      }
    case op: BinaryArithmetic => safeArithmetic(op, groupedMeasure)
    // Each alternative has its own FILTER. A literal default applies to
    // an existing group with no matching measures, never to a missing group.
    // LEAST and GREATEST also skip nulls. Compare the filtered results,
    // even when only one operand received rows in this group.
    case _: Least | _: Greatest if e.dataType.isInstanceOf[IntegralType] =>
      e.children.forall(groupedValue)
    case Coalesce(values) => values.forall(groupedValue)
    case If(cond, yes, no) => groupedCondition(cond) && groupedValue(yes) && groupedValue(no)
    case CaseWhen(branches, otherwise) =>
      branches.forall { case (cond, value) => groupedCondition(cond) && groupedValue(value) } &&
        otherwise.forall(groupedValue)
    case ae: AggregateExpression => !ae.isDistinct && supported(ae)
    case _ => false
  }

  private def isCompound(col: Expression): Boolean = col match {
    case Alias(d: Divide, _) if !d.right.isInstanceOf[Literal] => true
    case Alias(_: Least | _: Greatest, _) => true
    case Alias(_: BitwiseAnd | _: BitwiseOr | _: BitwiseXor, _) => true
    case Alias(_: Add | _: Subtract | _: Multiply | _: Remainder, _) => true
    case Alias(_: Coalesce | _: If | _: CaseWhen, _) => true
    case _ => false
  }

  private def eligible(a: Aggregate, summary: Boolean = false): Boolean =
    a.groupingExpressions.isEmpty && a.hint.isEmpty && a.aggregateExpressions.nonEmpty &&
      a.aggregateExpressions.forall {
        case Alias(_: Literal, _) => summary
        case col @ Alias(value, _) if summary || isCompound(col) => groupedMeasure(value)
        case col => supported(col)
      }

  // For comparison only. Both join types expose the same probe columns.
  // The branch mask below accounts for the filter and membership test.
  private def lookupSource(join: Join, build: Input): Join =
    join.copy(left = summarySource(join.left), right = summarySource(build.base),
      joinType = LeftSemi, condition = lookupConditions(join).keys.map(_.transformUp {
        case EqualTo(x, y) => EqualNullSafe(x, y)
      }))

  private def shareInputs(bases: Seq[LogicalPlan]): Option[(LogicalPlan, Seq[Expression])] = {
    if (bases.tail.forall(_.sameResult(bases.head))) {
      Some(bases.head -> bases.map(_ => Literal.TrueLiteral))
    } else if (bases.exists(_.isInstanceOf[Project])) {
      // Compare computed keys independently of the membership tests below them.
      // The shared child keeps the first branch's attributes and adds the lookup
      // masks and bounds needed to distinguish rows from different branches.
      val projects = bases.collect { case p: Project => p }
      val shapes = projects.map(p => p.copy(child = LocalRelation(p.child.output)))
      for {
        first <- projects.headOption
        if projects.size == bases.size && shapes.tail.forall(_.sameResult(shapes.head))
        (child, masks) <- shareInputs(projects.map(_.child))
        extra = child.output.filterNot(first.child.outputSet.contains)
        shared = Project(first.projectList ++ extra, child)
        if shared.resolved && masks.forall(_.references.subsetOf(shared.outputSet))
      } yield shared -> masks
    } else {
      shareLookups(bases).orElse(shareJoinedProbes(bases))
    }
  }

  // Membership tests can sit below several common dimension joins. Check
  // each enclosing join independently, then carry the probe masks back up
  // through every matching row, including duplicates and unmatched probes.
  private def shareJoinedProbes(
      bases: Seq[LogicalPlan]): Option[(LogicalPlan, Seq[Expression])] = {
    val joins = bases.collect { case j @ Join(_, _, Inner | LeftOuter, _, JoinHint.NONE) => j }
    // Compare ON expressions by input position before adding any mask columns.
    // An outer join must keep its entire right input unchanged. Filtering a
    // matched row afterwards cannot reconstruct a null-extended dimension row.
    val enclosing = joins.map { j =>
      j.copy(left = LocalRelation(j.left.output),
        right = if (j.joinType == Inner) LocalRelation(j.right.output) else j.right)
    }
    if (joins.size != bases.size || !enclosing.tail.forall(_.sameResult(enclosing.head))) {
      None
    } else for {
      (left, leftMasks) <- shareInputs(joins.map(_.left))
      (right, rightMasks) <- shareInputs(joins.map(_.right))
      if left.outputSet.intersect(right.outputSet).isEmpty
    } yield {
      // A joined row belongs to a branch only when both inputs qualify
      // for that same branch. Preserve duplicates from either input.
      val masks = leftMasks.zip(rightMasks).map {
        case (Literal.TrueLiteral, r) => r
        case (l, Literal.TrueLiteral) => l
        case (l, r) => And(l, r)
      }
      joins.head.copy(left = left, right = right) -> masks
    }
  }

  // Differently filtered semi or anti joins can share a lookup if their unfiltered
  // inputs and equality keys agree. Accumulate one bit per branch per key so
  // duplicate lookup rows never multiply the probe rows, even across filters.
  private def shareLookups(bases: Seq[LogicalPlan]): Option[(LogicalPlan, Seq[Expression])] = {
    // A membership test can sit below further inner joins. Compare the entire
    // join tree with the lookup chain normalized. All other joins and
    // output positions must still agree across branches.
    case class Lookup(root: LogicalPlan, join: Join, right: Input) {
      def replace(plan: LogicalPlan): LogicalPlan = root.transformDown {
        case j: Join if j eq join => plan
      }
      // Earlier membership tests preserve probe columns and can be absent
      // from some branches. Compare the current keys and build independently.
      // The recursive shareInputs call below validates the earlier tests and
      // supplies their per-branch masks before we combine the results.
      private def probeSource(plan: LogicalPlan): LogicalPlan = plan match {
        case Join(left, _, LeftSemi | LeftAnti, _, _) => probeSource(left)
        case other => other
      }
      lazy val normalized: LogicalPlan =
        replace(lookupSource(join, right).copy(left = probeSource(join.left)))
      val conditions = lookupConditions(join)
      val comparisons = conditions.keys.toSeq.flatMap(splitConjunctivePredicates)

      def buildKeys(build: LogicalPlan, nullSafe: Boolean): AttributeSet = {
        val mapping = AttributeMap(right.base.output.zip(build.output))
        val refs = comparisons.filter(_.isInstanceOf[EqualNullSafe] == nullSafe)
          .flatMap(_.references).filter(right.base.outputSet.contains)
        AttributeSet(refs.map(mapping(_)))
      }
    }
    val byBranch = bases.map { root =>
      root.collectFirst {
        case j @ Join(_, _, LeftSemi | LeftAnti, _, _) => j
      }.flatMap { j =>
        input(j.right).filter(r => j.left.outputSet.intersect(r.base.outputSet).isEmpty)
          .map(r => Lookup(root, j, r))
      }
    }
    val lookups = byBranch.flatten
    lookups.headOption.flatMap { head =>
      val first = head.join
      val build = head.right.base
      // Group once per complete build tuple, even when a key is used twice.
      val keys = build.output.filter(head.conditions.keys.get.references.contains)
      // A summary without a membership test needs every probe, including
      // null keys and rows missing from the build. Keep that branch in
      // the recursive probe comparison so each earlier lookup also retains
      // unmatched rows. Never bypass an enclosing join.
      val mixed = lookups.size != bases.size
      val compatible = !mixed || bases.zip(byBranch).forall {
        case (base, None) => base.isInstanceOf[LogicalRelation]
        case (base, Some(b)) => base eq b.join
      }
      if (!compatible || lookups.size > Integer.SIZE ||
          keys.isEmpty || !keys.forall(_.dataType.isInstanceOf[IntegralType]) ||
          !lookups.tail.forall(_.normalized.sameResult(head.normalized))) {
        None
      } else for {
        (probe, prior) <- shareInputs(bases.zip(byBranch).map {
          case (base, lookup) => lookup.fold(base)(_.join.left)
        })
        if probe.outputSet.intersect(build.outputSet).isEmpty
        (rows, nested) <- shareInputs(lookups.map(_.right.base))
      } yield {
        // A build row must pass both its filter and its nested membership
        // test in the same branch before we combine duplicate keys.
        // Match nulls on a key if any branch needs them. For ordinary
        // equality a null build key must never set that branch's bit. This
        // also preserves unmatched null probes in anti joins.
        val nullableKeys = AttributeSet(lookups.flatMap(_.buildKeys(build, nullSafe = true)))
        val probeKeys = AttributeMap(first.left.output.zip(probe.output))
        val condition = head.conditions.keys.map(_.transformUp {
          case eq: EqualTo if eq.references.exists(nullableKeys.contains) =>
            EqualNullSafe(eq.left, eq.right)
          case a: Attribute if mixed => probeKeys.getOrElse(a, a)
        })
        val bits = lookups.indices.map(i => Literal(1 << i))
        val candidates = lookups.zip(nested).map {
          case (branch, matched) =>
            val mapping = AttributeMap(branch.right.base.output.zip(build.output))
            val aligned = branch.right.predicate.transformUp { case a: Attribute => mapping(a) }
            val keep = if (matched == Literal.TrueLiteral) aligned else And(aligned, matched)
            val rejectNulls = branch.buildKeys(build, nullSafe = false).intersect(nullableKeys)
            val valid = rejectNulls.foldLeft(keep)((pred, key) => And(pred, IsNotNull(key)))
            // Only rows that qualify for this branch can supply its extremum.
            val limit = branch.conditions.bound.map { bound =>
              val column = mapping(bound.column)
              val selected = If(valid, column, Literal.create(null, column.dataType))
              val agg = if (bound.minimum) Min(selected) else Max(selected)
              Alias(agg.toAggregateExpression(), "_lookup_bound")()
            }
            valid -> limit
        }
        val limits = candidates.flatMap(_._2)
        val flags = candidates.zip(bits).map { case ((valid, _), bit) =>
          If(valid, bit, Literal(0))
        }
        val value = flags.reduceLeft[Expression](BitwiseOr)
        val mask = Alias(BitOrAgg(value).toAggregateExpression(), "_lookup_mask")()
        val lookup = Filter(Not(EqualTo(mask.toAttribute, Literal(0))),
          Aggregate(keys, keys ++ limits :+ mask, rows))
        // Keep the build keys private so they cannot clash with attributes
        // introduced by a later join. Only masks and bounds travel with probes.
        // Test the mask, since a matched build key may itself be null.
        // Use the outer join's nullable output and treat a missing mask as zero.
        val keepUnmatched = mixed || lookups.exists(_.join.joinType == LeftAnti)
        // A chain of semi and anti joins exposes the same probe columns at
        // every step. Carry earlier masks through each lookup and require
        // every test for the *same* branch to pass on the probe row.
        val joined = first.copy(left = probe, right = lookup,
          condition = condition,
          joinType = if (keepUnmatched) LeftOuter else Inner)
        val flagsOut = joined.output.last
        val found = if (keepUnmatched) Coalesce(Seq(flagsOut, Literal(0))) else flagsOut
        val payload = joined.output.takeRight(limits.size + 1)
        val outputs = AttributeMap(payload.map(a => a -> a))
        val matches = lookups.indices.map { i =>
          val branch = lookups(i)
          val bit = bits(i)
          val expected = if (branch.join.joinType == LeftAnti) Literal(0) else bit
          val test = EqualTo(BitwiseAnd(found, bit), expected)
          // FALSE and UNKNOWN both prevent a match, so an anti join keeps
          // the probe in either case, even when the lookup contains its key.
          branch.conditions.guard.fold[Expression](test) { guard =>
            val limit = branch.conditions.bound.zip(candidates(i)._2).map {
              case (bound, alias) => bound.column -> outputs(alias.toAttribute)
            }
            val mapping = AttributeMap(branch.join.left.output.zip(probe.output) ++ limit)
            If(guard.transformUp { case a: Attribute => mapping(a) }, test,
              Literal(branch.join.joinType == LeftAnti))
          }
        }
        // Only branches with this lookup consume a bit. Earlier masks
        // remain indexed by the full branch list, including bare probes.
        val tests = matches.iterator
        val filters = byBranch.zip(prior).map {
          case (None, previous) => previous
          case (Some(_), Literal.TrueLiteral) => tests.next()
          case (Some(_), previous) => And(previous, tests.next())
        }
        head.replace(Project(probe.output ++ payload, joined)) -> filters
      }
    }
  }

  // A positive membership test in each conjunction can prove that the
  // branches are disjoint, even for interleaved sets. Only compare literal
  // values of the same integral key. NULL in an IN list never matches.
  private def disjointLists(masks: Seq[Expression]): Option[Seq[(Expression, Expression)]] = {
    val groups = masks.flatMap { mask =>
      splitConjunctivePredicates(mask).collectFirst {
        case test @ EqualTo(a: Attribute, l: Literal)
            if a.dataType.isInstanceOf[IntegralType] && a.dataType == l.dataType =>
          (a, Set(l.value), mask -> test)
        case test @ In(a: Attribute, list) if membership(test).isDefined &&
            list.forall(_.dataType == a.dataType) =>
          (a, list.collect { case l: Literal => l.value }.toSet, mask -> test)
        case test @ InSet(a: Attribute, values) if membership(test).isDefined =>
          (a, values, mask -> test)
      }
    }
    val seen = scala.collection.mutable.HashSet.empty[Any]
    Option.when(groups.size == masks.size && groups.forall { case (key, values, _) =>
      key.semanticEquals(groups.head._1) && values.forall(v => v == null || seen.add(v))
    }) {
      groups.map(_._3)
    }
  }

  private case class Interval(lower: BigInt, end: BigInt, test: Expression, mask: Expression)

  // Normalize strict bounds only for planning. BigInt avoids
  // wrapping at Long.MinValue and Long.MaxValue. For compact decimals the
  // literal and key must have the same scale, so one step is one unscaled
  // unit. Keep the original typed comparison for execution on the GPU.
  private def interval(key: Attribute, mask: Expression): Option[Interval] = {
    val bounds = splitConjunctivePredicates(mask).collect {
      case c: BinaryComparison if c.left.semanticEquals(key) &&
          c.right.dataType == key.dataType => c
    }.flatMap { c =>
      c.right match {
        case Literal(n: Number, _) => Some(c -> BigInt(n.longValue()))
        case Literal(d: Decimal, _) => Some(c -> BigInt(d.toUnscaledLong))
        case _ => None
      }
    }
    val lower = bounds.collectFirst {
      case (_: GreaterThan, n) => n + 1
      case (_: GreaterThanOrEqual, n) => n
    }
    val upper = bounds.collectFirst {
      case (c: LessThan, n) => (n - 1, c)
      case (c: LessThanOrEqual, n) => (n, c)
    }
    // A missing upper bound becomes the ELSE arm when bucketing disjoint ranges.
    Option.when(lower.isDefined || upper.isDefined) {
      Interval(lower.getOrElse(BigInt(Long.MinValue)),
        upper.map(_._1).getOrElse(BigInt(Long.MaxValue)),
        upper.map(_._2).getOrElse(Literal.TrueLiteral), mask)
    }
  }

  // Each pair of branches must be separated on at least one key. For example,
  // price bands can overlap if the quantity bands for that pair are disjoint.
  // In that case use the complete mask to identify the matching row.
  private def disjointBoxes(intervals: Seq[Seq[Option[Interval]]]): Boolean = {
    intervals.size > 1 && intervals.head.indices.forall { i =>
      (0 until i).forall { j =>
        intervals.exists { bounds =>
          (bounds(i), bounds(j)) match {
            case (Some(a), Some(b)) => a.end < b.lower || b.end < a.lower
            case _ => false
          }
        }
      }
    }
  }

  private def disjointGroups(
      masks: Seq[Expression]): Option[Seq[(Expression, Expression)]] = {
    val keys = masks.flatMap(splitConjunctivePredicates).collect {
      case c: BinaryComparison if c.right.isInstanceOf[Literal] => c.left
    }.collect {
      case a: Attribute if compactNumericKey(a) => a
    }.distinct
    val intervals = keys.map(key => masks.map(interval(key, _)))
    val ranges = intervals.iterator.map(_.flatten.sortBy(_.lower)).find { rs =>
      rs.size == masks.size && rs.forall(r => r.lower <= r.end) &&
        rs.zip(rs.tail).forall { case (left, right) => left.end < right.lower }
    }
    // Prefer a single separating test when possible.
    ranges.map(_.map(r => r.mask -> r.test)).orElse(disjointLists(masks))
      .orElse(Option.when(disjointBoxes(intervals))(masks.map(m => m -> m)))
  }

  // A filtered DISTINCT alongside ordinary measures normally expands every row
  // into two groups and maintains one set of buffers per predicate. For disjoint
  // ranges or lists, aggregate by group ID and pivot just the resulting totals.
  private def rangeTotals(
      filters: Seq[Expression],
      columns: Seq[NamedExpression],
      filtered: LogicalPlan,
      grouping: Seq[Attribute] = Nil): Option[Aggregate] = {
    val masks = filters.distinct
    disjointGroups(masks).flatMap { ordered =>
      // Reuse only measures requested in every group. Keep casts and decimal
      // average scaling above the pivot, including on empty input.
      val measures = columns.flatMap(_.collect { case a: AggregateExpression => a })
      val functions = measures.map(a => (a.aggregateFunction, a.isDistinct)).distinct
      val distinct = functions.collect { case (f, true) => f }
      val repeated = filters.zip(measures).groupMap(_._1)(_._2).values.forall { group =>
        group.map(a => (a.aggregateFunction, a.isDistinct)).distinct.size == functions.size
      }
      Option.when(measures.size == columns.size && repeated &&
          distinct.size == 1 && distinct.head.isInstanceOf[Count] &&
          functions.forall {
            case (_: Count, _) => true
            case (a: Average, false) => a.child.dataType.isInstanceOf[DecimalType] ||
              a.child.isInstanceOf[UnscaledValue]
            case _ => false
          }) {
        val byMask = ordered.map(_._1).zipWithIndex.map { case (mask, i) =>
          mask -> Literal(i)
        }.toMap
        // Global totals already excluded unmatched rows. With GROUP BY, a key may
        // have no qualifying rows at all. Keep a null bucket for those rows so the
        // pivot still emits that key with zero counts and null averages.
        val bucket = if (grouping.isEmpty) {
          val cases = ordered.init.map { case (mask, test) => test -> byMask(mask) }
          CaseWhen(cases, Some(byMask(ordered.last._1)))
        } else {
          CaseWhen(masks.map(mask => mask -> byMask(mask)))
        }
        val branch = Alias(bucket, "_range_id")()
        val id = branch.toAttribute
        val inputs = Project(filtered.output :+ branch, filtered)
        val totals = functions.map { case (f, distinct) =>
          // Collapse unmatched distinct values to one null tuple per key before
          // the shuffle. The same mask keeps them out of decimal average sums.
          val measure = if (grouping.nonEmpty && (distinct || f.isInstanceOf[Average])) {
            val args = f.children.map(v => If(IsNotNull(id), v, Literal.create(null, v.dataType)))
            f.withNewChildren(args).asInstanceOf[AggregateFunction]
          } else f
          Alias(measure.toAggregateExpression(isDistinct = distinct, filter = None), "_total")()
        }
        val keys = grouping :+ id
        val grouped = Aggregate(keys, keys ++ totals, inputs)
        val byFunction = functions.zip(totals.map(_.toAttribute)).toMap
        val results = columns.zip(filters).map { case (col, mask) =>
          col.transformUp {
            case a: AggregateExpression =>
              val value = byFunction((a.aggregateFunction, a.isDistinct))
              val result = Max(value).toAggregateExpression(isDistinct = false,
                filter = Some(EqualTo(id, byMask(mask))))
              if (a.aggregateFunction.isInstanceOf[Count]) {
                Coalesce(Seq(result, Literal(0L)))
              } else result
          }.asInstanceOf[NamedExpression]
        }
        Aggregate(grouping, grouping ++ results, grouped)
      }
    }
  }

  // SQL FILTER clauses can express the same disjoint summaries in a single
  // aggregate. Only discard rows rejected by every measure for global totals.
  // Cumulative thresholds can also share a tuple aggregate with ordinary measures.
  private def filteredTotals(a: Aggregate): Option[Aggregate] = {
    // COUNT, AVG and SUM ignore nulls. A conditional argument with a null
    // fallback therefore has the same effect as a FILTER, even for DISTINCT.
    // Only use this form if the whole aggregate can share the range grouping.
    val grouping = a.groupingExpressions.collect {
      case key: Attribute if compactNumericKey(key) => key
    }
    val columns = a.aggregateExpressions.drop(grouping.size).map {
      case col @ Alias(e @ AggregateExpression(f, Complete, _, None, _), _)
          if f.children.size == 1 && (f.isInstanceOf[Count] || f.isInstanceOf[Average] ||
            (e.isDistinct && f.isInstanceOf[Sum])) =>
        distinctField(f.children.head) match {
          case Some((value, Some(mask))) =>
            val measure = f.withNewChildren(Seq(value)).asInstanceOf[AggregateFunction]
            col.withNewChildren(Seq(e.copy(aggregateFunction = measure, filter = Some(mask))))
              .asInstanceOf[NamedExpression]
          case _ => col
        }
      case col => col
    }
    val filters = columns.collect {
      case Alias(e @ AggregateExpression(_, Complete, _, Some(mask), _), _)
          if supported(e) => mask
    }
    val masks = filters.distinct
    if (grouping.size == a.groupingExpressions.size &&
        a.aggregateExpressions.startsWith(grouping) && input(a.child).isDefined) {
      val ranged = if (masks.size >= 2 && filters.size == columns.size) {
        val source = if (grouping.isEmpty) Filter(masks.reduceLeft(Or), a.child) else a.child
        rangeTotals(filters, columns, source, grouping)
      } else None
      ranged.orElse(conditionalDistinct(columns, grouping, a.child))
    } else None
  }

  // For predicates that cannot be summarized by extrema, encode each
  // match in one bit. OR across duplicate tuples preserves a separate
  // existence test per predicate, even when the matching rows differ.
  private def tupleFlags(masks: Seq[Expression]): Expression = {
    require(masks.size <= Integer.SIZE)
    val bits = masks.zipWithIndex.map { case (mask, i) => mask -> Literal(1 << i) }
    val flags = bits.map { case (mask, bit) => If(mask, bit, Literal(0)) }
    flags.reduceLeft[Expression](BitwiseOr)
  }

  private def tupleMask(
      masks: Seq[Expression],
      flags: Expression): (Seq[Alias], Map[Expression, Expression]) = {
    val matches = Alias(BitOrAgg(flags).toAggregateExpression(), "_tuple_mask")()
    val tests = masks.zipWithIndex.map { case (mask, i) =>
      val bit = Literal(1 << i)
      mask -> EqualTo(BitwiseAnd(matches.toAttribute, bit), bit)
    }
    (Seq(matches), tests.toMap)
  }

  // Independent keys cannot roll up to one another. Expand once per key
  // instead of once per conditional argument list. The branch id keeps
  // padded keys separate from longer keys with real null fields.
  private def independentTotals(
      columns: Seq[NamedExpression],
      grouping: Seq[Attribute],
      child: LogicalPlan,
      ordinary: Seq[NamedExpression],
      tuples: Seq[Seq[Attribute]],
      masks: Seq[Expression]): Aggregate = {
    val flags = Alias(tupleFlags(masks), "_row_mask")()
    val extra = ordinary.flatMap(_.references).distinct.filterNot(grouping.contains)
    val input = Project((grouping ++ tuples.flatten ++ extra).distinct :+ flags, child)
    val id = AttributeReference("_tuple_id", IntegerType, nullable = false)()
    val slots = tuples.last.map(a => a.newInstance().withNullability(true))
    val keys = grouping ++ slots :+ id
    val rows = tuples.zipWithIndex.map { case (fields, i) =>
      val padding = slots.drop(fields.size).map(a => Literal.create(null, a.dataType))
      (grouping ++ fields ++ padding :+ Literal(i) :+ flags.toAttribute) ++ extra
    }
    val expanded = Expand(rows, (keys :+ flags.toAttribute) ++ extra, input)
    val (buffers, filters) = tupleMask(masks, flags.toAttribute)
    // Every input row appears once in branch zero, even when the key is null.
    // Compute ordinary partials there without expanding an extra branch.
    val first = EqualTo(id, Literal(0))
    val partials = ordinary.map { col =>
      col.newInstance().transformUp {
        case a: AggregateExpression =>
          a.copy(filter = Some(a.filter.map(And(first, _)).getOrElse(first)))
      }.asInstanceOf[NamedExpression]
    }
    val grouped = Aggregate(keys, keys ++ buffers ++ partials, expanded)
    val byId = ordinary.map(_.exprId).zip(partials).toMap
    val totals = columns.map { col =>
      col.transformUp {
        case a: AggregateExpression if !a.isDistinct =>
          reducePartial(byId(col.exprId).toAttribute, Some(a.aggregateFunction))
        case a @ AggregateExpression(f, _, true, _, _) =>
          val args = f.children
          val branch = EqualTo(id, Literal(tuples.indexOf(args)))
          // All supported functions ignore a null first slot. Only tuple
          // counts need to check additional fields, excluding padding.
          val complete = slots.slice(1, args.size).map(IsNotNull(_))
          val valid = (complete ++ a.filter.map(filters)).foldLeft[Expression](branch)(And)
          // The branch already contains one row per distinct value. Preserve
          // the original sum or average mode and its result type.
          val unary = f match {
            case _: Count => Count(Seq(slots.head))
            case sum: Sum => sum.copy(child = slots.head)
            case avg: Average => avg.copy(child = slots.head)
          }
          a.copy(aggregateFunction = unary, isDistinct = false, filter = Some(valid))
      }.asInstanceOf[NamedExpression]
    }
    Aggregate(grouping, grouping ++ totals, grouped)
  }

  private def conditionalDistinct(
      measures: Seq[NamedExpression],
      grouping: Seq[Attribute],
      child: LogicalPlan): Option[Aggregate] = {
    val columns = measures.map {
      case col @ Alias(e @ AggregateExpression(Count(args), Complete, true, filter, _), _)
          if args.size > 1 && args.size <= 3 && filter.forall(safe) =>
        // A multi-column COUNT ignores the entire tuple if any field is null.
        // All conditional fields must therefore pass on the same input row.
        val fields = args.flatMap(distinctField)
        val conditions = fields.flatMap(_._2)
        if (fields.size == args.size && conditions.nonEmpty) {
          val mask = (filter.toSeq ++ conditions).distinct.reduceLeft(And)
          val count = e.copy(aggregateFunction = Count(fields.map(_._1)), filter = Some(mask))
          col.withNewChildren(Seq(count)).asInstanceOf[NamedExpression]
        } else col
      case col => col
    }
    val distinct = columns.collect {
      case Alias(AggregateExpression(Count(args), Complete, true, filter, _), _)
          if args.nonEmpty && args.size <= 3 &&
            args.forall(e => e.isInstanceOf[Attribute] && compactNumericKey(e)) =>
        args.map(_.asInstanceOf[Attribute]) -> filter
    }
    // Each distinct decimal contributes at most once. For precision p, even
    // all positive unscaled values sum to less than 10^(2p), and the same
    // bound holds for negative values. Spark gives SUM p + 10 digits, so
    // regrouping cannot overflow any partial sum when p <= 10.
    def canRegroup(s: Sum): Boolean = s.child.dataType match {
      case d: DecimalType => d.precision <= 10
      case _: IntegralType => s.evalContext.evalMode == EvalMode.LEGACY
      case _ => false
    }
    val sums = columns.collect {
      case Alias(AggregateExpression(s: Sum, Complete, true, filter, _), _)
          if s.child.isInstanceOf[Attribute] && canRegroup(s) =>
        Seq(s.child.asInstanceOf[Attribute]) -> filter
    }
    // Spark may average unscaled decimals using a double accumulator. At
    // precision 8 even the sum of every distinct positive value is below
    // 10^16 / 2 < 2^53. Negative values have the same bound, so any order
    // of partial sums is exact. Keep Spark's original division and rounding.
    def exactAverage(key: Attribute): Boolean = key.dataType match {
      case d: DecimalType => d.precision <= 8
      case _ => false
    }
    val averages = columns.collect {
      case Alias(AggregateExpression(Average(key: Attribute, _), Complete, true, filter, _), _)
          if exactAverage(key) =>
        Seq(key) -> filter
    }
    val measuresByKey = distinct ++ sums ++ averages
    // Compute extrema only over rows satisfying the common conjuncts. This
    // keeps the guard and each bound on the same row without filtering out
    // rows needed by ordinary measures or an unfiltered distinct count.
    val masks = measuresByKey.flatMap(_._2).distinct
    val terms = masks.map(splitConjunctivePredicates)
    val common = if (terms.size >= 2) terms.reduceLeft(_ intersect _) else Seq.empty
    val guard = common.reduceLeftOption(And)
    // A predicate on the tuple keys has the same truth value on every
    // row of the tuple. Different counts can therefore test different key
    // predicates after sharing the same extrema. Keep at least one bound
    // to witness a row passing the common guard, even for an all-key mask.
    val tupleKeys = AttributeSet(grouping ++ measuresByKey.flatMap(_._1))
    val remaining = masks.zip(terms).flatMap { case (mask, parts) =>
      val rest = parts.diff(common)
      val (fixed, varying) = rest.partition { term =>
        term.references.subsetOf(tupleKeys) && safe(term)
      }
      val (predicates, bounds) = if (varying.nonEmpty) {
        (fixed, varying)
      } else {
        (fixed.dropRight(1), fixed.takeRight(1))
      }
      bounds.reduceLeftOption(And).map(bound => mask -> (predicates, bound))
    }.toMap
    // Different rows can witness different alternatives, but never split
    // a remaining conjunction into independent extrema.
    val tests = masks.flatMap(remaining.get).flatMap { case (_, bound) =>
      splitDisjunctivePredicates(bound)
    }.distinct
    val bounds = tests.collect {
      case test @ LessThan(key: Attribute, _: Literal) => test -> Min(key)
      case test @ LessThanOrEqual(key: Attribute, _: Literal) => test -> Min(key)
      case test @ GreaterThan(key: Attribute, _: Literal) => test -> Max(key)
      case test @ GreaterThanOrEqual(key: Attribute, _: Literal) => test -> Max(key)
    }
    // Ordinary measures see all rows, including duplicates and null tuple keys.
    // Only use functions whose partial results can be reduced exactly again.
    val ordinary = columns.filter(col => ordinaryMeasure(col).isDefined && supported(col))
    val extrema = bounds.map(_._2).distinct
    val tuples = measuresByKey.map(_._1).distinct.sortBy(_.size)
    tuples.lastOption match {
      case Some(values) if tuples.zip(tuples.tail).forall { case (small, large) =>
          small.size < large.size && small.forall(large.contains)
        } &&
          masks.size >= 2 && masks.forall(safe) &&
          ordinary.size + measuresByKey.size == columns.size =>
        val keys = (grouping ++ values).distinct
        // Prefer a shared minimum or maximum when each alternative is a
        // simple threshold. A bounded interval needs a single row witnessing
        // both ends, so use a bit for the entire predicate in that case.
        val (buffers, filters) = if (remaining.size == masks.size &&
            bounds.size == tests.size && ordinary.size + extrema.size <= maxMeasures &&
            extrema.forall(e => compactNumericKey(e.child))) {
          // Even a grouping key needs a filtered buffer when a guard can
          // exclude every row of the tuple, leaving a null extremum.
          val limits = extrema.filterNot(e => guard.isEmpty && keys.contains(e.child)).map { e =>
            e -> Alias(e.toAggregateExpression().copy(filter = guard), "_tuple_bound")()
          }
          val attributes = limits.toMap
          val replacements = bounds.map { case (test, extreme) =>
            (test: Expression) -> attributes.get(extreme).map(_.toAttribute).getOrElse(test.left)
          }.toMap
          val predicates = remaining.map { case (mask, (fixed, testBound)) =>
            val bound = testBound.transformUp {
              case test: BinaryComparison =>
                test.withNewChildren(Seq(replacements(test), test.right))
            }
            mask -> fixed.foldRight(bound)(And)
          }
          (limits.map(_._2), predicates)
        } else {
          tupleMask(masks, tupleFlags(masks))
        }
        val partials = ordinary.map(_.newInstance())
        val grouped = Aggregate(keys, keys ++ partials ++ buffers, child)
        val byId = ordinary.map(_.exprId).zip(partials).toMap
        val results = columns.map { col =>
          col.transformUp {
            case a: AggregateExpression if !a.isDistinct =>
              reducePartial(byId(col.exprId).toAttribute, Some(a.aggregateFunction))
            case a @ AggregateExpression(f @ (_: Sum | _: Average), _, true, _, _)
                if tuples.size > 1 =>
              // The unary value is the narrow key. Count witnesses across its
              // wider tuples, including tuples with null secondary fields.
              Count(f.children).toAggregateExpression(
                isDistinct = false, filter = a.filter.map(filters))
            case a @ AggregateExpression(_: Sum | _: Average, _, true, _, _) =>
              a.copy(isDistinct = false, filter = a.filter.map(filters))
            case a @ AggregateExpression(Count(args), _, true, _, _) =>
              // Keep the GPU count unary. Check the other fields here so
              // incomplete tuples still contribute to ordinary measures.
              val filter = a.filter.map(filters)
              val valid = filter.toSeq ++ args.tail.map(IsNotNull(_))
              Count(Seq(args.head)).toAggregateExpression(
                isDistinct = false, filter = valid.reduceLeftOption(And))
          }.asInstanceOf[NamedExpression]
        }
        // Roll up (x, y, z) to (x, y) and then x. At each level, count
        // a matching key once and add counts for already distinct wider
        // tuples. Nulls in discarded fields do not invalidate narrower keys.
        val (input, totals) = tuples.init.reverse.foldLeft((grouped, results)) {
          case ((source, measures), narrow) =>
            val rollupKeys = (grouping ++ narrow).distinct
            val partialCounts = measures.map(_.newInstance())
            val rollup = Aggregate(rollupKeys, rollupKeys ++ partialCounts, source)
            val next = columns.zip(partialCounts).map { case (col, partial) =>
              col.transformUp {
                case AggregateExpression(Count(args), _, true, _, _) if args == narrow =>
                  reducePartial(partial.toAttribute, None)
                case a @ AggregateExpression(_: Sum | _: Average, _, true, _, _) =>
                  // Carry existence through intermediate levels. Only the
                  // unary level can contribute a value to the sum or average.
                  if (narrow.size == 1) {
                    val matched = GreaterThan(partial.toAttribute, Literal(0L))
                    a.copy(isDistinct = false, filter = Some(matched))
                  } else {
                    Max(partial.toAttribute).toAggregateExpression()
                  }
                case a: AggregateExpression =>
                  reducePartial(partial.toAttribute, Some(a.aggregateFunction))
              }.asInstanceOf[NamedExpression]
            }
            (rollup, next)
        }
        Some(Aggregate(grouping, grouping ++ totals, input))
      // FILTER alone already shares distinct arguments in Spark. Require
      // enough different conditional inputs to halve the expansion width.
      case Some(values) if measuresByKey.size + ordinary.size == columns.size &&
          masks.size >= 2 && masks.forall(safe) && tuples.size > 1 &&
          tuples.forall(t => values.map(_.dataType).startsWith(t.map(_.dataType))) &&
          measures.collect {
            case Alias(AggregateExpression(f, _, true, _, _), _) => f.children.toSet
          }.distinct.size >= 2 * tuples.size =>
        Some(independentTotals(columns, grouping, child, ordinary, tuples, masks))
      case _ => None
    }
  }

  // Overlapping filters cannot assign a row to just one range. Instead of
  // expanding every row for DISTINCT, count qualifying rows per tuple once.
  // An ordinary count can share that buffer and sum it, while a distinct
  // count counts the tuples with a positive buffer. Keep null tuples for
  // ordinary measures even when they cannot contribute to a distinct count.
  private def tupleTotals(
      columns: Seq[NamedExpression],
      projected: LogicalPlan): Option[Aggregate] = {
    val counts = columns.zipWithIndex.collect {
      case (Alias(AggregateExpression(Count(args), Complete, true, filter, _), _), i) =>
        partialCount(args, filter, Nil).map { case (keys, count) => (i, keys, count) }
    }.flatten
    val ordinary = columns.zipWithIndex.flatMap { case (col, i) =>
      ordinaryMeasure(col).map(i -> _)
    }.toMap
    val tuples = counts.map(_._2).distinct
    Option.when(tuples.size == 1 && ordinary.nonEmpty &&
        counts.size + ordinary.size == columns.size) {
      val distinct = counts.map { case (i, _, count) => i -> count }.toMap
      val partials = columns.zipWithIndex.map { case (col, i) =>
        distinct.get(i).map(count => Alias(count, "_tuple_count")()).getOrElse(col.newInstance())
      }
      val grouped = Aggregate(tuples.head, partials, projected)
      val totals = columns.zipWithIndex.map { case (col, i) =>
        val result = reducePartial(grouped.output(i), ordinary.get(i))
        Alias(result, col.name)(exprId = col.exprId, qualifier = col.qualifier,
          explicitMetadata = Some(col.metadata))
      }
      Aggregate(Nil, totals, grouped)
    }
  }

  // None denotes scalar subqueries or cross joins. A UNION summary has
  // explicit grouping keys, including the empty key list for a grand total.
  private def merge(
      branches: Seq[LogicalPlan],
      summaryKeys: Option[Seq[Attribute]] = None,
      rangeOnly: Boolean = false): Option[Aggregate] = {
    val keys = summaryKeys.getOrElse(Nil)
    val aggs = branches.collect { case a: Aggregate if eligible(a, summaryKeys.isDefined) => a }
    // A single scalar output can require several independent aggregate buffers.
    // Preserve the existing path for simple scalars, including DISTINCT.
    val wideScalar = summaryKeys.isEmpty &&
      aggs.exists(_.aggregateExpressions.exists(isCompound)) &&
      aggs.map(measureWidth).sum > maxMeasures
    if (aggs.length < 2 || aggs.length != branches.length || wideScalar) {
      None
    } else {
      val inputs = aggs.flatMap { a =>
        if (summaryKeys.isDefined) groupedSource(a.child) else input(a.child)
      }
      val outputs = aggs.flatMap(_.output)
      val shared = if (inputs.size != aggs.size ||
          outputs.map(_.exprId).distinct.size != outputs.size) {
        None
      } else {
        // A global aggregate still emits one row when no probe qualifies.
        // Its per-measure FILTER handles empty branches without a group count.
        shareInputs(inputs.map(_.base))
      }
      shared.flatMap { case (base, matches) =>
        val aligned = aggs.zip(inputs).zip(matches).flatMap { case ((a, i), matched) =>
          val mapping = AttributeMap(i.base.output.zip(inputs.head.base.output))
          def align(e: Expression): Expression = e.transformUp {
            case attr: Attribute => mapping(attr)
          }
          val terms = (splitConjunctivePredicates(align(i.predicate)) :+ matched)
            .filterNot(_ == Literal.TrueLiteral)
          // For compound measures, project just the shared branch mask. Combining the
          // operands' FILTERs would intersect independent row sets. Projecting a
          // mask per operand also multiplies inferred constraints through joins.
          a.aggregateExpressions.map { e =>
            val col = align(e)
            val local = if (isCompound(col)) Nil else col.collect {
              case ae: AggregateExpression => ae.filter.toSeq.flatMap(splitConjunctivePredicates)
            }.flatten
            (terms ++ local, col)
          }
        }
        // Keep shared constraints (especially dimension filters) below the join.
        // Rechecking them in each aggregate would retain otherwise unused columns.
        val common = aligned.map(_._1.toSet).reduce(_ intersect _)
        val predicates = aligned.map(_._1.filterNot(common).reduceLeftOption(And))
        val any = if (predicates.forall(_.isDefined)) {
          predicates.flatten.distinct.reduceLeftOption(Or)
        } else None
        val required = aligned.head._1.filter(common) ++ any
        val filtered = required.reduceLeftOption(And).map { condition =>
          PushDownPredicates(BooleanSimplification(Filter(condition, base)))
        }.getOrElse(base)
        // Project each mask once before distinct aggregation expands the rows.
        // Only measure columns and these booleans need to survive the projection.
        val masks = predicates.flatten.distinct.zipWithIndex.map { case (pred, i) =>
          Alias(pred, s"_branch_filter_$i")()
        }
        val byPredicate = masks.map(m => m.child -> m.toAttribute).toMap
        val requiredInputs = AttributeSet(keys ++ aligned.flatMap { case (_, col) =>
          if (isCompound(col)) col.references.toSeq else {
            col.collect { case ae: AggregateExpression => ae.aggregateFunction.references }.flatten
          }
        })
        // Compute dimension-only masks before the join replicates each matching row.
        val maskInputs = AttributeSet(masks.flatMap(_.references))
        val values = base.output.filter(requiredInputs.contains)
        // A dimension can be buried under later joins. Descend only through
        // inner joins and keep the masks together on a single smaller input.
        def pushMasks(plan: LogicalPlan): Option[LogicalPlan] = plan match {
          case j @ Join(l, r, Inner, _, _) if maskInputs.subsetOf(r.outputSet) =>
            onInput(r, l).map(build => j.copy(right = build))
          case j @ Join(l, r, Inner, _, _) if maskInputs.subsetOf(l.outputSet) =>
            onInput(l, r).map(build => j.copy(left = build))
          case _ => None
        }
        def onInput(side: LogicalPlan, other: LogicalPlan): Option[LogicalPlan] =
          pushMasks(side).orElse {
            Option.when(side.stats.sizeInBytes < other.stats.sizeInBytes) {
              Project(side.output ++ masks, side)
            }
          }

        val projected = if (maskInputs.isEmpty) {
          Project(values ++ masks, filtered)
        } else {
          pushMasks(filtered).map { joined =>
            Project(values ++ masks.map(_.toAttribute), joined)
          }.getOrElse(Project(values ++ masks, filtered))
        }
        val outputs = aligned.zip(predicates).map { case ((_, col), pred) =>
          col.transformUp {
            // Inlined references to one CTE can have distinct output aliases
            // but the same internal aggregate result ID. Once the branches
            // share a node each filtered measure needs its own result slot.
            case ae: AggregateExpression =>
              val mask = pred.map(byPredicate)
              val filter = if (isCompound(col)) {
                (mask.toSeq ++ ae.filter).reduceLeftOption[Expression](And)
              } else mask
              ae.copy(filter = filter, resultId = NamedExpression.newExprId)
          }.asInstanceOf[NamedExpression]
        }
        val merged = Aggregate(keys, keys ++ outputs, projected)
        if (summaryKeys.isEmpty && masks.size >= 2 && masks.size <= maxMeasures &&
            predicates.forall(_.isDefined) && !aligned.exists(x => isCompound(x._2)) &&
            outputs.exists(_.exists {
              case a: AggregateExpression => a.isDistinct
              case _ => false
            })) {
          val ranged = rangeTotals(predicates.flatten, outputs, filtered)
          if (rangeOnly) ranged
          else ranged.orElse(tupleTotals(outputs, projected)).orElse(Some(merged))
        } else Option.unless(rangeOnly)(merged)
      }
    }
  }

  private def branches(plan: LogicalPlan): Seq[LogicalPlan] = plan match {
    case Join(l, r, Inner | Cross, None, JoinHint.NONE) => branches(l) ++ branches(r)
    case _ => Seq(plan)
  }

  // A report can alternate totals from several inputs. Only regroup global
  // aggregates, which produce exactly one row even on empty input.
  private def mergeTotals(parts: Seq[LogicalPlan]): Option[LogicalPlan] = {
    merge(parts).orElse {
      val sources = parts.flatMap {
        case a: Aggregate if eligible(a) => input(a.child).map(i => summarySource(i.base))
        case _ => None
      }
      if (parts.size < 3 || sources.size != parts.size) {
        None
      } else {
        val groups = parts.indices.groupBy(i => sources(i).canonicalized)
        val totals = groups.values.toSeq.sortBy(_.head).flatMap { indices =>
          val group = indices.map(parts)
          if (group.size == 1 || groups.size == 1) group
          else merge(group).map(Seq(_)).getOrElse(group)
        }
        Option.when(totals.size < parts.size) {
          totals.reduceLeft((l, r) => Join(l, r, Cross, None, JoinHint.NONE))
        }
      }
    }
  }

  // Share a total with a second total over the same rows and one extra lookup.
  // A left join to per-key counts contributes once to the first sum and once
  // per match to the second. An absent count gives NULL, including for null keys.
  private def shareLookupTotals(detail: Aggregate, total: Aggregate): Option[LogicalPlan] = {
    import org.apache.spark.sql.catalyst.optimizer.{ColumnPruning, DecimalAggregates}

    def simple(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) => cols.forall(_.isInstanceOf[Attribute]) && simple(child)
      case Filter(cond, child) => safe(cond) && simple(child)
      case Join(l, r, Inner, Some(EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE) =>
        simple(l) && simple(r)
      case r: LogicalRelation => r.relation match {
        case fs: HadoopFsRelation => fs.fileFormat.getClass == classOf[ParquetFileFormat]
        case _ => false
      }
      case _ => false
    }

    def sum(col: Expression): Option[Sum] = col match {
      case Alias(e, _) => sum(e)
      case MakeDecimal(e, _, _, true) => sum(e)
      case AggregateExpression(s: Sum, Complete, false, None, _)
          if s.evalContext.evalMode == EvalMode.LEGACY && s.dataType == LongType =>
        s.child match {
          case _: Attribute | UnscaledValue(_: Attribute) => Some(s)
          case _ => None
        }
      case _ => None
    }

    // Projection widths differ below the extra join. Compare complete normalized
    // aggregates so that the measure, every other join and all filters must agree.
    def strip(p: LogicalPlan): LogicalPlan = p.transformUp {
      case Project(_, child) => child
    }

    def combine(a: Aggregate, s: Sum, lookup: Join): Option[LogicalPlan] = {
      val right = lookup.right
      for {
        cond <- lookup.condition
        (key, probe) <- lookupKey(cond, lookup.left, right)
        if key.dataType.isInstanceOf[IntegralType] && right.output.size == 1
        if right.stats.sizeInBytes <= detail.conf.autoBroadcastJoinThreshold
        common = strip(a.child.transformDown {
          case j: Join if j eq lookup => j.left
        }).transformUp {
          case Filter(predicate, child) =>
            val rest = splitConjunctivePredicates(predicate)
              .filterNot(_.semanticEquals(IsNotNull(probe)))
            rest.reduceLeftOption(And).map(Filter(_, child)).getOrElse(child)
        }
        plain = a.copy(child = common)
        if plain.resolved && !plain.exists(_.missingInput.nonEmpty) &&
          common.outputSet.contains(probe) &&
          plain.sameResult(DecimalAggregates(total.copy(child = strip(total.child))))
      } yield {
        val n = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "_matches")()
        val counts = Aggregate(Seq(key), Seq(key, n), right)
        val joined = Join(common, counts, LeftOuter, Some(cond), JoinHint.NONE)
        // In legacy long arithmetic multiplication equals repeated addition,
        // including wraparound. Preserve the final decimal conversion, if any.
        val weighted = a.aggregateExpressions.head.transformUp {
          case _: AggregateExpression =>
            val product = Multiply(s.child, joined.output.last, s.evalContext)
            Sum(product, s.evalContext).toAggregateExpression()
        }.asInstanceOf[NamedExpression]
        val original = a.aggregateExpressions.head.asInstanceOf[Alias]
        val out = total.output.head
        val unweighted = Alias(original.child, out.name)(exprId = out.exprId)
        ColumnPruning(a.copy(aggregateExpressions = Seq(weighted, unweighted), child = joined))
      }
    }

    def single(a: Aggregate): Boolean = a.groupingExpressions.isEmpty && a.hint.isEmpty &&
      a.aggregateExpressions.size == 1 && a.aggregateExpressions.head.isInstanceOf[Alias] &&
      a.deterministic && simple(a.child)

    if (single(detail) && single(total) && detail.child.exists(_.isInstanceOf[Join])) {
      val a = DecimalAggregates(detail).asInstanceOf[Aggregate]
      sum(a.aggregateExpressions.head).flatMap { s =>
        val lookups = a.child.collect { case j: Join => j }
        lookups.iterator.flatMap(combine(a, s, _)).nextOption()
      }
    } else {
      None
    }
  }

  private def mergeTotals(root: Join): LogicalPlan = {
    // A cross join of filtered totals has one row iff every HAVING is true.
    // Keep hidden measures through the filter, then restore the original
    // column order. Only move predicates that are safe to evaluate eagerly.
    val parts = branches(root).map {
      case Project(cols, f: Filter) if cols.forall(_.isInstanceOf[Attribute]) => f
      case other => other
    }
    val inputs = parts.map {
      case Filter(cond, a: Aggregate) if safe(cond) => a
      case other => other
    }
    val outputs = inputs.flatMap(_.output)
    if (outputs.map(_.exprId).distinct.size != outputs.size) {
      root
    } else {
      val shared = inputs match {
        case Seq(a: Aggregate, b: Aggregate) if !root.isStreaming && root.resolved =>
          shareLookupTotals(a, b).orElse(shareLookupTotals(b, a))
        case _ => None
      }
      shared.orElse(mergeTotals(inputs)).map { merged =>
        val conditions = parts.collect { case Filter(cond, _) => cond }
        val filtered = conditions.reduceLeftOption(And).map(Filter(_, merged)).getOrElse(merged)
        if (filtered.output == root.output) filtered else Project(root.output, filtered)
      }.getOrElse(root)
    }
  }

  // A filtered global aggregate already ignores every row outside the union of
  // its masks. For a single numeric column, keep the union in Parquet dataFilters
  // but avoid a redundant GPU filter and gather before computing the masks.
  def simplifyScan(plan: SparkPlan): SparkPlan = {
    def comparison(e: Expression, key: Attribute): Boolean = e match {
      // Both sides must reject null keys even after removing IS NOT NULL guards.
      case And(l, r) => comparison(l, key) && comparison(r, key)
      case Or(l, r) => comparison(l, key) && comparison(r, key)
      case Not(eq: EqualTo) => comparison(eq, key)
      case c: BinaryComparison if c.nullIntolerant =>
        c.left.semanticEquals(key) && c.right.isInstanceOf[Literal]
      case _ => membership(e).exists(_.semanticEquals(key))
    }

    plan.transformUp {
      case a: HashAggregateExec if !a.isStreaming && a.groupingExpressions.isEmpty &&
          a.aggregateExpressions.size > 1 && a.aggregateExpressions.forall { ae =>
            ae.mode == Partial && !ae.isDistinct && ae.filter.isDefined &&
              supportedFunction(ae)
          } =>
        a.child match {
          case p @ ProjectExec(cols, FilterExec(cond, scan: FileSourceScanExec))
              if scan.output.size == 1 && scan.output.head.dataType.isInstanceOf[IntegralType] &&
                scan.relation.fileFormat.isInstanceOf[ParquetFileFormat] =>
            val key = scan.output.head
            // Catalyst may factor IS NOT NULL across some branches but not
            // others. Compare on non-null keys only. The supported comparisons
            // and literal membership tests cannot select a null key.
            // Never strip a check inside NOT. Negating a guarded membership
            // test can select null keys even when plain NOT IN cannot.
            def onNonNull(e: Expression): Expression = e match {
              case And(IsNotNull(k), value) if k.semanticEquals(key) => onNonNull(value)
              case And(value, IsNotNull(k)) if k.semanticEquals(key) => onNonNull(value)
              case And(l, r) => And(onNonNull(l), onNonNull(r))
              case Or(l, r) => Or(onNonNull(l), onNonNull(r))
              case _ => e
            }
            val masks = cols.collect {
              case m: Alias => m.exprId -> onNonNull(m.child)
            }.filter { case (_, mask) => comparison(mask, key) }.toMap
            val filters = a.aggregateExpressions.flatMap(_.filter.collect {
              case attr: Attribute if masks.contains(attr.exprId) => masks(attr.exprId)
            })
            val union = filters.distinct.reduceLeftOption(Or)
            if (filters.size == a.aggregateExpressions.size &&
                cols.forall(c => c.semanticEquals(key) || masks.contains(c.exprId)) &&
                union.exists(onNonNull(cond).semanticEquals)) {
              // The filter may have marked the input non-nullable.
              val project = p.withNewChildren(Seq(scan)).transformExpressionsUp {
                case attr: Attribute if attr.semanticEquals(key) => key
              }
              val rebound = AttributeMap(p.output.zip(project.output))
              a.withNewChildren(Seq(project)).transformExpressionsUp {
                case attr: Attribute if rebound.contains(attr) => rebound(attr)
              }
            } else a
          case _ => a
        }
    }
  }

  private case class DistinctCount(inputOrdinals: Seq[Int], measureIndex: Int)

  // For grouped summaries, a branch contributes a row only if its WHERE
  // predicate matched some input in that group. A null measure (or even a zero
  // count after a measure-specific FILTER) cannot establish absence.
  private case class Branch(
      keys: Seq[Attribute],
      ordinals: Seq[Int],
      measures: Aggregate,
      base: LogicalPlan,
      having: Option[Expression] = None,
      distinctCount: Option[DistinctCount] = None) {
    def width: Int = measureWidth(measures)
  }

  // Bound both projected columns and aggregate buffers. A literal label needs
  // no buffer. One output can combine many aggregates.
  private def measureWidth(measures: Aggregate): Int =
    math.max(measures.output.size, measures.aggregateExpressions.map {
      case Alias(_: Literal, _) => 0
      case Alias(value, _) => value.collect { case _: AggregateExpression => 1 }.size
      case _ => 1
    }.sum)

  // Require a connecting equality at every level of the common join tree.
  // Use its full output for key positions, even when a branch projects away
  // columns from one side. merge checks sameResult before aligning the masks.
  private def groupedInput(base: LogicalPlan): Boolean = base match {
    case Project(_, child) => groupedInput(child)
    case _: LogicalRelation => true
    case Filter(_, _: LogicalRelation) => true // input retained the membership subquery
    // input already verified the lookup and its connecting equality.
    case Join(l, _, LeftSemi | LeftAnti, _, _) => groupedInput(l)
    // input verified the connecting equality and the filtered Parquet dimension.
    case Join(l, _, LeftOuter, _, _) => groupedInput(l)
    case Join(l, r, Inner, Some(cond), JoinHint.NONE)
        if groupedInput(l) && groupedInput(r) =>
      // Both = and <=> connect the inputs. Keep the original comparison
      // in the shared join so null pairs match only under null-safe equality.
      splitConjunctivePredicates(cond).exists(lookupKey(_, l, r).isDefined)
    case _ => false
  }

  // A shared group must reproduce each branch's key exactly. Fixed-scale decimals
  // have one representation per value. Collated strings can have several spellings.
  private def shareableKeyType(key: Expression): Boolean =
    compactNumericKey(key) || key.dataType == StringType || key.dataType == BooleanType

  // A predicate can group rows into true, false and null. Preserve it as a
  // projected key rather than filtering out the false and null groups.
  private def shareableKey(key: Expression): Boolean =
    shareableKeyType(key) && (safeValue(key) || (key.dataType == BooleanType && safe(key)))

  // Spark projects computed grouping keys below the aggregate. Keep the aliases
  // on the shared input so sameResult compares their expressions as well as the
  // scan. Retain all original columns for branch predicates and measure alignment.
  private def groupedSource(plan: LogicalPlan): Option[Input] = plan match {
    case Project(cols, child) if cols.exists(_.isInstanceOf[Alias]) =>
      val aliases = cols.collect {
        case a: Alias if shareableKey(a.child) => a
      }
      for {
        source <- input(child, allowThresholds = true)
        if aliases.size + cols.count(_.isInstanceOf[Attribute]) == cols.size
        // GROUP BY order can differ across branches. Order computed keys by
        // their input-relative expressions before assigning ordinals. A hash
        // tie can only miss fusion since shareInputs still checks sameResult.
        ordered = aliases.sortBy { a =>
          QueryPlan.normalizeExpressions(a.child, source.base.output).semanticHash()
        }
        projected = Project(source.base.output ++ ordered, source.base)
        if projected.outputSet.size == projected.output.size && projected.resolved
      } yield source.copy(base = projected)
    case _ => input(plan, allowThresholds = true)
  }

  private def branch(plan: LogicalPlan): Option[Branch] = plan match {
    case a: Aggregate if a.groupingExpressions.nonEmpty && a.hint.isEmpty =>
      val keys = a.groupingExpressions.collect {
        case k: Attribute if shareableKeyType(k) => k
      }
      // Join predicates refer to output IDs. Match each projected key to its
      // input position even when SELECT aliases it or interleaves measures.
      val (projected, cols) = a.aggregateExpressions.partition(c => keys.contains(source(c)))
      val inputs = projected.map(source)
      if (keys.size == a.groupingExpressions.size && keys.distinct.size == keys.size &&
          inputs.size == keys.size && inputs.toSet == keys.toSet && cols.forall {
            // Keep constant labels alongside the measures. The group count
            // determines presence, so an unmatched outer side also nulls its
            // labels even when the literal itself is non-nullable.
            case Alias(_: Literal, _) => true
            case Alias(value, _) => groupedMeasure(value)
            case _ => false
          }) {
        groupedSource(a.child).collect {
          case Input(base, _) if groupedInput(base) =>
            val ordinals = inputs.map(k => base.output.indexWhere(_.semanticEquals(k)))
            val count = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "_group_rows")()
            Branch(projected.map(_.toAttribute), ordinals, a.copy(groupingExpressions = Nil,
              aggregateExpressions = cols :+ count), base)
        }
      } else None
    case _ => None
  }

  // Only combine extrema whose ties have an exact representation. A second
  // reduction could otherwise change the chosen value (e.g. signed zero).
  private def ordinaryMeasure(col: NamedExpression): Option[AggregateFunction] = col match {
    case Alias(AggregateExpression(f: Count, Complete, false, _, _), _) => Some(f)
    // Bitwise reductions are associative and ignore null partials. Keep DISTINCT
    // out of this path because XOR must preserve the parity of repeated values.
    case Alias(AggregateExpression(f @ (_: BitAndAgg | _: BitOrAgg | _: BitXorAgg),
        Complete, false, _, _), _) => Some(f)
    // Legacy integral SUM wraps modulo 2^64, so grouping rows by the
    // distinct tuple cannot change the result. ANSI and TRY can overflow
    // in a partial group even when the original sum fits.
    case Alias(AggregateExpression(f: Sum, Complete, false, _, _), _)
        if f.child.dataType.isInstanceOf[IntegralType] &&
          f.evalContext.evalMode == EvalMode.LEGACY => Some(f)
    case Alias(AggregateExpression(f @ (_: Min | _: Max), Complete, false, _, _), _)
        if f.dataType.isInstanceOf[IntegralType] || f.dataType.isInstanceOf[DecimalType] =>
      Some(f)
    case _ => None
  }

  // Branch filters have already run on each tuple. Ordinary measures include
  // the null tuple, while a distinct value contributes once per positive count.
  private def reducePartial(n: Expression, ordinary: Option[AggregateFunction]): Expression =
    ordinary match {
      case Some(_: Min) => Min(n).toAggregateExpression()
      case Some(_: Max) => Max(n).toAggregateExpression()
      case Some(_: BitAndAgg) => BitAndAgg(n).toAggregateExpression()
      case Some(_: BitOrAgg) => BitOrAgg(n).toAggregateExpression()
      case Some(_: BitXorAgg) => BitXorAgg(n).toAggregateExpression()
      // Unlike COUNT, SUM preserves null for empty or all-null inputs.
      case Some(f: Sum) => f.copy(child = n).toAggregateExpression()
      case Some(_: Count) =>
        // Match COUNT's wrapping addition and zero on empty input.
        val sum = Sum(n, NumericEvalContext(EvalMode.LEGACY)).toAggregateExpression()
        Coalesce(Seq(sum, Literal(0L)))
      case None =>
        Count(Seq(Literal(1))).toAggregateExpression(
          isDistinct = false, filter = Some(GreaterThan(n, Literal(0L))))
      case Some(f) => throw new IllegalStateException(s"Unexpected partial aggregate $f")
    }

  // A complete tuple contributes once if any row passes all its conditions.
  // Test nulls on the measure, including for fields fixed by GROUP BY. Incomplete
  // tuples still contribute to ordinary measures and group presence.
  private def partialCount(
      args: Seq[Expression],
      filter: Option[Expression],
      keys: Seq[Expression]): Option[(Seq[Attribute], AggregateExpression)] = {
    val inputs = args.flatMap(distinctField)
    val fields = inputs.map(_._1).distinct
    val extraKeys = fields.filterNot(keys.contains)
    // Bound the extra shuffle width and require every field to be safe.
    Option.when(fields.nonEmpty && inputs.size == args.size && args.forall(compactNumericKey) &&
        extraKeys.size <= 3) {
      val conditions = filter.toSeq ++ inputs.flatMap(_._2) ++ fields.tail.map(IsNotNull(_))
      val count = Count(Seq(fields.head)).toAggregateExpression(
        isDistinct = false, filter = conditions.reduceLeftOption(And))
      extraKeys -> count
    }
  }

  private def countBranch(a: Aggregate): Option[Branch] = {
    val distinct = a.aggregateExpressions.collect {
      case col @ Alias(ae @ AggregateExpression(Count(args), Complete, true, _, _), _) =>
        (col, ae, args)
    }
    distinct match {
      case Seq((col, target, args)) =>
        for {
          (fields, count) <- partialCount(args, target.filter, a.groupingExpressions)
          if fields.nonEmpty
          b <- branch(a.transformExpressionsDown {
            case ae: AggregateExpression if ae.eq(target) => count
          })
          // Permuting the tuple fields preserves the distinct groups. A subset
          // would overcount, so every branch must agree on the entire set.
          ordinals = fields.map(f => b.base.output.indexWhere(_.semanticEquals(f))).sorted
          index = b.measures.output.indexWhere(_.exprId == col.exprId)
          if ordinals.head >= 0 && index >= 0 && !ordinals.exists(b.ordinals.contains)
        } yield b.copy(distinctCount = Some(DistinctCount(ordinals, index)))
      case _ => None
    }
  }

  private def mergeJoinedMeasures(
      branches: Seq[Branch],
      inputs: Seq[Aggregate],
      keys: Seq[Attribute]): Option[Aggregate] = {
    branches.flatMap(_.distinctCount.map(_.inputOrdinals)).distinct match {
      case Seq() => merge(inputs, Some(keys))
      // An ordinary branch can share the extra grouping key only if all its
      // measures can be reduced again, including the group-presence count.
      case Seq(ordinals) if ordinals.last < branches.head.base.output.size &&
          inputs.forall(_.aggregateExpressions.forall(c => ordinaryMeasure(c).isDefined)) =>
        val partialKeys = keys ++ ordinals.map(branches.head.base.output)
        // Use fresh partial IDs. HAVING and outer join predicates refer to
        // the final measures, including the separate group-presence count.
        val partials = inputs.map(a => a.copy(
          aggregateExpressions = a.aggregateExpressions.map(_.newInstance())))
        merge(partials, Some(partialKeys)).map { partial =>
          val results = inputs.zip(branches).flatMap { case (a, b) =>
            a.aggregateExpressions.zipWithIndex.map { case (col, i) =>
              val ordinary = ordinaryMeasure(col).filterNot(_ =>
                b.distinctCount.exists(_.measureIndex == i))
              col -> ordinary
            }
          }
          val measures = results.zip(partial.output.drop(partialKeys.size)).map {
            case ((col, ordinary), n) =>
              Alias(reducePartial(n, ordinary), col.name)(
                col.exprId, col.qualifier, Some(col.metadata))
          }
          Aggregate(keys, keys ++ measures, partial)
        }
      case _ => None
    }
  }

  // Each distinct predicate adds a mask to every input batch. Bound the
  // number of live masks and aggregate buffers for wide unions and joins.
  private val maxMeasures = 32

  // GROUP BY treats nulls as equal. Ordinary equality rejects a null key
  // globally for inner joins, but only for the affected side of a left join.
  private def mergeJoined(root: Join): Option[LogicalPlan] = {
    case class RightSide(
        kind: JoinType,
        required: Set[Int],
        condition: Option[Expression])
    case class Joined(
        branches: Seq[Branch],
        rejectNulls: Set[Int],
        rights: Seq[RightSide] = Nil,
        residuals: Seq[Expression] = Nil) {
      // Inner joins form a required prefix. Only the trailing branches can
      // be absent or null-extended by an outer join.
      def preserved: Seq[Branch] = branches.dropRight(rights.size)
    }

    def positions(branches: Seq[Branch]): AttributeMap[Int] =
      AttributeMap(branches.flatMap(b => b.keys.zip(b.ordinals)))

    def combine(
        kind: JoinType,
        condition: Expression,
        ls: Joined,
        rs: Joined): Option[Joined] = {
      val left = positions(ls.branches)
      // Ordinary equality on a null-extended key cannot match. Null-safe
      // equality could instead select a different group with a null key.
      val optionalKeys = AttributeSet(ls.branches.drop(ls.preserved.size).flatMap(_.keys))
      val right = positions(rs.branches)
      val expected = ls.branches.head.ordinals.toSet
      def ordinal(x: Attribute, y: Attribute): Option[Int] =
        left.get(x).filter(right.get(y).contains)
          .orElse(left.get(y).filter(right.get(x).contains))

      def keyMatch(term: Expression): Option[(Int, Boolean)] = term match {
        case EqualTo(x: Attribute, y: Attribute) => ordinal(x, y).map(_ -> true)
        case EqualNullSafe(x: Attribute, y: Attribute)
            if !optionalKeys.contains(x) && !optionalKeys.contains(y) =>
          ordinal(x, y).map(_ -> false)
        case _ => None
      }
      val terms = splitConjunctivePredicates(condition)
      val matched = terms.flatMap(keyMatch)
      if (matched.map(_._1).toSet == expected &&
          rs.branches.head.ordinals.toSet == expected) {
        val required = matched.collect { case (index, true) => index }
        val residual = terms.filterNot(keyMatch(_).isDefined)
        if (kind != Inner) {
          // Ordinary equality on a previous optional key identifies the
          // candidate group, but must still reject a null-extended key.
          // Keep that comparison alongside the other ON predicates.
          val checks = terms.filter(t => keyMatch(t).isEmpty ||
            t.references.exists(optionalKeys.contains))
          if (checks.forall(safe)) {
            val side = RightSide(kind, required.toSet, checks.reduceLeftOption(And))
            Some(ls.copy(branches = ls.branches ++ rs.branches, rights = ls.rights :+ side))
          } else None
        } else if (residual.forall(safe)) {
          // Each complete key identifies at most one row per branch. Evaluate
          // the remaining comparisons once all the summaries are available.
          Some(Joined(ls.branches ++ rs.branches, ls.rejectNulls ++ rs.rejectNulls ++ required,
            residuals = ls.residuals ++ rs.residuals ++ residual))
        } else None
      } else None
    }

    // DISTINCT keys need only the row count to distinguish an absent group.
    val minWidth = 1
    def collect(node: LogicalPlan, budget: Int): Option[Joined] = node match {
      // Spark may hide measures used only by HAVING on a grouped input.
      // Keep them through the match and restore root.output after filtering.
      case Project(cols, child: Filter)
          if cols.forall(_.isInstanceOf[Attribute]) =>
        collect(child, budget)
      case Project(cols, child: Join) if cols.forall(_.isInstanceOf[Attribute]) =>
        collect(child, budget)
      // Collect the preserved side first. ON references bind by expression ID,
      // and the final projection uses root.output in the original column order.
      case j @ Join(left, right, RightOuter, Some(_), JoinHint.NONE) =>
        collect(j.copy(left = right, right = left, joinType = LeftOuter), budget)
      // Join reordering can put another group of summaries on either side.
      case Join(left, right, kind, Some(condition), JoinHint.NONE)
          if budget >= 2 * minWidth && (kind == Inner || kind == LeftOuter ||
            kind == LeftSemi || kind == LeftAnti || (kind == FullOuter && node.eq(root))) =>
        for {
          ls <- collect(left, budget - minWidth)
          rs <- collect(right, budget - ls.branches.map(_.width).sum)
          if ((kind == Inner && ls.rights.isEmpty && rs.rights.isEmpty) ||
            (kind != Inner && rs.branches.size == 1 &&
              (kind != FullOuter || ls.branches.size == 1)))
          result <- combine(kind, condition, ls, rs)
        } yield result
      case Filter(cond, a: Aggregate) if root.joinType == Inner && safeWithThreshold(cond) ||
          root.joinType != Inner && safe(cond) =>
        collect(a, budget).map { leaf =>
          Joined(Seq(leaf.branches.head.copy(having = Some(cond))), Set.empty)
        }
      case a: Aggregate if a.groupingExpressions.nonEmpty =>
        // Within one group a tuple of keys has at most one complete value.
        // Keep the original arguments and FILTER so conditional fields must
        // all be non-null on the same row. Branch presence is independent:
        // an absent outer side must still yield null instead of zero.
        val grouped = a.transformExpressionsDown {
          case ae @ AggregateExpression(Count(args), Complete, true, _, _)
              if args.nonEmpty && args.forall(arg =>
                distinctField(arg).exists(f => a.groupingExpressions.contains(f._1))) =>
            If(GreaterThan(ae.copy(isDistinct = false), Literal(0L)), Literal(1L), Literal(0L))
        }
        branch(grouped).orElse(countBranch(grouped)).filter(b => b.width <= budget &&
          b.ordinals.forall(_ >= 0)).map(b => Joined(Seq(b), Set.empty))
      case _ => None
    }

    collect(root, maxMeasures).flatMap { case Joined(joined, rejectNulls, rights, residuals) =>
      val keys = joined.head.ordinals.map(joined.head.base.output)
      val byOrdinal = joined.head.ordinals.zip(keys).toMap
      def present(
          b: Branch,
          required: Set[Int],
          measures: Seq[Attribute]): Expression = {
        val exists = GreaterThan(b.measures.output.last, Literal(0L))
        // HAVING rejects whole groups after aggregation. Bind it to the shared
        // keys and the pre-extension measures, including fresh optional IDs.
        val matched = b.having.fold[Expression](exists) { cond =>
          val mapping = AttributeMap(b.keys.zip(b.ordinals.map(byOrdinal)) ++
            b.measures.output.init.zip(measures))
          And(exists, cond.transformUp { case a: Attribute => mapping(a) })
        }
        joined.head.ordinals.filter(required).foldLeft(matched) {
          case (cond, index) => And(cond, IsNotNull(byOrdinal(index)))
        }
      }
      // Optional measures need fresh IDs below the null-extending projection.
      // Even COUNT must return null for an absent group and zero for a present
      // group with no rows satisfying its aggregate FILTER.
      case class MatchedSide(
          input: Aggregate,
          bindings: Seq[(Attribute, Attribute)],
          matched: Expression,
          keep: Option[Expression])
      val (preserved, optional) = joined.splitAt(joined.size - rights.size)
      val keyBindings = positions(preserved).iterator.map { case (k, index) =>
        k -> byOrdinal(index)
      }.toSeq
      val sides = optional.zip(rights).map { case (b, side) =>
        val measures = b.measures.aggregateExpressions
        // Semi and anti joins filter the preserved row without adding output.
        // Only outer joins expose null-extended values to subsequent predicates.
        val membershipJoin = side.kind == LeftSemi || side.kind == LeftAnti
        val fresh = if (membershipJoin) measures.init else measures.init.map(_.newInstance())
        val values = b.ordinals.map(byOrdinal) ++ fresh.map(_.toAttribute)
        val bindings = (b.keys ++ b.measures.output.init).zip(values)
        val exists = present(b, side.required, fresh.map(_.toAttribute))
        // Evaluate ON before null extension. The preserved measures retain
        // their IDs, while both sets of key aliases refer to the shared keys.
        val matched = side.condition.fold(exists) { cond =>
          val mapping = AttributeMap(keyBindings ++ bindings)
          And(exists, cond.transformUp { case a: Attribute => mapping.getOrElse(a, a) })
        }
        if (membershipJoin) {
          // Only TRUE is a match. An anti join also keeps groups when HAVING
          // or the ON condition evaluates to UNKNOWN.
          val keep = if (side.kind == LeftAnti) {
            Not(Coalesce(Seq(matched, Literal.FalseLiteral)))
          } else matched
          MatchedSide(b.measures, Nil, matched, Some(keep))
        } else {
          MatchedSide(b.measures.copy(aggregateExpressions = fresh :+ measures.last),
            bindings, matched, None)
        }
      }
      val inputs = preserved.map(_.measures) ++ sides.map(_.input)
      mergeJoinedMeasures(joined, inputs, keys).map { agg =>
        val first = present(joined.head, rejectNulls, joined.head.measures.output.init)
        val required = preserved.tail.foldLeft(first) { (cond, b) =>
          And(cond, present(b, Set.empty, b.measures.output.init))
        }
        val keep = sides.flatMap(_.keep).foldLeft(required)(And)
        // Restore the original key IDs for projections and joins above us.
        val aliases = keyBindings.filterNot { case (k, input) => k.semanticEquals(input) }
        // A later ON can match a missing side (IS NULL, COALESCE, <=>).
        // Project only the values it reads, with their original IDs, so it
        // sees SQL nulls even for counts and labels. Keeping these bindings
        // in join order avoids recursively inlining earlier match predicates.
        val referenced = AttributeSet(sides.flatMap(_.matched.references))
        val columns = sides.map { side =>
          side.bindings.map { case (attr, value) =>
            attr -> If(side.matched, value, Literal.create(null, value.dataType))
          }
        }
        val projected = columns.foldLeft[LogicalPlan](agg) { (child, bindings) =>
          val needed = bindings.collect { case (attr, expr) if referenced.contains(attr) =>
            Alias(expr, attr.name)(attr.exprId, attr.qualifier, Some(attr.metadata))
          }
          if (needed.isEmpty) child else Project(child.output ++ needed, child)
        }
        val values = AttributeMap[Expression](aliases ++ columns.flatten.filterNot {
          case (attr, _) => referenced.contains(attr)
        })
        val cols = root.output.map {
          case k if values.contains(k) =>
            Alias(values(k), k.name)(k.exprId, k.qualifier, Some(k.metadata))
          case attr => attr
        }
        // A lower join can compare a key hidden by a later projection.
        // Bind it to the shared key here, before restoring the root output.
        val condition = residuals.foldLeft(keep) { (acc, term) =>
          And(acc, term.transformUp { case a: Attribute => values.getOrElse(a, a) })
        }
        if (root.joinType == FullOuter) {
          val side = sides.head
          val right = present(optional.head, Set.empty, side.input.output.init)
          expandFullOuter(root, agg, first, right, side.matched,
            AttributeMap(keyBindings ++ side.bindings))
        } else {
          Project(cols, Filter(condition, projected))
        }
      }
    }
  }

  // Each complete grouping key identifies at most one row on each side. When
  // both groups exist but ON is false or unknown (including NULL = NULL), a
  // full join must produce two separate null-extended rows for that key.
  private def expandFullOuter(
      join: Join,
      agg: Aggregate,
      left: Expression,
      right: Expression,
      rightMatch: Expression,
      bindings: AttributeMap[Attribute]): LogicalPlan = {
    val matched = Coalesce(Seq(And(left, rightMatch), Literal.FalseLiteral))
    val leftRow = join.left.output.map(a => bindings.getOrElse(a, a))
    val rightRow = join.right.output.map(bindings)
    def missing(a: Attribute): Literal = Literal.create(null, a.dataType)

    // Keep the original IDs above Expand, with fresh inputs below it.
    val values = (leftRow ++ rightRow).map(a => Alias(a, a.name)())
    val flags = Seq(Alias(left, "_left_present")(), Alias(right, "_right_present")(),
      Alias(matched, "_matched")())
    val input = Project(values ++ flags, agg)
    val (ls, rs) = values.map(_.toAttribute).splitAt(leftRow.size)
    val hit = flags.last.toAttribute
    val rows = Seq(
      ls ++ rs.map(a => If(hit, a, missing(a))) :+ flags.head.toAttribute,
      ls.map(missing) ++ rs :+ And(flags(1).toAttribute, Not(hit)))
    val keep = AttributeReference("_keep", BooleanType)()
    Project(join.output, Filter(keep, Expand(rows, join.output :+ keep, input)))
  }

  // A left-deep inner join can hide a second family of grouped scans:
  // ((other JOIN a) JOIN b) JOIN c. Keep comparisons with other outside
  // the shared aggregate. Only reassociate if the remaining predicates
  // independently establish complete grouping-key matches.
  private def mergeTrailingSummaries(root: Join): Option[LogicalPlan] = {
    // Null propagation can put an IS NOT NULL filter on a summary
    // referenced by a join comparison. mergeJoined handles it as HAVING.
    def summaryInput(plan: LogicalPlan): Boolean = plan match {
      case _: Aggregate | Filter(_, _: Aggregate) => true
      case _ => false
    }
    def search(
        node: LogicalPlan,
        tail: List[(Join, Expression)]): Option[LogicalPlan] = node match {
      case Project(cols, child: Join) if cols.forall(_.isInstanceOf[Attribute]) =>
        search(child, tail)
      case j @ Join(left, right, Inner, Some(cond), JoinHint.NONE)
          if tail.size < maxMeasures && summaryInput(right) && cond.deterministic &&
            !cond.throwable && !SubqueryExpression.hasSubquery(cond) =>
        search(left, (j, cond) :: tail).orElse {
          if (tail.isEmpty) None else {
            val (group, remaining) = tail.foldLeft((j.right, Seq(cond))) {
              case ((plan, outer), (next, predicate)) =>
                val (external, local) = splitConjunctivePredicates(predicate)
                  .partition(_.references.intersect(left.outputSet).nonEmpty)
                (next.copy(left = plan, condition = local.reduceLeftOption(And)), outer ++ external)
            }
            group match {
              case joins: Join if joins.resolved =>
                mergeJoined(joins).map { merged =>
                  // Intermediate projections may have hidden keys or reordered columns.
                  Project(root.output, j.copy(right = merged,
                    condition = remaining.reduceLeftOption(And)))
                }.filter(_.resolved)
              case _ => None
            }
          }
        }
      case _ => None
    }
    search(root, Nil)
  }

  private case class Summary(
      group: Aggregate,
      condition: Option[Expression],
      labels: Map[Int, Literal],
      keyCounts: Map[Int, Seq[Attribute]],
      branch: Branch,
      projection: Option[Seq[Expression]],
      distinctOrdinals: Seq[Int],
      ordinary: Map[Int, AggregateFunction],
      rangeOnly: Boolean) {
    val source: LogicalPlan = summarySource(branch.base)

    // HAVING can lift a grand total's labels into the final projection.
    // Compare their visible positions even if only one branch has HAVING.
    val labelPositions: Set[Int] = projection match {
      case Some(cols) if branch.keys.isEmpty =>
        cols.indices.filter(i => cols(i).isInstanceOf[Literal]).toSet
      case _ => labels.keySet
    }
  }

  // Match global and grouped summaries on the same unfiltered lookup.
  // shareLookups validates the keys before building the branch masks.
  private def summarySource(base: LogicalPlan): LogicalPlan = base match {
    case j @ Join(_, right, LeftSemi | LeftAnti, _, _) =>
      input(right).map(r => lookupSource(j, r)).getOrElse(j)
    case other => other
  }

  // Spark aliases repeated output columns to give each a separate ID.
  private def source(col: NamedExpression): NamedExpression = col match {
    case Alias(key: Attribute, _) => key
    case other => other
  }

  // A fixed-scale decimal groups exactly by its unscaled integer. Keep the
  // original type and limit each extra shuffle key to at most eight bytes.
  private def compactNumericKey(e: Expression): Boolean = e.dataType match {
    case _: IntegralType => true
    case d: DecimalType => d.precision <= Decimal.MAX_LONG_DIGITS
    case _ => false
  }

  // A conditional field with a null fallback excludes the whole tuple when
  // its predicate is false or unknown. Test that predicate on the measure,
  // so branches with different conditions can group by the same raw key.
  private def distinctField(e: Expression): Option[(Attribute, Option[Expression])] = e match {
    case a: Attribute => Some(a -> None)
    case _ => conditionalValue(e).collect { case (a: Attribute, cond) => a -> Some(cond) }
  }

  private def conditionalValue(e: Expression): Option[(Expression, Expression)] = e match {
    case If(cond, value, Literal(null, _)) if safe(cond) => Some(value -> cond)
    case CaseWhen(Seq((cond, value)), other)
        if safe(cond) && other.forall {
          case Literal(null, _) => true
          case _ => false
        } => Some(value -> cond)
    case _ => None
  }

  private def summary(plan: LogicalPlan): Option[Summary] = {
    // Catalyst hides measures used only by HAVING with a projection. Keep
    // them through aggregation and apply that projection when expanding rows.
    val (child, projection) = plan match {
      case Project(cols, filter: Filter) =>
        // Spark aliases repeated keys and can move labels above HAVING.
        val values = cols.map {
          case Alias(value, _) => value
          case attr => attr
        }
        (filter, Some(values))
      case _ => (plan, None)
    }
    val aggregate = child match {
      case a: Aggregate => Some(a -> None)
      case Filter(cond, a: Aggregate) if safe(cond) => Some(a -> Some(cond))
      case _ => None
    }
    aggregate.flatMap { case (a, condition) =>
      // Restore literal labels in Expand, after aggregation.
      val constants = a.aggregateExpressions.zipWithIndex.collect {
        case (Alias(value: Literal, _), index) => index -> value
      }.toMap
      // A SELECT may hide, repeat or reorder grouping keys. Keep all keys in
      // the aggregate so distinct groups with identical outputs stay distinct.
      val keys = a.groupingExpressions.collect { case k: Attribute => k }
      // A tuple of grouping keys has just one value per present group. Derive
      // its unfiltered distinct count in Expand without an aggregate buffer.
      val keyCounts = a.aggregateExpressions.zipWithIndex.collect {
        case (Alias(AggregateExpression(Count(args), Complete, true, None, _), _), i)
            if args.nonEmpty && args.forall(keys.contains) =>
          i -> keys.filter(args.contains)
      }.toMap
      val cols = a.aggregateExpressions.zipWithIndex.collect {
        case (col, index) if !constants.contains(index) && !keyCounts.contains(index) &&
            !keys.contains(source(col)) => col
      }
      // A distinct integer sum can share the count's extra grouping key.
      // MAX returns that key once if any row passes the branch and measure
      // filters, and null otherwise. Even the sum of every positive Int fits
      // in a Long. Wider keys require wrapping addition to allow reordering.
      val sums = cols.zipWithIndex.collect {
        case (Alias(AggregateExpression(s: Sum, Complete, true, filter, _), name), i)
            if s.child.isInstanceOf[Attribute] && !keys.contains(s.child) &&
              s.child.dataType.isInstanceOf[IntegralType] &&
              (s.child.dataType != LongType || s.evalContext.evalMode == EvalMode.LEGACY) =>
          val value = Max(s.child).toAggregateExpression(isDistinct = false, filter = filter)
          (i, s, Alias(value, name)())
      }
      val ordinary = cols.zipWithIndex.flatMap { case (col, i) =>
        ordinaryMeasure(col).map(i -> _)
      }.toMap ++ sums.map { case (i, sum, _) => i -> sum }
      val partials = sums.foldLeft(cols) { case (values, (i, _, value)) =>
        values.updated(i, value)
      }
      val distinct = cols.zipWithIndex.filterNot(x => ordinary.contains(x._2)) match {
        case Seq() if sums.nonEmpty =>
          Some(Seq(sums.head._2.child.asInstanceOf[Attribute]) -> partials)
        case Seq((alias @ Alias(AggregateExpression(Count(args), Complete, true, f, _), _), i)) =>
          partialCount(args, f, keys).map { case (extraKeys, count) =>
            // If every field is a grouping key, the only possible complete tuple
            // is the group itself. Test for a qualifying row in this aggregation
            // instead of shuffling and counting the same tuple a second time.
            val result = if (extraKeys.isEmpty) {
              If(GreaterThan(count, Literal(0L)), Literal(1L), Literal(0L))
            } else count
            extraKeys -> partials.updated(i, Alias(result, alias.name)())
          }
        case _ => None
      }
      // Additional grouping fields could count the same summand more than once.
      val compatible = distinct.filter { case (fields, _) =>
        sums.forall { case (_, sum, _) => fields == Seq(sum.child) }
      }
      val measures = compatible.map(_._2).getOrElse(cols)
      // Averages cannot be reduced by distinct tuple. Keep the original
      // functions together and require a disjoint range plan for this run.
      val rangeOnly = a.groupingExpressions.isEmpty && compatible.isEmpty && cols.exists(_.exists {
        case AggregateExpression(_: Count, Complete, true, _, _) => true
        case _ => false
      }) && cols.exists(_.exists(_.isInstanceOf[Average]))
      val candidate = if (a.groupingExpressions.isEmpty) {
        // A global summary emits one row even on empty input. Only HAVING
        // can suppress that row, so it needs no extra presence aggregate.
        val total = a.copy(aggregateExpressions = measures)
        input(a.child).filter(_ => eligible(total, summary = !rangeOnly))
          .map(i => Branch(Nil, Nil, total, i.base))
      } else {
        branch(a.copy(aggregateExpressions = keys ++ measures))
      }
      candidate.filterNot(_.ordinals.contains(-1)).filter { _ =>
        projection.forall(_.forall {
          case _: Attribute | _: Literal => true
          case _ => false
        })
      }.map { b =>
        // GROUP BY order does not change group membership. Align keys by input
        // position across UNION branches, keeping the original aggregate for
        // Expand to restore each branch's output order and hidden HAVING keys.
        val (ordinals, aligned) = b.ordinals.zip(b.keys).sortBy(_._1).unzip
        val values = compatible.toSeq.flatMap(_._1).map { x =>
          b.base.output.indexWhere(_.semanticEquals(x))
        }.sorted
        Summary(a, condition, constants, keyCounts, b.copy(keys = aligned, ordinals = ordinals),
          projection, values, ordinary, rangeOnly)
      }.filterNot(_.distinctOrdinals.contains(-1))
    }
  }

  // Overlapping UNION ALL branches can admit a row more than once. A group key,
  // an extremum or a distinct count only needs to see that row once. Require
  // direct integral columns so neither grouping nor a measure can observe a
  // different representative or evaluate a volatile expression fewer times.
  private def mergeUnionScan(a: Aggregate, union: Union): Option[Aggregate] = {
    def key(e: Expression): Boolean =
      e.isInstanceOf[Attribute] && e.dataType.isInstanceOf[IntegralType]

    def supported(e: NamedExpression): Boolean = e match {
      // A shared row can replace several evaluations of the aggregate filter.
      case Alias(AggregateExpression(_, _, _, Some(cond), _), _) if !safe(cond) => false
      // Only wrapping integral addition is invariant under regrouping.
      case Alias(AggregateExpression(s: Sum, Complete, false, _, _), _) =>
        key(s.child) && s.evalContext.evalMode == EvalMode.LEGACY
      case Alias(AggregateExpression(Count(args), Complete, false, _, _), _) =>
        args.forall(arg => key(arg) || arg.isInstanceOf[Literal])
      case Alias(AggregateExpression(f @ (_: Min | _: Max | _: BitAndAgg | _: BitOrAgg),
          Complete, _, _, _), _) => f.children.forall(key)
      case Alias(AggregateExpression(Count(keys), Complete, true, None, _), _) =>
        keys.forall(key)
      case _ => key(e)
    }

    val weighted = a.aggregateExpressions.count {
      case Alias(AggregateExpression(_: Count | _: Sum, _, false, _, _), _) => true
      case _ => false
    }
    val canWeight = weighted * union.children.size <= maxMeasures &&
      a.aggregateExpressions.forall(supported)
    def directMeasure(e: NamedExpression): Boolean = e match {
      case Alias(value, _) => groupedMeasure(value)
      case _ => key(e)
    }
    if (!a.groupingExpressions.forall(key) ||
        !(canWeight || a.aggregateExpressions.forall(directMeasure))) {
      None
    } else {
      // Check the projection as well as the relation. UNION aligns by position,
      // and the same table can supply different columns with identical types.
      val (inputs, scans) = union.children.flatMap {
        case Project(cols, child) if cols.forall {
          case _: Attribute => true
          case Alias(value, _) => value.dataType.isInstanceOf[IntegralType] && safe(value)
          case _ => false
        } =>
          input(child).map(in => in -> Project(cols, in.base))
        case child => input(child).map(in => in -> Project(child.output, in.base))
      }.unzip
      // Evaluate masks on the complete joined tuple so duplicate keys retain
      // their multiplicity. For semi and anti joins input keeps the entire
      // membership test inside the plan compared by sameResult.
      Option.when(inputs.size == union.children.size &&
          inputs.forall(i => lookupBuild(i.base, allowLeftOuter = true)) &&
          scans.tail.forall(_.sameResult(scans.head))) {
        val base = inputs.head.base
        val predicates = inputs.map { in =>
          val mapping = AttributeMap(in.base.output.zip(base.output))
          in.predicate.transformUp { case attr: Attribute => mapping(attr) }
        }
        // Prove exclusivity on the full sequence. Deduplicating masks first
        // would lose rows when two branches have the same bounds.
        (predicates, disjointGroups(predicates).isDefined)
      }.filter { case (_, disjoint) => disjoint || canWeight }.map { case (predicates, disjoint) =>
        val base = inputs.head.base
        val filtered = BooleanSimplification(Filter(predicates.distinct.reduceLeft(Or), base))
        // Each true predicate contributes one copy, including repeated branches.
        // IF treats an unknown predicate as a miss, just like the branch filter.
        lazy val multiplicity = predicates.map[Expression] { predicate =>
          If(predicate, Literal(1L), Literal(0L))
        }.reduceLeft((x, y) => Add(x, y, NumericEvalContext(EvalMode.LEGACY)))

        // Keep every branch mask for ordinary counts, even repeated predicates.
        // COUNT handles null arguments and returns zero for empty input. Apply
        // its filters directly to the scan so they can use non-projected keys.
        // Disjoint branches contribute exactly one copy per selected tuple.
        // Keep the original aggregates, including decimal sums, intact.
        val measures = if (disjoint) a.aggregateExpressions else a.aggregateExpressions.map {
          case col @ Alias(agg @ AggregateExpression(s: Sum, _, _, _, _), _) =>
            // Widen before multiplication. A null summand stays null, so SUM
            // still returns null for empty input and all-null groups.
            val value = Multiply(Cast(s.child, LongType), multiplicity, s.evalContext)
            val total = agg.copy(aggregateFunction = s.copy(child = value))
            col.withNewChildren(Seq(total)).asInstanceOf[NamedExpression]
          case col @ Alias(AggregateExpression(Count(args), _, false, filter, _), _) =>
            // Each filter needs a fresh Count with its own partial buffer attribute.
            // Apply the measure filter inside each branch, never to the shared
            // scan, so groups with no qualifying rows still return zero.
            val parts = predicates.map { predicate =>
              val keep = filter.fold(predicate)(And(predicate, _))
              Count(args).toAggregateExpression(isDistinct = false, filter = Some(keep))
            }
            val total = parts.reduceLeft[Expression] { (left, right) =>
              Add(left, right, NumericEvalContext(EvalMode.LEGACY))
            }
            col.withNewChildren(Seq(total)).asInstanceOf[NamedExpression]
          case col => col
        }
        // Compute common aliases once after filtering. Keep the original
        // columns available for masks on keys absent from the union output.
        val aliases = scans.head.projectList.collect { case col: Alias => col }
        val shared = if (aliases.isEmpty) filtered else Project(base.output ++ aliases, filtered)
        a.copy(aggregateExpressions = measures, child = shared)
      }
    }
  }

  private def mergeUnion(union: Union): Option[LogicalPlan] = {
    // A grand total emits one row even on empty input. Never batch it with
    // grouped summaries, or let an unrelated child prevent sharing on either side.
    val original = union.children.map(summary)
    // Only measures that support a second reduction can share a sibling's
    // distinct tuple. The last measure of a grouped branch tracks presence.
    val candidates = original.flatten.filterNot(_.rangeOnly)
    val tuples = candidates.map(_.distinctOrdinals).filter(_.nonEmpty).distinct
    // Keep the existing buckets intact if a measure needs the original
    // grouping or the union contains incompatible distinct tuples.
    val shareTuple = tuples.size == 1 && candidates.forall { s =>
      val presence = if (s.branch.keys.isEmpty) 0 else 1
      s.distinctOrdinals.nonEmpty || s.ordinary.size + presence == s.branch.measures.output.size
    }
    def grouping(s: Summary): Seq[Int] = if (shareTuple) tuples.head else s.distinctOrdinals

    // UNION ALL has no ordering guarantee. When every child is a grouped
    // summary, bring matching inputs together before applying the buffer cap.
    // Keep buckets in first-seen order so the first child still supplies the
    // union output IDs. Leave mixed and global runs in their original order.
    val order = if (original.size > 2 && original.forall(_.exists(_.branch.keys.nonEmpty))) {
      candidates.indices.groupBy { i =>
        val s = candidates(i)
        (s.source.canonicalized, s.branch.ordinals, s.labels.keySet, grouping(s))
      }.values.toSeq.sortBy(_.head).flatten
    } else original.indices
    val summaries = order.map(original)
    var measures = 0
    var start = 0
    val starts = summaries.indices.filter { i =>
      val width = summaries(i).fold(0)(_.branch.width)
      val compatible = (summaries(start), summaries(i)) match {
        case (Some(first), Some(next)) =>
          val limit = if (first.branch.keys.isEmpty) maxMeasures else maxMeasures / 2
          i - start < limit && measures + width <= maxMeasures &&
            first.branch.ordinals == next.branch.ordinals &&
            first.rangeOnly == next.rangeOnly && grouping(first) == grouping(next) &&
            first.labelPositions == next.labelPositions && first.source.sameResult(next.source)
        case _ => false
      }
      if (!compatible) {
        start = i
        measures = 0
      }
      measures += width
      i == start
    }
    val children = starts.zip(starts.tail :+ summaries.size).flatMap { case (from, until) =>
      val run = order.slice(from, until).map(union.children)
      if (run.size == 1) run
      else mergeSummaries(union.copy(children = run), summaries.slice(from, until).flatten)
        .map(Seq(_)).getOrElse(run)
    }
    if (children.size == 1) Some(children.head)
    else Option.when(children.size < union.children.size)(union.copy(children = children))
  }

  private def mergeSummaries(union: Union, summaries: Seq[Summary]): Option[LogicalPlan] = {
    val branches = summaries.map(_.branch)
    val first = branches.head
    val global = first.keys.isEmpty
    val offsets = branches.scanLeft(0)(_ + _.measures.output.size)
    val groups = summaries.map(_.group)
    val labels = summaries.map(_.labels)
    val conditions = summaries.map(_.condition)
    // The first branch may be ordinary. A run split by the buffer cap
    // may contain no distinct count at all and needs no second reduction.
    val values = summaries.find(_.distinctOrdinals.nonEmpty).toSeq.flatMap { s =>
      s.distinctOrdinals.map(first.base.output)
    }
    val measures = branches.map(_.measures)
    val combined = if (summaries.head.rangeOnly) merge(measures, rangeOnly = true)
    else merge(measures, Some(first.keys ++ values))
    combined.map { partial =>
      // Each positive count now contributes once per distinct value. Apply
      // the same reduction to presence so an all-null group survives with
      // count zero, while an absent group is discarded after Expand.
      val merged = if (values.isEmpty) partial else {
        val reductions = summaries.zip(offsets).flatMap { case (summary, start) =>
          summary.ordinary.map { case (i, f) => (start + i) -> f }
        }.toMap
        val partials = partial.output.drop(first.keys.size + values.size)
        val results = partials.zipWithIndex.map { case (n, i) =>
          val result = reducePartial(n, reductions.get(i))
          Alias(result, n.name)()
        }
        Aggregate(first.keys, first.keys ++ results, partial)
      }
      // Give Expand fresh inputs even when a key also names a union output.
      val agg = merged.copy(aggregateExpressions = merged.aggregateExpressions.map {
        case k: Attribute => Alias(k, k.name)()
        case measure => measure.newInstance()
      })
      val (keys, measures) = agg.output.splitAt(first.keys.size)
      val needsFilter = !global || conditions.exists(_.isDefined)
      val rows = branches.indices.map { index =>
        val group = measures.slice(offsets(index), offsets(index + 1))
        val keyMap = AttributeMap(branches(index).keys.zip(keys))
        val values = group.iterator
        val row = groups(index).aggregateExpressions.zipWithIndex.map { case (col, i) =>
          summaries(index).keyCounts.get(i) match {
            case Some(fields) =>
              // Any null field excludes the tuple, even in a nonempty group.
              val complete = fields.map[Expression](k => IsNotNull(keyMap(k))).reduceLeft(And)
              If(complete, Literal(1L), Literal(0L))
            case None =>
              labels(index).getOrElse(i, keyMap.getOrElse(source(col).toAttribute, values.next()))
          }
        }
        if (needsFilter) {
          // Bind HAVING to this branch's labels and measures. For grouped
          // summaries a true condition cannot revive an absent group.
          val present = if (global) Literal(1L) else group.last
          conditions(index) match {
            case Some(cond) =>
              val mapping = AttributeMap(groups(index).output.zip(row))
              val keep = cond.transformUp { case a: Attribute => mapping(a) }
              // Bind HAVING against all measures, but emit only the visible
              // columns in this child's order, including repeated keys.
              val visible = summaries(index).projection.fold[Seq[Expression]](row)(_.map {
                case a: Attribute => mapping(a)
                case label => label
              })
              visible :+ If(keep, present, Literal(0L))
            case None => row :+ present
          }
        } else row
      }
      if (needsFilter) {
        val count = AttributeReference("_group_rows", LongType, nullable = false)()
        val expanded = Expand(rows, union.output :+ count, agg)
        Project(union.output, Filter(GreaterThan(count, Literal(0L)), expanded))
      } else {
        Expand(rows, union.output, agg)
      }
    }
  }

  // With ordinary equality, a matching extremum must be non-null. Its contributing
  // row therefore passed both the aggregate filter and any null-producing mask.
  // Under null-safe equality an empty selection could instead invent a null key.
  private def extremeSource(
      result: NamedExpression,
      nonNull: Boolean): Option[(Attribute, Option[Expression])] = {
    def source(value: Expression, filter: Option[Expression]) = value match {
      case a: Attribute if filter.isEmpty || (nonNull && filter.forall(safe)) =>
        Some(a -> filter)
      case If(test, a: Attribute, Literal(null, _))
          if nonNull && filter.isEmpty && safe(test) =>
        Some(a -> Some(test))
      case _ => None
    }

    def extreme(expr: Expression): Option[(Attribute, Option[Expression])] = expr match {
      case AggregateExpression(Min(value), Complete, false, filter, _) =>
        source(value, filter)
      case AggregateExpression(Max(value), Complete, false, filter, _) =>
        source(value, filter)
      case _ => None
    }

    // These selectors return one of their arguments. Any argument could
    // supply the key, so require the same column throughout and assume no
    // branch-specific filter. For null-safe equality, extreme rejects
    // filtered arguments that could produce a null absent from the input.
    def selected(values: Seq[Expression]): Option[(Attribute, Option[Expression])] = {
      val candidates = values.flatMap(extreme)
      candidates.headOption.collect {
        case (key, _) if candidates.size == values.size &&
            candidates.forall(_._1.semanticEquals(key)) => key -> None
      }
    }

    result match {
      case Alias(Coalesce(values), _) => selected(values)
      case Alias(Least(values), _) => selected(values)
      case Alias(Greatest(values), _) => selected(values)
      case Alias(expr, _) => extreme(expr)
      case _ => None
    }
  }

  // Every nonempty group has a row supplying the grouping keys and one
  // unfiltered extremum, even if all values are null. Two extrema may come
  // from different rows. A filtered extremum also needs its selection mask.
  private def groupWitness(
      agg: Aggregate,
      keys: AttributeSet,
      required: AttributeSet): Option[(AttributeMap[Attribute], Option[Expression])] = {
    val grouping = AttributeSet(agg.groupingExpressions.collect { case a: Attribute => a })
    (keys -- grouping).toSeq match {
      case Seq() => Some(AttributeMap.empty[Attribute] -> None)
      case Seq(key) =>
        for {
          result <- agg.aggregateExpressions.find(_.exprId == key.exprId)
          (a, filter) <- extremeSource(result, required.contains(key))
        } yield AttributeMap(Seq(key -> a)) -> filter
      case _ => None
    }
  }

  // A join may duplicate or discard a probe row without changing its keys.
  // Trace the complete tuple to one input. Never follow a null-extended side:
  // a synthetic null could match a real null in a null-safe lookup.
  private def lookupProbe(
      plan: LogicalPlan,
      keys: AttributeSet,
      required: AttributeSet): Option[(Input, AttributeMap[Attribute])] = plan match {
    case l: LogicalRelation => input(l).map(_ -> AttributeMap.empty[Attribute])
    case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) =>
      lookupProbe(child, keys, required)
    case Filter(cond, child) if safe(cond) =>
      lookupProbe(child, keys, required).map { case (i, origins) =>
        i.copy(predicate = And(i.predicate, cond)) -> origins
      }
    // Ranking can discard rows but preserves every surviving input tuple.
    // A window result itself may come from a different row in the partition.
    case w: Window if keys.subsetOf(w.child.outputSet) =>
      lookupProbe(w.child, keys, required)
    case limit: WindowGroupLimit =>
      lookupProbe(limit.child, keys, required)
    case agg: Aggregate if agg.groupingExpressions.nonEmpty =>
      for {
        (sources, filter) <- groupWitness(agg, keys, required)
        inputs = AttributeSet(keys.toSeq.map(k => sources.getOrElse(k, k)))
        witness <- lookupProbe(agg.child, inputs, required)
      } yield {
        val (probe, origins) = witness
        val input = filter.map { cond =>
          probe.copy(predicate = And(probe.predicate, cond))
        }.getOrElse(probe)
        input -> sources.foldLeft(origins) { case (all, (key, a)) =>
          all + (key -> origins.getOrElse(a, a))
        }
      }
    case Join(left, _, Inner | LeftOuter | LeftSemi | LeftAnti, _, _)
        if keys.subsetOf(left.outputSet) =>
      lookupProbe(left, keys, required)
    case Join(_, right, Inner | RightOuter, _, _) if keys.subsetOf(right.outputSet) =>
      lookupProbe(right, keys, required)
    case _ => None
  }

  // Compare predicates on the original scan columns, including those hidden
  // by a projection or consumed by a filtered aggregate on the probe side.
  private def guaranteedByProbe(
      filters: Seq[Expression],
      aligned: AttributeMap[Attribute],
      probe: Input): Boolean = {
    filters.isEmpty || {
      val guarantees = ExpressionSet(splitConjunctivePredicates(probe.predicate))
      filters.forall { e =>
        val required = e.transformUp { case a: Attribute => aligned(a) }
        // A narrower probe range also guarantees this build conjunct.
        // Only compare direct bounds. Extracting a bound from an OR or
        // ignoring another build condition could invent a witness.
        guarantees.contains(required) || (required match {
          // Spark can add this check below a scan but omit it inside FILTER.
          case IsNotNull(key: Attribute) => guarantees.exists {
            case cmp: BinaryComparison if cmp.nullIntolerant =>
              cmp.children.exists(_.semanticEquals(key))
            case _ => false
          }
          case BinaryComparison(key: Attribute, _: Literal) if compactNumericKey(key) =>
            interval(key, required).exists { buildRange =>
              interval(key, probe.predicate).exists { probeRange =>
                probeRange.lower >= buildRange.lower && probeRange.end <= buildRange.end
              }
            }
          case _ => false
        })
      }
    }
  }

  // A single UNION branch can establish membership for the entire build. Other
  // branches may add matches, so the covering branch must admit every possible
  // match, not just keys passing a branch-local range or other restriction.
  private def matchingLookup(
      plan: LogicalPlan,
      probe: Input,
      origins: AttributeMap[Attribute],
      pairs: Seq[(Attribute, Attribute)],
      required: AttributeSet): Option[Input] = {
    def matches(build: Input, branch: AttributeMap[Attribute]): Boolean =
      probe.base.sameResult(build.base) && {
        val aligned = AttributeMap(build.base.output.zip(probe.base.output))
        pairs.forall { case (b, p) =>
          aligned.get(branch.getOrElse(b, b)).exists(_.semanticEquals(origins.getOrElse(p, p)))
        }
      }

    def covers(child: LogicalPlan, build: Input): Boolean = {
      val branch = AttributeMap(plan.output.zip(child.output))
      matches(build, branch) && {
        // Catalyst pushes null rejection through UNION for ordinary equality.
        val nonNull = AttributeSet(pairs.collect {
          case (b, p) if required.contains(p) => branch(b)
        })
        val filters = splitConjunctivePredicates(build.predicate).filterNot {
          case Literal(true, _) => true
          case IsNotNull(a: Attribute) => nonNull.contains(a)
          case _ => false
        }
        // Even key filters must hold on the witness here. Applying a failed
        // filter after the join would miss a match from a different branch.
        guaranteedByProbe(filters, AttributeMap(build.base.output.zip(probe.base.output)), probe)
      }
    }

    plan match {
      case u: Union if !u.byName && u.outputSet.size == u.output.size =>
        // Require safe Parquet inputs even for the branches we discard.
        val inputs = u.children.flatMap(child => input(child).map(child -> _))
        if (inputs.size == u.children.size &&
            inputs.forall(_._2.base.isInstanceOf[LogicalRelation])) {
          inputs.collectFirst {
            case (child, build) if covers(child, build) =>
              build.copy(predicate = Literal.TrueLiteral)
          }
        } else {
          None
        }
      case _ => input(plan).filter { build =>
        build.base.isInstanceOf[LogicalRelation] && matches(build, AttributeMap.empty[Attribute])
      }
    }
  }

  // Keep the predicate in build coordinates until all probe branches agree.
  // UNION aligns columns by position, and each branch may have a different
  // witness. Dropping the lookup requires coverage of every branch.
  private def lookupPredicate(
      left: LogicalPlan,
      right: LogicalPlan,
      pairs: Seq[(Attribute, Attribute)],
      required: AttributeSet): Option[Expression] = {
    val keys = AttributeSet(pairs.map(_._1))
    def predicate(
        plan: LogicalPlan,
        mapped: Seq[(Attribute, Attribute)],
        nonNull: AttributeSet): Option[Expression] = for {
      witness <- lookupProbe(plan, AttributeSet(mapped.map(_._2)), nonNull)
      (probe, origins) = witness
      build <- matchingLookup(right, probe, origins, mapped, nonNull)
      aligned = AttributeMap(build.base.output.zip(probe.base.output))
      (keyFilters, otherFilters) = splitConjunctivePredicates(build.predicate)
        .partition(_.references.subsetOf(keys))
      if guaranteedByProbe(otherFilters, aligned, probe)
    } yield keyFilters.reduceOption(And).getOrElse(Literal.TrueLiteral)

    // The contributing row may be in any branch, even when aggregation
    // spans the entire UNION. Check each branch using its own scan columns.
    def unionPredicate(
        u: Union,
        sources: AttributeMap[Attribute],
        mask: Option[Expression]): Option[Expression] = {
      def branch(child: LogicalPlan): Option[Expression] = {
        val columns = AttributeMap(u.output.zip(child.output))
        def origin(key: Attribute): Attribute = columns(sources.getOrElse(key, key))
        val probe = mask.map { cond =>
          Filter(cond.transformUp { case a: Attribute => columns(a) }, child)
        }.getOrElse(child)
        predicate(probe, pairs.map { case (b, p) => b -> origin(p) },
          AttributeSet(required.toSeq.map(origin)))
      }
      branch(u.children.head).filter { first =>
        u.children.tail.forall(child => branch(child).exists(_.semanticEquals(first)))
      }
    }

    left match {
      case u: Union if !u.byName && u.outputSet.size == u.output.size =>
        unionPredicate(u, AttributeMap.empty[Attribute], None)
      case agg @ Aggregate(group, _, u: Union, _) if group.nonEmpty &&
          !u.byName && u.outputSet.size == u.output.size =>
        groupWitness(agg, AttributeSet(pairs.map(_._2)), required).flatMap {
          case (sources, mask) => unionPredicate(u, sources, mask)
        }
      case _ => predicate(left, pairs, required)
    }
  }

  // A probe row witnesses its own membership if it passes the build filters.
  // Key predicates agree across all possible witnesses. Other predicates must
  // already hold on the probe, even if projection has hidden their columns.
  private def selfLookup(join: Join): Option[LogicalPlan] = join.joinType match {
    case LeftSemi | LeftAnti | Inner | LeftOuter =>
      val membershipOnly = join.joinType == LeftSemi || join.joinType == LeftAnti
      // Membership ignores duplicates. A join returning build columns also needs
      // proof of at most one match, so every DISTINCT column must be a join key.
      val source = join.right match {
        case Aggregate(group, out, child, None) if group.nonEmpty && group == out &&
            out.forall(_.isInstanceOf[Attribute]) => Some(child)
        case other if membershipOnly => Some(other)
        case _ => None
      }
      for {
        child <- source
        conditions = lookupConditions(join)
        // A bound on a non-key build column can be satisfied by a different
        // row with the same key. Only probe-local guards have a fixed result.
        if conditions.bound.isEmpty
        equality <- conditions.keys
        terms = splitConjunctivePredicates(equality)
        pairs = terms.flatMap(lookupKey(_, join.left, join.right))
        keys = AttributeSet(pairs.map(_._1))
        if membershipOnly || join.right.outputSet.subsetOf(keys)
        if pairs.size == terms.size && pairs.forall(_._2.dataType.isInstanceOf[IntegralType])
        required = terms.zip(pairs).collect { case (_: EqualTo, (_, p)) => p }
        predicate <- lookupPredicate(join.left, child, pairs, AttributeSet(required))
        // Validate against the source column, but evaluate the replacement
        // using the aggregate output that is visible above the probe.
        projected = AttributeMap(pairs)
        if pairs.forall { case (b, p) => projected(b).semanticEquals(p) }
      } yield {
        val filter = predicate.transformUp { case a: Attribute => projected(a) }
        val matches = (required.map(IsNotNull(_)) ++ conditions.guard).foldLeft(filter)(And)
        join.joinType match {
          case LeftSemi => Filter(matches, join.left)
          case LeftAnti =>
            // An unknown filter result rejects a match and thus keeps the anti row.
            Filter(Not(EqualNullSafe(matches, Literal.TrueLiteral)), join.left)
          case _ =>
            val outer = join.joinType == LeftOuter
            val columns = join.right.output.map { col =>
              val key = projected(col)
              val value = if (outer) If(matches, key, Literal.create(null, key.dataType)) else key
              Alias(value, col.name)(col.exprId, col.qualifier, Some(col.metadata))
            }
            val rows = if (outer) join.left else Filter(matches, join.left)
            Project(join.left.output ++ columns, rows)
        }
      }
    case _ => None
  }

  // A semi or anti join on the complete grouping key keeps or rejects a whole
  // group. Summarize raw builds by key, but preserve existing summaries so
  // mergeJoined can check both group presence and HAVING in the shared scan.
  private def groupedMembership(a: Aggregate, budget: Int): Option[Join] = a.child match {
    case join @ Join(left, right, LeftSemi | LeftAnti, Some(cond), JoinHint.NONE) =>
      val terms = splitConjunctivePredicates(cond)
      val pairs = terms.flatMap(lookupKey(_, left, right))
      val keys = a.groupingExpressions
      // The merged aggregate also evaluates measures for rejected groups.
      // Exclude throwing operands and overflow-sensitive reductions.
      val total = a.aggregateExpressions.forall {
        case _: Attribute => true
        case col => ordinaryMeasure(col).exists(_.children.forall(safeValue))
      }
      if (total && pairs.size == terms.size && pairs.size == keys.size &&
          pairs.map(_._2).toSet == keys.toSet) {
        val buildKeys = pairs.map(_._1)
        val build = right match {
          case grouped: Aggregate => grouped
          // Catalyst projects away measures used only by HAVING. Keep them
          // below the projection until mergeJoined binds the group predicate.
          case Filter(_, _: Aggregate) | Project(_, Filter(_, _: Aggregate)) => right
          case _ => Aggregate(buildKeys, buildKeys, right)
        }
        // Each membership test sees the same probe columns. Lift the aggregation
        // through the entire chain before merging so each build gets its own
        // presence count and null policy. Reserve one buffer per build.
        val probe = a.copy(child = left)
        left match {
          case Join(_, _, LeftSemi | LeftAnti, _, _) if budget > 1 =>
            groupedMembership(probe, budget - 1).map { grouped =>
              join.copy(left = grouped, right = build)
            }
          case _ => Some(join.copy(left = probe, right = build))
        }
      } else None
    case _ => None
  }

  // AND and OR distribute over each other and themselves. XOR over AND
  // distributes directly. XOR over OR or XOR also needs the operand counts.
  // Null operands contribute no pairs, including a missing outer group.
  private def pairedArithmetic(f: AggregateFunction): Option[BinaryArithmetic] = f match {
    case _: BitAndAgg | _: BitOrAgg | _: BitXorAgg => f.children.head match {
      case op: BitwiseAnd if op.children.forall(_.isInstanceOf[Attribute]) => Some(op)
      case op: BitwiseOr if op.children.forall(_.isInstanceOf[Attribute]) => Some(op)
      case op: BitwiseXor if op.children.forall(_.isInstanceOf[Attribute]) => Some(op)
      case _ => None
    }
    // Distribute only wrapping BIGINT arithmetic. An INT operation could
    // overflow before SUM widens its result, and ANSI operations can throw.
    case s: Sum if s.evalContext.evalMode == EvalMode.LEGACY => s.child match {
      case op: BinaryArithmetic if op.dataType == LongType &&
          (op.isInstanceOf[Multiply] || op.isInstanceOf[Add] || op.isInstanceOf[Subtract]) &&
          op.evalContext.evalMode == EvalMode.LEGACY &&
          safeValue(op.left) && safeValue(op.right) => Some(op)
      case _ => None
    }
    case _ => None
  }

  private case class SplitMeasure(
      part: NamedExpression,
      weight: NamedExpression,
      extra: Option[(NamedExpression, NamedExpression)] = None)

  private def splitMeasure(
      col: NamedExpression,
      join: Join,
      partial: (AggregateFunction, Seq[Expression]) => NamedExpression)
      : Option[SplitMeasure] = col match {
    case Alias(AggregateExpression(f, Complete, false, filter, _), _) =>
      def left(e: Expression): Boolean = e.references.subsetOf(join.left.outputSet)
      def right(e: Expression): Boolean = e.references.subsetOf(join.right.outputSet)
      val (leftFilters, rest) =
        filter.toSeq.flatMap(splitConjunctivePredicates).partition(left)
      val (rightFilters, mixed) = rest.partition(right)
      def count(args: Seq[Expression]): Count =
        Count(if (args.isEmpty) Seq(Literal(1)) else args)

      if (mixed.nonEmpty) {
        // For L AND R AND (P OR Q), only rows passing L or R on their
        // respective side are eligible. Keep those filters on both counts
        // so the complement of P cannot bring back rows rejected by L.
        (f, mixed) match {
          case (_, Seq(cond: Or)) if filter.forall(safe) =>
            val (ps, qs) = splitDisjunctivePredicates(cond).partition(left)
            if (ps.isEmpty || qs.isEmpty || !qs.forall(right)) None else {
              val leftChoice = ps.reduceLeft(Or)
              val p = leftFilters :+ leftChoice
              val q = rightFilters :+ qs.reduceLeft(Or)
              f match {
                case Count(args) =>
                  val (xs, ys) = args.partition(left)
                  Option.when(ys.forall(right)) {
                    SplitMeasure(partial(count(xs), p), partial(count(ys), q),
                      Some(partial(count(xs), leftFilters) -> partial(count(ys), rightFilters)))
                  }
                case s: Sum if pairedArithmetic(s).exists(_.isInstanceOf[Multiply]) =>
                  // Partition the qualifying pairs into P x all and (P is
                  // not true) x Q. IF puts unknown P in the second set too.
                  val (xs, ys) = s.child.children.partition(left)
                  (xs, ys) match {
                    case (Seq(x: Attribute), Seq(y: Attribute)) if right(y) =>
                      val rest = If(leftChoice, Literal.create(null, x.dataType), x)
                      Some(SplitMeasure(partial(s.copy(child = x), p),
                        partial(s.copy(child = y), rightFilters),
                        Some(partial(s.copy(child = rest), leftFilters) ->
                          partial(s.copy(child = y), q))))
                    case _ => None
                  }
                case _: Min | _: Max | _: BitAndAgg | _: BitOrAgg | _: BitXorAgg | _: Sum
                    if f.children.head.isInstanceOf[Attribute] && (left(f) || right(f)) =>
                  val (values, partners, selected, matches) =
                    if (left(f)) (leftFilters, rightFilters, p, q)
                    else (rightFilters, leftFilters, q, p)
                  Some(SplitMeasure(partial(f, values), partial(count(Nil), matches),
                    Some(partial(f, selected) -> partial(count(Nil), partners))))
                case _ => None
              }
            }
          case _ => None
        }
      } else f match {
        case Count(args) =>
          val (leftArgs, rightArgs) = args.partition(left)
          Option.when(rightArgs.forall(right)) {
            SplitMeasure(partial(count(leftArgs), leftFilters),
              partial(count(rightArgs), rightFilters))
          }
        case _: Sum | _: BitAndAgg | _: BitOrAgg | _: BitXorAgg
            if f.children.head.isInstanceOf[BinaryArithmetic] =>
          pairedArithmetic(f).flatMap { op =>
            // Preserve operand order for subtraction, even for b.y - a.x.
            val x = op.left
            val y = op.right
            val filters = if (left(x) && right(y)) Some(leftFilters -> rightFilters)
              else if (right(x) && left(y)) Some(rightFilters -> leftFilters)
              else None
            filters.map { case (xs, ys) =>
              def factor(e: Expression): AggregateFunction =
                f.withNewChildren(Seq(e)).asInstanceOf[AggregateFunction]
              val needsParity = f.isInstanceOf[BitXorAgg] && !op.isInstanceOf[BitwiseAnd]
              val extra = (f, op) match {
                case (_: BitOrAgg, _: BitwiseXor) =>
                  Some(partial(BitAndAgg(x), xs) -> partial(BitAndAgg(y), ys))
                case (_: BitAndAgg, _: BitwiseXor) =>
                  Some(partial(BitOrAgg(x), xs) -> partial(BitOrAgg(y), ys))
                case _ if needsParity || op.isInstanceOf[Add] || op.isInstanceOf[Subtract] =>
                  Some(partial(count(Seq(x)), xs) -> partial(count(Seq(y)), ys))
                case _ => None
              }
              SplitMeasure(partial(factor(x), xs), partial(factor(y), ys), extra)
            }
          }
        case _ if left(f) =>
          Some(SplitMeasure(partial(f, leftFilters), partial(count(Nil), rightFilters)))
        case _ if right(f) =>
          Some(SplitMeasure(partial(f, rightFilters), partial(count(Nil), leftFilters)))
        case _ => None
      }
    case _ => None
  }

  // These reductions ignore nulls, so CASE WHEN p THEN x END can use
  // FILTER (WHERE p). This exposes the two sides to splitMeasure even
  // when the condition and the value reference different inputs.
  private def conditionalMeasure(col: NamedExpression): NamedExpression = col match {
    case alias @ Alias(agg @ AggregateExpression(f, Complete, false, filter, _), _)
        if f.children.size == 1 && ordinaryMeasure(col).isDefined =>
      conditionalValue(f.children.head) match {
        case Some((arm, cond)) =>
          val value = f.withNewChildren(Seq(arm)).asInstanceOf[AggregateFunction]
          // Moving the arm outside CASE may evaluate it on rejected rows.
          // Only distribute arithmetic proven safe for the paired reduction.
          val predicate = filter.map(And(_, cond)).getOrElse(cond)
          if (arm.isInstanceOf[Attribute] || pairedArithmetic(value).isDefined) {
            Alias(agg.copy(aggregateFunction = value, filter = Some(predicate)), alias.name)(
              alias.exprId, alias.qualifier, Some(alias.metadata))
          } else col
        case _ => col
      }
    case _ => col
  }

  // SUM of a 1/0 indicator counts qualifying pairs, including zero when
  // every predicate is false or unknown. An aggregate FILTER could remove
  // every pair, so only replace indicators without an additional filter.
  private def indicatorCount(col: NamedExpression): Option[NamedExpression] = col match {
    case alias @ Alias(agg @ AggregateExpression(s: Sum, Complete, false, None, _), _)
        if ordinaryMeasure(col).isDefined =>
      def countIf(cond: Expression, yes: Expression, no: Expression): Option[NamedExpression] =
        (yes, no) match {
          case (Literal(1, _), Literal(0, _)) | (Literal(1L, _), Literal(0L, _))
              if safe(cond) =>
            val count = Count(Seq(Literal(1)))
            val filtered = agg.copy(aggregateFunction = count, filter = Some(cond))
            Some(Alias(filtered, alias.name)(alias.exprId, alias.qualifier, Some(alias.metadata)))
          case _ => None
        }
      s.child match {
        case If(cond, yes, no) => countIf(cond, yes, no)
        case CaseWhen(Seq((cond, yes)), Some(no)) => countIf(cond, yes, no)
        case _ => None
      }
    case _ => None
  }

  // Limit fan-out per primary key on both sides. The secondary key can have
  // different domains in the two branches, so retain both original predicates.
  private def compactOuterKeys(
      join: Join,
      pairs: Seq[(Attribute, Attribute)]): Boolean = {
    val maxValuesPerSide = 16
    def width(key: Attribute, mask: Expression): Option[BigInt] = mask match {
      case In(a: Attribute, values) if a.semanticEquals(key) => Some(BigInt(values.size))
      case InSet(a: Attribute, values) if a.semanticEquals(key) => Some(BigInt(values.size))
      case IsNull(a: Attribute) if a.semanticEquals(key) => Some(BigInt(1))
      case _ if compactNumericKey(key) =>
        interval(key, mask).filter(r => r.lower <= r.end).map(r => r.end - r.lower + 1)
      case _ => None
    }

    val overBudget = BigInt(maxValuesPerSide + 1)
    def widths(plan: LogicalPlan, keys: Seq[Attribute]): Seq[BigInt] = {
      val masks = input(plan).toSeq.map(_.predicate)
      val terms = masks.flatMap(splitConjunctivePredicates)
      val choices = terms.map(splitDisjunctivePredicates).filter(_.size <= maxValuesPerSide)
      keys.map { key =>
        // A conjunction can bound the key with separate lower and upper tests.
        // For OR, count overlaps twice and require every arm to bound this key.
        val bounds = masks.flatMap(width(key, _)) ++ choices.map { arms =>
          arms.map(e => width(key, e).getOrElse(overBudget)).sum
        }
        bounds.foldLeft(overBudget)(_ min _)
      }
    }

    pairs.size match {
      case 1 => true
      case 2 | 3 =>
        val left = widths(join.left, pairs.map(_._2))
        val right = widths(join.right, pairs.map(_._1))
        // Exclude the same primary key on both sides. The Cartesian product
        // bounds the remaining tuples even when their columns are correlated.
        pairs.indices.exists { primary =>
          val secondary = pairs.indices.filterNot(_ == primary)
          secondary.map(left).product <= maxValuesPerSide &&
            secondary.map(right).product <= maxValuesPerSide
        }
      case _ => false
    }
  }

  // Each row occurs once per matching row on the opposite side.
  private def weightedTotal(a: Aggregate, input: Join): Option[Aggregate] = {
    // Keep the preserved input on the left for multiplicity and null extension.
    // The aggregate binds by expression ID and supplies its own output order.
    val join = input.joinType match {
      case RightOuter => input.copy(left = input.right, right = input.left, joinType = LeftOuter)
      case _ => input
    }
    val terms = splitConjunctivePredicates(join.condition.get)
    val pairs = terms.flatMap(lookupKey(_, join.left, join.right))
    // Each matched pair of groups has a single value for every join key on
    // either side. Roll up by any subset, including keys hidden from SELECT.
    val (rightKeys, leftKeys) = pairs.unzip
    val keys = (leftKeys ++ rightKeys).toSet[Expression]
    val groups = a.groupingExpressions
    // The matched groups retain both sides' key attributes. Removing duplicate
    // pairs preserves their distinct tuples, even for a subset of the keys.
    // Let the final COUNT handle nulls and duplicates across matched groups.
    val measures = a.aggregateExpressions.filterNot {
      case Alias(AggregateExpression(Count(args), Complete, true, None, _), _) =>
        args.forall(keys.contains)
      case col => groups.contains(source(col))
    }
    val cols = measures.map(c => indicatorCount(c).getOrElse(conditionalMeasure(c)))
    val functions = cols.flatMap(ordinaryMeasure)
    def onLeft(col: NamedExpression): Boolean = col.references.subsetOf(join.left.outputSet)
    val mixed = cols.filterNot(c => onLeft(c) || c.references.subsetOf(join.right.outputSet))
    lazy val split = {
      // Different pairwise measures can require the same partial. Share it before
      // applying the width limit. A reference-free count can belong to either side.
      val shared = scala.collection.mutable.Map.empty[
        (AggregateFunction, Seq[Expression]), NamedExpression]
      def partial(fn: AggregateFunction, filters: Seq[Expression]): NamedExpression = {
        def create = Alias(fn.toAggregateExpression(
          isDistinct = false, filter = filters.reduceLeftOption(And)), "_qualified")()
        if (fn.references.nonEmpty && fn.deterministic && filters.forall(_.deterministic)) {
          shared.getOrElseUpdate((fn, filters), create)
        } else create
      }
      mixed.flatMap(c => splitMeasure(c, join, partial).map(c.exprId -> _)).toMap
    }
    val full = join.joinType == FullOuter
    val outer = full || join.joinType == LeftOuter
    // A missing group contributes one null-extended row. Apply a single-side
    // COUNT(*) filter to that row, treating both false and unknown as zero.
    // The opposite group's multiplicity is applied after this substitution.
    def missingCount(col: NamedExpression): Option[Expression] = col match {
      case Alias(AggregateExpression(Count(Seq(l: Literal)), Complete, false, filter, _), _)
          if l.value != null && filter.forall(safe) =>
        Some(filter match {
          case None => Literal(1L)
          case Some(predicate) =>
            val onNull = predicate.transformUp {
              case attr: Attribute => Literal.create(null, attr.dataType)
            }
            If(onNull, Literal(1L), Literal(0L))
        })
      case _ => None
    }
    def ignoresMissing(f: AggregateFunction, side: LogicalPlan): Boolean =
      f.children.exists {
        case attr: Attribute => side.outputSet.contains(attr)
        case _ => false
      }
    if (pairs.size == terms.size && groups.forall(keys.contains) &&
        cols.nonEmpty && functions.size == cols.size &&
        (!outer || (compactOuterKeys(join, pairs) && cols.zip(functions).forall {
          case (col, f) if onLeft(col) =>
            !full || missingCount(col).isDefined || ignoresMissing(f, join.left)
          // Each factor of a split COUNT must either ignore the missing
          // row or have a known count for its own null-extended predicate.
          case (col, f) if split.contains(col.exprId) => f match {
            case _: Count =>
              val factors = split(col.exprId)
              (!full || ignoresMissing(f, join.left) || missingCount(factors.part).isDefined) &&
                (ignoresMissing(f, join.right) || missingCount(factors.weight).isDefined)
            // A direct measure is null when its side is missing. The other
            // side supplies a filtered repetition count, including when its
            // single null-extended row satisfies the filter.
            case _ if f.children.size == 1 && f.children.head.isInstanceOf[Attribute] =>
              missingCount(split(col.exprId).weight).isDefined
            case _ => pairedArithmetic(f).exists {
              case BinaryArithmetic(_: Attribute, _: Attribute) => true
              case _ => false
            }
          }
          case (col, f) => missingCount(col).isDefined || ignoresMissing(f, join.right)
        })) &&
        split.size == mixed.size && cols.zip(functions).forall { case (col, f) =>
          f.children.forall(safeValue) ||
            (split.contains(col.exprId) && pairedArithmetic(f).isDefined)
        }) {
      val parts = cols.map(c => split.get(c.exprId).map(_.part).getOrElse(c.newInstance()))
      val (leftParts, rightParts) = (parts ++ split.values.map(_.weight)).partition(onLeft)
      // Unfiltered COUNT(*) has no references. Keep each auxiliary count
      // with the measure whose eligible rows it counts.
      val (leftExtra, rightExtra) = split.values.toSeq.flatMap { m =>
        m.extra.map { case (x, y) => if (onLeft(m.part)) (x, y) else (y, x) }
      }.unzip
      def matches = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "_matches")()
      val leftCount = matches
      val rightCount = matches
      val needsLeftCount = cols.exists(c => !onLeft(c) && !split.contains(c.exprId))
      val left = Aggregate(leftKeys, leftKeys ++
        (leftParts ++ leftExtra).distinctBy(_.exprId) ++
        Option.when(needsLeftCount)(leftCount), join.left)
      val right = Aggregate(rightKeys, rightKeys ++
        (rightParts ++ rightExtra).distinctBy(_.exprId) ++
        Option.when(cols.exists(onLeft))(rightCount), join.right)
      mergeJoined(join.copy(left = left, right = right)).map { matched =>
        val totals = measures.indices.map { i =>
          val col = cols(i)
          val part = parts(i)
          val f = functions(i)
          // COUNT and legacy integral SUM wrap modulo 2^64. Multiplication
          // must wrap too, even when the session enables ANSI arithmetic.
          def joined(other: NamedExpression): Attribute =
            if (outer) other.toAttribute.withNullability(true) else other.toAttribute
          val measure = split.get(col.exprId)
          // Substitute before multiplying. A present group with zero qualifying
          // rows must stay zero even when the filter would accept a missing row.
          def extended(factor: NamedExpression): Expression = {
            val attr = joined(factor)
            missingCount(factor).map(n => Coalesce(Seq(attr, n))).getOrElse(attr)
          }
          val qualified = measure.map(m => if (outer) extended(m.weight) else joined(m.weight))
          def orOne(attr: Attribute): Expression =
            Coalesce(Seq(attr.withNullability(true), Literal(1L)))
          def weight: Expression = qualified.getOrElse {
            val opposite = if (onLeft(col)) rightCount else leftCount
            if (full || (outer && onLeft(col))) orOne(opposite.toAttribute)
            else opposite.toAttribute
          }
          val partial = if (full || (outer && !onLeft(part))) {
            extended(part)
          } else part.toAttribute
          def repeat(value: Expression, times: Expression): Expression = f match {
            case _: Count | _: Sum =>
              Multiply(value, times, NumericEvalContext(EvalMode.LEGACY))
            case _: BitXorAgg =>
              // Even repetitions cancel, but an all-null partial stays null.
              val odd = EqualTo(BitwiseAnd(times, Literal(1L)), Literal(1L))
              If(odd, value, BitwiseXor(value, value))
            case _ => value
          }
          val value = f match {
            case _: BitOrAgg | _: BitAndAgg if pairedArithmetic(f).exists(
                _.isInstanceOf[BitwiseXor]) =>
              // Some pair differs when one side has a one and the other has a zero.
              // Every pair differs when one side is all ones and the other all zeros.
              // The opposite reduction detects zeros after complementing its result.
              val (x, y) = measure.get.extra.get
              BitwiseOr(BitwiseAnd(partial, BitwiseNot(joined(y))),
                BitwiseAnd(weight, BitwiseNot(joined(x))))
            case _: BitXorAgg if pairedArithmetic(f).isDefined &&
                measure.exists(_.extra.isDefined) =>
              // Each x participates once per non-null y and vice versa.
              // For OR, use x | y = (x ^ y) ^ (x & y). The AND term
              // depends on the parity of set bits, not on the row counts.
              val (nx, ny) = measure.get.extra.get
              val xor = BitwiseXor(repeat(partial, joined(ny)), repeat(weight, joined(nx)))
              f.children.head match {
                case _: BitwiseOr => BitwiseXor(xor, BitwiseAnd(partial, weight))
                case _ => xor
              }
            case _: BitAndAgg | _: BitOrAgg | _: BitXorAgg if pairedArithmetic(f).isDefined =>
              f.children.head.withNewChildren(Seq(partial, weight))
            case _: Count if measure.exists(_.extra.isDefined) =>
              // P OR Q accepts every eligible partner for a true P. Only
              // count true Q partners for the remaining (false or null) P.
              val (nx, ny) = measure.get.extra.get
              val legacy = NumericEvalContext(EvalMode.LEGACY)
              def eligible(n: NamedExpression): Expression =
                if (outer) extended(n) else joined(n)
              val remaining = Subtract(eligible(nx), partial, legacy)
              Add(Multiply(partial, eligible(ny), legacy), Multiply(remaining, weight, legacy),
                legacy)
            case s: Sum if measure.exists(_.extra.isDefined) &&
                s.child.isInstanceOf[Multiply] =>
              // Each disjoint set contributes the product of its sums.
              // Ignore an empty set, but preserve null when both are empty.
              val (x, y) = measure.get.extra.get
              val first = Multiply(partial, weight, s.evalContext)
              val second = Multiply(joined(x), joined(y), s.evalContext)
              Coalesce(Seq(Add(first, second, s.evalContext), first, second))
            case s: Sum if measure.exists(_.extra.isDefined) &&
                pairedArithmetic(s).isDefined =>
              // SUM(x +/- y) = SUM(x) * COUNT(y) +/- SUM(y) * COUNT(x).
              // A null sum on either side leaves the entire contribution
              // null, including groups with no qualifying pairs.
              val (nx, ny) = measure.get.extra.get
              val x = Multiply(partial, joined(ny), s.evalContext)
              val y = Multiply(weight, joined(nx), s.evalContext)
              s.child.withNewChildren(Seq(x, y))
            case _ => repeat(partial, weight)
          }
          // A group with no qualifying pairs contributes zero to COUNT, but
          // no value to SUM, extrema or bitwise reductions. A sum weight
          // already propagates null and its zero is an actual contribution.
          val contribution = qualified match {
            // Partners passing their alternative take every eligible value.
            // The remaining partners take only locally selected values.
            case Some(n) if measure.exists(_.extra.isDefined) &&
                !f.isInstanceOf[Count] && pairedArithmetic(f).isEmpty =>
              val (selected, partners) = measure.get.extra.get
              val eligible = if (outer) extended(partners) else joined(partners)
              val local = joined(selected)
              lazy val rest = repeat(local,
                Subtract(eligible, n, NumericEvalContext(EvalMode.LEGACY)))
              // With a true partner, the first partial already covers every
              // non-null value. An empty local subset adds nothing to it.
              val combined = f match {
                case s: Sum => Coalesce(Seq(Add(value, rest, s.evalContext), value))
                case _: BitXorAgg => Coalesce(Seq(BitwiseXor(value, rest), value))
                case _ => value
              }
              If(EqualTo(eligible, Literal(0L)), Literal.create(null, value.dataType),
                If(GreaterThan(n, Literal(0L)), combined, repeat(local, eligible)))
            case Some(n) if !f.isInstanceOf[Count] && pairedArithmetic(f).isEmpty =>
              If(EqualTo(n, Literal(0L)), Literal.create(null, value.dataType), value)
            case _ => value
          }
          // Retain SUM for indicators. COUNT's final coalesce would turn
          // a global sum over an empty join into zero instead of null.
          col.exprId -> Alias(reducePartial(contribution, ordinaryMeasure(measures(i))), col.name)(
            col.exprId, col.qualifier, Some(col.metadata))
        }.toMap
        val output = a.aggregateExpressions.map(c => totals.getOrElse(c.exprId, c))
        a.copy(aggregateExpressions = output, child = matched)
      }
    } else None
  }

  // Compute partial measures per membership key, then roll surviving keys up
  // to the requested grouping. Retain the original grouping even when hidden
  // from SELECT so only a grand total yields a row on empty input.
  private def membershipTotal(a: Aggregate): Option[Aggregate] = {
    val child = a.child match {
      case Project(cols, j: Join) if cols.forall(_.isInstanceOf[Attribute]) => j
      case other => other
    }
    // Multiple matches repeat the same probe values. Extrema, AND, OR and
    // distinct counts ignore these repetitions, even with probe-only filters.
    // The partial reduction below still has to accept every operand and key.
    def ignoresDuplicates(col: NamedExpression): Boolean = col match {
      case Alias(AggregateExpression(_: Min | _: Max | _: BitAndAgg | _: BitOrAgg,
          Complete, false, _, _), _) => true
      case Alias(AggregateExpression(_: Count, Complete, true, _, _), _) => true
      case _ => a.groupingExpressions.contains(source(col))
    }
    val membershipJoin = child match {
      case j @ Join(left, right, Inner, Some(_), JoinHint.NONE)
          if a.references.subsetOf(left.outputSet) =>
        right match {
          // Keep the original grouping. mergeJoined must prove uniqueness
          // on the complete join key for duplicate-sensitive measures.
          case _: Aggregate | Filter(_, _: Aggregate) | Project(_, Filter(_, _: Aggregate)) =>
            j.copy(joinType = LeftSemi)
          case _ if a.aggregateExpressions.forall(ignoresDuplicates) =>
            j.copy(joinType = LeftSemi)
          case _ => j
        }
      case other => other
    }
    membershipJoin match {
      case j @ Join(_, _, Inner | LeftOuter | RightOuter | FullOuter, Some(_), JoinHint.NONE) =>
        weightedTotal(a, j)
      case j @ Join(left, right, LeftSemi | LeftAnti, Some(cond), JoinHint.NONE) =>
        val keys = splitConjunctivePredicates(cond).flatMap(lookupKey(_, left, right)).map(_._2)
        val groups = a.groupingExpressions
        val remaining = keys.filterNot(groups.contains).toSet
        // A subset can repeat across surviving keys. Keep DISTINCT in the
        // final aggregate when its inputs are available unchanged there.
        // The full key still needs only a count of qualifying groups.
        def keepFinal(col: NamedExpression): Boolean = col match {
          case Alias(AggregateExpression(Count(args), Complete, true, None, _), _) =>
            args.forall(keys.contains) && !remaining.forall(args.contains)
          case _ => groups.contains(source(col))
        }
        val cols = a.aggregateExpressions.filterNot(keepFinal)
        val partials = cols.flatMap {
          case Alias(AggregateExpression(Count(args), Complete, true, filter, _), name) =>
            partialCount(args, filter, groups).collect {
              case (fields, count) if fields.forall(remaining.contains) =>
                Alias(count, name)()
            }
          case col => ordinaryMeasure(col).map(_ => col.newInstance())
        }
        if (groups.size < keys.size && groups.forall(keys.contains) &&
            a.aggregateExpressions.exists(col => !groups.contains(source(col))) &&
            partials.size == cols.size) {
          val grouped = a.copy(groupingExpressions = keys,
            aggregateExpressions = keys ++ partials, child = j)
          groupedMembership(grouped, maxMeasures).flatMap(mergeJoined).map { matched =>
            val byOutput = AttributeMap(cols.map(_.toAttribute).zip(partials))
            val totals = a.aggregateExpressions.map { col =>
              if (keepFinal(col)) col else {
                val part = byOutput(col.toAttribute).toAttribute
                val total = col match {
                  case Alias(AggregateExpression(Count(args), Complete, true, _, _), _) =>
                    // The condition can depend on non-key columns. A positive partial
                    // count means at least one row qualified for this complete key.
                    // Deduplicate the selected tuple across surviving keys only.
                    val fields = args.flatMap(distinctField).map(_._1)
                    if (remaining.forall(fields.contains)) {
                      reducePartial(part, None)
                    } else {
                      Count(fields).toAggregateExpression(isDistinct = true,
                        filter = Some(GreaterThan(part, Literal(0L))))
                    }
                  case _ => reducePartial(part, ordinaryMeasure(col))
                }
                Alias(total, col.name)(col.exprId, col.qualifier, Some(col.metadata))
              }
            }
            a.copy(aggregateExpressions = totals, child = matched)
          }
        } else None
      case _ => None
    }
  }

  // INTERSECT and EXCEPT over distinct inputs become null-safe semi/anti joins.
  // Grouping has the same null semantics. A bit per input lets one shuffle
  // both eliminate duplicates and check membership across a left-deep chain.
  private def distinctMembership(root: Join): Option[LogicalPlan] = {
    // Compare both the projection and the join predicate by input position.
    // Only the probe may vary. A shared build can have duplicate keys.
    case class Branch(join: Join, shape: LogicalPlan, required: Boolean)

    def branch(plan: LogicalPlan, required: Boolean): Option[Branch] = plan match {
      case Aggregate(keys, out, Project(cols, j @ Join(left, right, Inner,
          Some(EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)), None)
          if keys.nonEmpty && keys == out && out == cols && cols.forall {
            case k: Attribute => k.dataType.isInstanceOf[IntegralType] ||
              k.dataType == DateType || k.dataType == StringType
            case _ => false
          } && right.deterministic =>
        Some(Branch(j, Project(cols, j.copy(left = LocalRelation(left.output))), required))
      case _ => None
    }

    def inputs(node: LogicalPlan, depth: Int): Option[Seq[Branch]] = node match {
      case Join(l, r, kind @ (LeftSemi | LeftAnti), Some(cond), JoinHint.NONE)
          if depth < Integer.SIZE - 1 && l.output.size == r.output.size =>
        val terms = splitConjunctivePredicates(cond)
        val matches = terms.size == l.output.size && terms.zip(l.output.zip(r.output)).forall {
          case (EqualNullSafe(x: Attribute, y: Attribute), (a, b)) =>
            a.dataType == b.dataType && a.nullable == b.nullable &&
              ((x == a && y == b) || (x == b && y == a))
          case _ => false
        }
        if (matches) {
          for {
            right <- branch(r, kind == LeftSemi)
            left <- inputs(l, depth + 1)
          } yield left :+ right
        } else None
      case _ => branch(node, required = true).map(Seq(_))
    }

    inputs(root, 0).filter { branches =>
      branches.tail.forall(_.shape.sameResult(branches.head.shape))
    }.map { branches =>
      val tagged = branches.zipWithIndex.map { case (b, i) =>
        val probe = b.join.left
        Project(probe.output :+ Alias(Literal(1 << i), "_set_bit")(), probe)
      }
      val union = Union(tagged)
      val joined = branches.head.join.copy(left = union)
      val mask = Alias(BitOrAgg(union.output.last).toAggregateExpression(), "_set_mask")()
      val grouped = Aggregate(root.output, root.output :+ mask, joined)
      // Require the first input and every semi input, excluding all anti inputs.
      val required = branches.indices.filter(i => branches(i).required).foldLeft(0) {
        case (bits, i) => bits | (1 << i)
      }
      Project(root.output, Filter(EqualTo(mask.toAttribute, Literal(required)), grouped))
    }
  }

  private def injectiveKeyCast(c: Cast): Boolean = (c.child.dataType, c.dataType) match {
    // Binary string equality compares the canonical signed digits. Keep the
    // integer through hashing, but never substitute it for lexical ordering.
    case (_: IntegralType, StringType) => true
    case (src: DecimalType, dst: DecimalType) =>
      src.precision <= Decimal.MAX_LONG_DIGITS && dst.precision > Decimal.MAX_LONG_DIGITS &&
        src.scale >= 0 && src.scale <= dst.scale &&
        src.precision - src.scale <= dst.precision - dst.scale
    case (src: IntegralType, dst: DecimalType) =>
      // The sign does not consume a precision digit. Even Long.MinValue
      // needs only 19 digits, though Spark infers DECIMAL(20,0) for long.
      val digits = if (src == LongType) 19 else DecimalType.forType(src).precision
      dst.precision > Decimal.MAX_LONG_DIGITS && dst.scale >= 0 &&
        dst.precision - dst.scale >= digits
    case _ => false
  }

  // Fixed, non-null text around one integer preserves binary equality and
  // nulls. Two variable fields could collide, for example (1, 23) and (12, 3).
  private def keySource(key: Expression): Option[Expression] = key match {
    case c: Cast if injectiveKeyCast(c) => Some(c.child)
    case Concat(parts) if key.dataType == StringType =>
      parts.filterNot {
        case Literal(value, StringType) => value != null
        case _ => false
      } match {
        case Seq(c: Cast) if c.dataType == StringType && injectiveKeyCast(c) => Some(c.child)
        case _ => None
      }
    case _ => None
  }

  // Only rebuild keys with a single source attribute.
  private def keyAttribute(key: Expression): Option[Attribute] =
    keySource(key).collect { case attr: Attribute => attr }

  private def withKeyAttribute(key: Expression, attr: Attribute): Expression =
    key.transformDown { case _: Attribute => attr }

  // Decode constant lookup values once so Parquet can filter the source column.
  // Parsing alone would also accept padding, leading zeros and a plus sign.
  // Re-encode with the original expression and require exact binary equality.
  private def decodeKey(key: Expression, attr: Attribute, value: Literal): Option[Literal] = {
    if (value.value == null) {
      Some(Literal.create(null, attr.dataType))
    } else {
      val (prefix, suffix) = key match {
        case Concat(parts) =>
          val (before, rest) = parts.span(_.isInstanceOf[Literal])
          def length(xs: Seq[Expression]): Int = xs.map(_.eval().toString.length).sum
          (length(before), length(rest.tail))
        case _ => (0, 0)
      }
      val text = value.value.toString
      val end = text.length - suffix
      if (prefix >= end) None else {
        val field = Literal(text.substring(prefix, end))
        val parsed = Cast(field, attr.dataType, evalMode = EvalMode.TRY).eval()
        Option(parsed).map(Literal.create(_, attr.dataType)).filter { number =>
          key.transformDown { case _: Attribute => number }.eval() == value.value
        }
      }
    }
  }

  private def narrowFilterKeys(condition: Expression): Expression = {
    // Calendar dates have a canonical spelling. Timestamp strings can
    // represent multiple instants when the local clock moves back.
    def source(key: Expression): Option[Attribute] = key match {
      case Cast(a: Attribute, StringType, _, _) if a.dataType == DateType => Some(a)
      case _ if key.dataType == StringType => keyAttribute(key)
      case _ => None
    }

    def lookup(key: Expression, values: Seq[Expression]): Option[(Attribute, Seq[Literal])] =
      for {
        attr <- source(key)
        literals = values.collect { case v: Literal => v }
        if literals.size == values.size
        decoded = literals.flatMap(decodeKey(key, attr, _))
        if decoded.size == values.size
      } yield (attr, decoded)

    condition.transformDownWithPruning(_.containsPattern(CAST)) {
      case eq @ (_: EqualTo | _: EqualNullSafe) =>
        val Seq(left, right) = eq.children
        lookup(left, Seq(right)).orElse(lookup(right, Seq(left))).map {
          case (attr, values) => eq.withNewChildren(Seq(attr, values.head))
        }.getOrElse(eq)
      case in @ In(key, values) =>
        lookup(key, values).map { case (attr, nums) => In(attr, nums) }.getOrElse(in)
    }
  }

  // A separator outside the signed integer alphabet makes field boundaries
  // unambiguous. Without one, (1, 23) and (12, 3) both encode as "123".
  private def compositeEquality(left: Concat, right: Concat): Option[Expression] = {
    val parts = left.children.zip(right.children)
    val fields = parts.zipWithIndex.collect {
      case ((Cast(a: Attribute, StringType, _, _), Cast(b: Attribute, StringType, _, _)), i)
          if a.dataType.isInstanceOf[IntegralType] && a.dataType == b.dataType =>
        (EqualTo(a, b), i)
    }
    val literals = parts.count {
      case (a @ Literal(value, StringType), b) => value != null && a == b
      case _ => false
    }
    // Limit the shuffle to two numeric columns. Wider tuples can increase
    // peak memory pressure when replacing a single string key.
    fields match {
      case Seq((a, start), (b, end)) if literals + 2 == parts.size &&
          left.children.slice(start + 1, end).exists {
            case Literal(value, _) => value.toString.exists(c => c != '-' && !c.isDigit)
            case _ => false
          } =>
        Some(And(a, b))
      case _ => None
    }
  }

  // A null field makes CONCAT null. Component comparisons have the same
  // matching rows, but can yield false instead of null. Split only ordinary
  // equality at the top level of a join predicate, never under NOT or <=>.
  private def narrowJoinKeys(condition: Expression): Expression = condition match {
    case and: And => and.mapChildren(narrowJoinKeys)
    case eq @ EqualTo(left: Concat, right: Concat)
        if left.dataType == StringType && right.dataType == StringType &&
          left.children.size == right.children.size =>
      compositeEquality(left, right).getOrElse(narrowSingleKeys(eq))
    case other => narrowSingleKeys(other)
  }

  // Compare the entire encoding, including literal values and their positions.
  // Preserve the original equality operator for null-safe joins.
  private def narrowSingleKeys(condition: Expression): Expression =
    condition.transformDownWithPruning(_.containsPattern(CAST)) {
      case eq @ (_: EqualTo | _: EqualNullSafe) =>
        val Seq(left, right) = eq.children
        (for {
          l <- keyAttribute(left)
          r <- keyAttribute(right) if l.dataType == r.dataType
          if left == withKeyAttribute(right, l)
        } yield eq.withNewChildren(Seq(l, r))).getOrElse(eq)
    }

  // Catalyst projects computed grouping keys below the aggregate. An injective
  // encoding preserves equality and nulls, so hash and shuffle the original
  // values and restore the encoding only for keys returned to the caller.
  private def narrowGroupingKeys(a: Aggregate, p: Project): Aggregate = {
    val groups = AttributeSet(a.groupingExpressions)
    val keys = p.projectList.flatMap {
      case col @ Alias(expr, _) if groups.contains(col.toAttribute) =>
        keyAttribute(expr).map(attr => (col.toAttribute, (Alias(attr, col.name)(), expr)))
      case _ => None
    }
    if (keys.isEmpty) a else {
      val replacements = AttributeMap(keys)
      // Leave a key used inside a measure or another expression untouched.
      val supported = a.aggregateExpressions.forall {
        case Alias(_: Attribute, _) => true
        case expr => !expr.references.exists(replacements.contains)
      }
      if (!supported) a else {
        val input = p.projectList.map { col =>
          replacements.get(col.toAttribute).map(_._1).getOrElse(col)
        }
        val grouping = a.groupingExpressions.map {
          case attr: Attribute if replacements.contains(attr) => replacements(attr)._1.toAttribute
          case key => key
        }
        val outputs = a.aggregateExpressions.map {
          case out @ Alias(attr: Attribute, _) if replacements.contains(attr) =>
            val (key, expr) = replacements(attr)
            out.withNewChildren(Seq(withKeyAttribute(expr, key.toAttribute)))
              .asInstanceOf[NamedExpression]
          case out => out
        }
        a.copy(groupingExpressions = grouping, aggregateExpressions = outputs,
          child = p.copy(projectList = input))
      }
    }
  }

  // Keep the narrow key through local deduplication, shuffle and final deduplication.
  // Leave shared DISTINCT sets intact if another function needs the cast.
  private def narrowDistinctCount(a: Aggregate): Aggregate = {
    val distinct = a.aggregateExpressions.flatMap(_.collect {
      case e: AggregateExpression if e.isDistinct => e
    })
    distinct match {
      case Seq(e @ AggregateExpression(Count(keys), Complete, true, None, _)) =>
        val narrow = keys.map(key => keySource(key).getOrElse(key))
        if (keys == narrow) a else {
          a.transformExpressionsDown {
            case expr: AggregateExpression if expr eq e =>
              e.copy(aggregateFunction = Count(narrow))
          }
        }
      case _ => a
    }
  }

  def apply(plan: LogicalPlan): LogicalPlan = plan.transformDown {
    case f @ Filter(cond, _) if cond.containsPattern(CAST) && f.resolved && !f.isStreaming =>
      val narrow = narrowFilterKeys(cond)
      fuse(if (narrow eq cond) f else f.copy(condition = narrow))
    case j @ Join(_, _, _, Some(cond), _) if cond.containsPattern(CAST) &&
        j.resolved && !j.isStreaming =>
      val narrow = narrowJoinKeys(cond)
      fuse(if (narrow eq cond) j else j.copy(condition = Some(narrow)))
    case a @ Aggregate(groups, _, p: Project, None) if groups.nonEmpty &&
        groups.forall(_.isInstanceOf[Attribute]) && p.projectList.exists {
          case Alias(key, _) => keyAttribute(key).isDefined
          case _ => false
        } && a.resolved && !a.isStreaming =>
      fuse(narrowDistinctCount(narrowGroupingKeys(a, p)))
    case a: Aggregate if a.hint.isEmpty && a.aggregateExpressions.exists {
          case Alias(AggregateExpression(Count(keys), Complete, true, None, _), _) =>
            keys.exists(_.containsPattern(CAST))
          case _ => false
        } && a.resolved && !a.isStreaming =>
      // The unwrapped keys may also enable membership or join aggregation.
      fuse(narrowDistinctCount(a))
    case other => fuse(other)
  }

  // UNKNOWN is not a match. Anti joins must keep such probes.
  private def filterMembership(join: Join, predicate: Expression): Filter = {
    val keep = if (join.joinType == LeftAnti) {
      Not(EqualNullSafe(predicate, Literal.TrueLiteral))
    } else {
      predicate
    }
    Filter(keep, join.left)
  }

  // Existence over integral bands depends only on their union. Compare inclusive
  // endpoints in BigInt so strict bounds cannot wrap, but emit the original
  // typed comparisons using the rows that supplied the two outer endpoints.
  private def localBandMembership(
      join: Join,
      build: LocalRelation,
      terms: Seq[Expression]): LogicalPlan = {
    val bounds = terms.flatMap(term => lookupBound(term, join).map(_ -> term))
    val probes = AttributeSet(terms.flatMap(_.references)).intersect(join.left.outputSet)
    val (low, high) = bounds.partition(_._1.minimum)
    if (probes.size != 1 || low.size != 1 || high.size != 1) {
      join
    } else {
      val ordinals = AttributeMap(build.output.zipWithIndex)
      def endpoint(pair: (Bound, Expression), step: Int): Int => Option[BigInt] = {
        val (bound, term) = pair
        val index = ordinals(bound.column)
        val offset = term match {
          case _: LessThan | _: GreaterThan => step
          case _ => 0
        }
        i => {
          val row = build.data(i)
          Option.unless(row.isNullAt(index)) {
            BigInt(row.get(index, bound.column.dataType).asInstanceOf[Number].longValue()) + offset
          }
        }
      }
      val lower = endpoint(low.head, 1)
      val upper = endpoint(high.head, -1)
      case class Band(start: BigInt, end: BigInt, first: Int, last: Int)
      val bands = build.data.indices.flatMap { i =>
        for (a <- lower(i); b <- upper(i) if a <= b) yield Band(a, b, i, i)
      }.sortBy(_.start)
      val merged = bands.foldLeft(List.empty[Band]) {
        case (prev :: tail, next) if next.start <= prev.end + 1 =>
          val union = if (next.end <= prev.end) prev else {
            prev.copy(end = next.end, last = next.last)
          }
          union :: tail
        case (acc, next) => next :: acc
      }
      def comparison(pair: (Bound, Expression), i: Int): Expression = {
        val (bound, term) = pair
        term.transformUp {
          case a: Attribute if a.semanticEquals(bound.column) =>
            Literal.create(build.data(i).get(ordinals(a), a.dataType), a.dataType)
        }
      }
      // Keep the same scan predicate budget as localComparisons.
      val maxBands = 8
      if (merged.size > maxBands) {
        join
      } else {
        val masks = merged.map[Expression] { band =>
          And(comparison(low.head, band.first), comparison(high.head, band.last))
        }
        filterMembership(join, masks.reduceLeftOption(Or).getOrElse(Literal.FalseLiteral))
      }
    }
  }

  // For semi and anti joins one witness suffices. Substitute the entire build
  // row at once so a key and its bounds cannot match different rows.
  private def localComparisons(
      join: Join,
      build: LocalRelation,
      input: LogicalPlan,
      buildLeft: Boolean,
      condition: Expression): LogicalPlan = {
    val membershipOnly = join.joinType == LeftSemi || join.joinType == LeftAnti
    // Bound the expanded predicate to 24 comparisons and at most eight rows.
    val maxRows = 8
    val maxComparisons = 24
    // Equal decimal types have the same scale. The interval proof uses their
    // exact unscaled longs, while the generated comparisons retain the scale.
    def supported(term: Expression): Boolean = term match {
      case _: EqualTo | _: EqualNullSafe | _: LessThan | _: LessThanOrEqual |
          _: GreaterThan | _: GreaterThanOrEqual =>
        term.children match {
          case Seq(x: Attribute, y: Attribute) if x.dataType == y.dataType &&
              (compactNumericKey(x) || x.dataType == DateType) =>
            lookupKey(EqualTo(x, y), input, build).isDefined
          case _ => false
        }
      case _ => false
    }
    // A two-axis test needs four bounds. Count leaves independently
    // of association, but substitute into the original tree to preserve AND/OR.
    val maxTerms = 4
    def leaves(e: Expression, depth: Int): Seq[Expression] = e match {
      case _: And | _: Or if depth > 0 => e.children.flatMap(leaves(_, depth - 1))
      case _ => Seq(e)
    }
    val alternatives = condition.isInstanceOf[Or]
    val comparisons = if (membershipOnly || alternatives) {
      leaves(condition, maxTerms - 1)
    } else {
      splitConjunctivePredicates(condition)
    }
    if (build.data.sizeIs > maxRows || comparisons.size > maxTerms ||
        build.data.size * comparisons.size > maxComparisons ||
        !comparisons.forall(supported)) {
      join
    } else {
      val ordinals = AttributeMap(build.output.zipWithIndex)
      val matches = build.data.map { row =>
        condition.transformUp {
          case a: Attribute if ordinals.contains(a) =>
            Literal.create(row.get(ordinals(a), a.dataType), a.dataType)
        }
      }
      if (alternatives && !membershipOnly) {
        // Both arms may match the same row. Expand once per build row, never per arm.
        // Keep null bounds because the other arm can still evaluate to true.
        if (smallRangeBuild(build, maxColumns = 5)) {
          expandOverlappingRanges(join, build, input, buildLeft, matches)
        } else {
          join
        }
      } else if (!membershipOnly) {
        val keys = comparisons.flatMap(lookupKey(_, input, build))
        keys match {
          case Seq() if join.joinType == Inner =>
            // Spark may fold inferred IS NOT NULL filters into the local table
            // after this rule runs. Count only rows with usable bounds now.
            val bounds = build.output.indices.filter(i =>
              condition.references.contains(build.output(i)))
            val (rows, masks) = build.data.zip(matches).filterNot { case (row, _) =>
              bounds.exists(row.isNullAt)
            }.unzip
            localRangeLookup(join, build.copy(data = rows), input, buildLeft, masks)
          case Seq() => localRangeLookup(join, build, input, buildLeft, matches)
          case Seq((key, _)) if comparisons.size == 3 =>
            localRangeLookup(join, build, input, buildLeft, matches, Some(ordinals(key)))
          case _ => join
        }
      } else {
        matches.distinct.reduceLeftOption(Or).map(filterMembership(join, _)).getOrElse(join)
      }
    }
  }

  private def smallRangeBuild(build: LocalRelation, maxColumns: Int): Boolean = {
    // A label is only projected, never compared. Bound the bytes each match
    // can replicate per probe row without truncating multibyte strings.
    val maxLabelBytes = 32
    build.output.size <= maxColumns &&
      build.output.zipWithIndex.forall { case (a, i) =>
        compactNumericKey(a) || a.dataType == DateType ||
          (a.dataType == StringType && build.data.forall { row =>
            row.isNullAt(i) || row.getUTF8String(i).numBytes() <= maxLabelBytes
          })
      }
  }

  // A projection can replace the join only when each probe matches
  // at most one row. Check for overlap before removing any duplicate masks.
  private def localRangeLookup(
      join: Join,
      build: LocalRelation,
      input: LogicalPlan,
      buildLeft: Boolean,
      masks: Seq[Expression],
      keyIndex: Option[Int] = None): LogicalPlan = {
    val terms = masks.headOption.toSeq.flatMap(splitConjunctivePredicates)
    val probes = terms.collect {
      case c @ (_: LessThan | _: LessThanOrEqual | _: GreaterThan | _: GreaterThanOrEqual) =>
        c.references
    }.flatten.distinct
    // Allow two bounds per axis and one payload column.
    val boxes = probes.size == 2 && keyIndex.isEmpty && terms.size == 4
    val supported = smallRangeBuild(build, if (boxes) 5 else 3)
    if (!supported || (!boxes && (probes.size != 1 || terms.size > 3))) {
      join
    } else {
      val oriented = masks.map { mask =>
        mask.transformUp {
          case LessThan(l: Literal, a: Attribute) => GreaterThan(a, l)
          case LessThanOrEqual(l: Literal, a: Attribute) => GreaterThanOrEqual(a, l)
          case GreaterThan(l: Literal, a: Attribute) => LessThan(a, l)
          case GreaterThanOrEqual(l: Literal, a: Attribute) => LessThanOrEqual(a, l)
        }
      }
      val ranges = oriented.zipWithIndex.flatMap { case (mask, i) =>
        interval(probes.head, mask).map(_ -> i)
      }.sortBy(_._1.lower)
      // Equal ranges on different keys cannot multiply a probe. Keep nulls in
      // one partition so null-safe equality gets the same overlap check.
      val partitions = ranges.groupBy { case (_, i) =>
        keyIndex.map(k => build.data(i).get(k, build.output(k).dataType))
      }
      val overlaps = if (boxes) {
        // Neighbours in one ordering do not suffice for rectangles.
        !disjointBoxes(probes.map(key => oriented.map(interval(key, _))))
      } else partitions.values.exists { sorted =>
        sorted.zip(sorted.tail).exists { case ((a, _), (b, _)) => a.end >= b.lower }
      }
      if (ranges.size != masks.size || ranges.exists { case (r, _) => r.lower > r.end }) {
        join
      } else if (overlaps) {
        // Keep keyed joins on the hash path.
        if (keyIndex.isEmpty) {
          expandOverlappingRanges(join, build, input, buildLeft, masks)
        } else {
          join
        }
      } else {
        // Only an unpartitioned inner join can identify a row from the upper
        // bound alone. Otherwise test the full mask, including the key.
        val outer = join.joinType != Inner
        val child = if (outer) input else Filter(masks.reduceLeft(Or), input)
        val columns = build.output.zipWithIndex.map { case (attr, ordinal) =>
          val branches = ranges.map { case (r, i) =>
            val test = if (outer || keyIndex.isDefined || boxes) r.mask else r.test
            test -> Literal.create(build.data(i).get(ordinal, attr.dataType), attr.dataType)
          }
          val value = if (outer) {
            CaseWhen(branches)
          } else if (branches.size == 1) {
            branches.head._2
          } else {
            CaseWhen(branches.init, Some(branches.last._2))
          }
          Alias(value, attr.name)(exprId = attr.exprId, qualifier = attr.qualifier,
            explicitMetadata = Some(attr.metadata))
        }
        Project(if (buildLeft) columns ++ input.output else input.output ++ columns, child)
      }
    }
  }

  // Overlapping bands can produce several matches for one probe. Emit one
  // candidate per build row, including duplicates. Only outer joins need a
  // null-extended candidate when no comparison is true. UNKNOWN is not a match.
  private def expandOverlappingRanges(
      join: Join,
      build: LocalRelation,
      input: LogicalPlan,
      buildLeft: Boolean,
      masks: Seq[Expression]): LogicalPlan = {
    // Bound replication to four narrow build rows plus an optional outer row.
    if (masks.isEmpty || masks.size > 4 || input.output.size > 4 ||
        !input.output.forall(a => compactNumericKey(a) || a.dataType == DateType)) {
      join
    } else {
      val values = input.output.map(a => Alias(a, a.name)())
      val flags = masks.map(m => Alias(Coalesce(Seq(m, Literal.FalseLiteral)), "_hit")())
      val projected = Project(values ++ flags, input)
      val probe = values.map(_.toAttribute)
      def candidate(payload: Seq[Literal], keep: Expression): Seq[Expression] =
        (if (buildLeft) payload ++ probe else probe ++ payload) :+ keep

      val hits = flags.map(_.toAttribute)
      val matches = build.data.zip(hits).map { case (row, hit) =>
        val payload = build.output.zipWithIndex.map { case (a, i) =>
          Literal.create(row.get(i, a.dataType), a.dataType)
        }
        candidate(payload, hit)
      }
      val rows = if (join.joinType == Inner) {
        matches
      } else {
        matches :+ candidate(build.output.map(a => Literal.create(null, a.dataType)),
          Not(hits.reduceLeft[Expression](Or)))
      }
      val keep = AttributeReference("_keep", BooleanType, nullable = false)()
      val expanded = Expand(rows, join.output :+ keep, projected)
      Project(join.output, Filter(keep, expanded))
    }
  }

  // Match whole tuples. Independent IN lists would admit combinations absent from the build.
  private def localTuples(
      join: Join,
      build: LocalRelation,
      input: LogicalPlan,
      buildLeft: Boolean,
      terms: Seq[Expression]): LogicalPlan = {
    // Bound both the scan predicate and the CASE for an optional payload.
    val maxRows = 8
    val maxComparisons = 24
    if (build.output.size > terms.size + 1 ||
        build.data.sizeIs > math.min(maxRows, maxComparisons / terms.size)) {
      join
    } else {
      val keys = terms.flatMap { term =>
        lookupKey(term, input, build).collect {
          case (key, probe) if key.dataType == probe.dataType &&
              (key.dataType.isInstanceOf[IntegralType] || key.dataType == DateType) =>
            key.exprId -> (probe, term.isInstanceOf[EqualNullSafe])
        }
      }.toMap
      val keyIndices = build.output.indices.filter(i => keys.contains(build.output(i).exprId))
      if (keyIndices.size != terms.size || keys.size != terms.size || !build.output.forall { a =>
          a.dataType.isInstanceOf[IntegralType] || a.dataType == DateType
        }) {
        join
      } else {
        def keyAt(i: Int): (Attribute, Boolean) = keys(build.output(i).exprId)
        // A null in an ordinary equality can never match. For all remaining
        // rows use two-valued tests so NOT also retains unmatched null probes.
        val rows = build.data.filter { row =>
          keyIndices.forall(i => keyAt(i)._2 || !row.isNullAt(i))
        }
        val masks = rows.map { row =>
          val tests = keyIndices.map { i =>
            val probe = keyAt(i)._1
            val value = Literal.create(row.get(i, probe.dataType), probe.dataType)
            EqualNullSafe(probe, value)
          }
          tests.reduceLeft[Expression](And)
        }
        val unique = masks.distinct
        val outer = join.joinType == LeftOuter || join.joinType == RightOuter
        val projectBuild = outer || join.joinType == Inner
        if (unique.isEmpty || (projectBuild && unique.size != masks.size)) {
          join
        } else {
          val matches = unique.reduceLeft[Expression](Or)
          val child = if (outer) input else {
            Filter(if (join.joinType == LeftAnti) Not(matches) else matches, input)
          }
          if (projectBuild) {
            val columns = build.output.zipWithIndex.map { case (attr, i) =>
              val value = keys.get(attr.exprId) match {
                // Even a matching component must be null on an unmatched tuple.
                case Some((probe, _)) if outer =>
                  If(matches, probe, Literal.create(null, attr.dataType))
                case Some((probe, _)) => probe
                // Use the same row mask for the value as for membership.
                case None => CaseWhen(masks.zip(rows).map { case (mask, row) =>
                  mask -> Literal.create(row.get(i, attr.dataType), attr.dataType)
                })
              }
              Alias(value, attr.name)(exprId = attr.exprId, qualifier = attr.qualifier,
                explicitMetadata = Some(attr.metadata))
            }
            Project(if (buildLeft) columns ++ input.output else input.output ++ columns, child)
          } else {
            child
          }
        }
      }
    }
  }

  // Small VALUES relations already contain the complete build side. A membership
  // filter avoids a broadcast and lets Parquet reject row groups before decoding.
  private def localMembership(
      join: Join,
      build: LocalRelation,
      buildLeft: Boolean = false): LogicalPlan = {
    val input = if (buildLeft) join.right else join.left
    // Bound planning work and the size of the predicate sent to each scan.
    val maxLocalRows = 256
    // Bound the total number of CASE branches across all payload columns.
    val maxPayloadBranches = 8
    val outer = join.joinType == LeftOuter || join.joinType == RightOuter
    val projectBuild = outer || join.joinType == Inner
    def supported(a: Attribute): Boolean =
      a.dataType.isInstanceOf[IntegralType] || a.dataType == DateType
    join.condition match {
      case Some(condition: And) =>
        // A unique key selects at most one build row. Test its bounds after
        // projecting that row so the key filter can still reach the scan.
        val (keys, bounds) = splitConjunctivePredicates(condition).partition {
          case _: EqualTo | _: EqualNullSafe => true
          case _ => false
        }
        if (join.joinType == Inner && build.data.sizeIs <= maxLocalRows &&
            keys.size == 1 && bounds.nonEmpty &&
            bounds.forall(term => lookupBound(term, join).isDefined)) {
          // Null bounds never match, even with null-safe key equality. Exclude
          // these rows before checking uniqueness, as Spark's inferred filters do.
          val required = AttributeSet(bounds.flatMap(_.references))
          val indices = build.output.indices.filter(i => required.contains(build.output(i)))
          val rows = build.data.filterNot(row => indices.exists(row.isNullAt))
          val lookup = join.copy(condition = Some(keys.head))
          localMembership(lookup, build.copy(data = rows), buildLeft) match {
            case p: Project => Filter(bounds.reduceLeft(And), p)
            case _ if bounds.size == 2 =>
              localComparisons(join, build.copy(data = rows), input, buildLeft, condition)
            case _ => join
          }
        } else if (!projectBuild && keys.isEmpty && bounds.size == 2 &&
            build.data.sizeIs > 8 && build.data.sizeIs <= maxLocalRows) {
          localBandMembership(join, build, bounds)
        } else if (keys.size >= 2 && bounds.isEmpty) {
          localTuples(join, build, input, buildLeft, keys)
        } else {
          localComparisons(join, build, input, buildLeft, condition)
        }
      case Some(condition: Or) if !projectBuild && build.data.sizeIs > 8 &&
          build.data.sizeIs <= maxLocalRows =>
        // A witness for any disjunct suffices, even when different rows supply
        // the keys. Reuse each single comparison's null handling. An anti join
        // keeps a probe only if every arm independently keeps it.
        val arms = splitDisjunctivePredicates(condition)
        // Count both bounds against the comparison budget. Within a range
        // the endpoints must come from one row, even if another arm matches.
        val maxTerms = 4
        if (arms.size > maxTerms || arms.size + arms.count(_.isInstanceOf[And]) > maxTerms) {
          join
        } else {
          val filters = arms.map {
            case And(a, b) => localBandMembership(join, build, Seq(a, b))
            case arm: BinaryComparison => localMembership(join.copy(condition = Some(arm)), build)
            case _ => join
          }.collect { case Filter(keep, _) => keep }
          if (filters.size != arms.size) {
            join
          } else {
            val keep = if (join.joinType == LeftAnti) filters.reduceLeft(And)
              else filters.reduceLeft(Or)
            Filter(keep, input)
          }
        }
      case Some(condition: Or) =>
        localComparisons(join, build, input, buildLeft, condition)
      case Some(condition @ (_: LessThan | _: LessThanOrEqual |
          _: GreaterThan | _: GreaterThanOrEqual))
          if !projectBuild && build.data.sizeIs <= maxLocalRows =>
        // A single inequality needs only the most permissive non-null bound.
        // Keep the original operand order and strictness for the scan predicate.
        lookupBound(condition, join).map { bound =>
          val key = bound.column
          val index = build.output.indexWhere(_.exprId == key.exprId)
          val values = build.data.iterator.filterNot(_.isNullAt(index))
            .map(_.get(index, key.dataType))
          val ordering = TypeUtils.getInterpretedOrdering(key.dataType)
          val limit = if (bound.minimum) values.minOption(ordering) else values.maxOption(ordering)
          val matches = limit.map { value =>
            condition.transformUp {
              case a: Attribute if a.semanticEquals(key) => Literal.create(value, key.dataType)
            }
          }.getOrElse(Literal.FalseLiteral)
          filterMembership(join, matches)
        }.getOrElse(join)
      case Some(eq @ (_: EqualTo | _: EqualNullSafe)) if build.data.sizeIs <= maxLocalRows =>
        val result = for {
          (key, probe) <- lookupKey(eq, input, build)
          if probe.dataType == key.dataType && supported(key)
          if !projectBuild || build.output.size == 1 ||
            (build.data.sizeIs <= maxPayloadBranches / (build.output.size - 1) &&
              build.output.forall(supported))
          index = build.output.indexWhere(_.exprId == key.exprId)
          if index >= 0
          nonNull = build.data.iterator.filterNot(_.isNullAt(index))
            .map(_.get(index, key.dataType)).toSeq
          values = nonNull.toSet
          if values.nonEmpty
          nulls = build.data.size - nonNull.size
          matchNull = eq.isInstanceOf[EqualNullSafe] && nulls > 0
          // A projection cannot multiply rows. Ordinary equality never
          // matches null rows, so repeated nulls are harmless in that case.
          if !projectBuild ||
            (values.size == nonNull.size && (!matchNull || nulls == 1))
        } yield {
          val anti = join.joinType == LeftAnti
          val in = InSet(probe, values)
          val test = if (anti) Not(in) else in
          val child = if (outer) {
            input
          } else {
            Filter(if (anti != matchNull) Or(IsNull(probe), test) else test, input)
          }
          if (projectBuild) {
            val columns = build.output.zipWithIndex.map { case (attr, ordinal) =>
              val value = if (ordinal == index) {
                // An unmatched outer probe has a null build key. A null-safe
                // match on null also yields null here, but can carry a payload.
                if (outer) If(in, probe, Literal.create(null, key.dataType)) else probe
              } else {
                val branches = build.data.iterator.filter(row => matchNull || !row.isNullAt(index))
                  .map { row =>
                    val k = Literal.create(row.get(index, key.dataType), key.dataType)
                    val v = Literal.create(row.get(ordinal, attr.dataType), attr.dataType)
                    EqualNullSafe(probe, k) -> v
                  }.toSeq
                CaseWhen(branches)
              }
              Alias(value, attr.name)(exprId = attr.exprId, qualifier = attr.qualifier,
                explicitMetadata = Some(attr.metadata))
            }
            Project(if (buildLeft) columns ++ input.output else input.output ++ columns, child)
          } else {
            child
          }
        }
        result.getOrElse(join)
      case _ => join
    }
  }

  // Spark may infer non-null filters before folding a local relation. Ignore
  // only checks already implied by a null-rejecting comparison on that key.
  private def impliedNullChecks(
      filter: Expression,
      build: LocalRelation,
      condition: Expression): Boolean = {
    val comparisons = splitConjunctivePredicates(condition).collect {
      case c @ (_: EqualTo | _: LessThan | _: LessThanOrEqual |
          _: GreaterThan | _: GreaterThanOrEqual) => c
    }
    splitConjunctivePredicates(filter).forall {
      case IsNotNull(a: Attribute) =>
        build.outputSet.contains(a) && comparisons.exists(_.children.contains(a))
      case _ => false
    }
  }

  private def fuse(plan: LogicalPlan): LogicalPlan = plan match {
    // Column pruning can leave a projection above inferred null checks until
    // Spark folds the local relation. Membership needs only the original keys.
    case j @ Join(left, Project(cols, child @ (_: LocalRelation | Filter(_, _: LocalRelation))),
        LeftSemi | LeftAnti, Some(cond), JoinHint.NONE)
        if j.resolved && !j.isStreaming && cols.forall(_.isInstanceOf[Attribute]) &&
          left.outputSet.intersect(child.outputSet).isEmpty =>
      child match {
        case Filter(filter, build: LocalRelation) if impliedNullChecks(filter, build, cond) =>
          localMembership(j, build)
        case build: LocalRelation => localMembership(j, build)
        case _ => j
      }
    case j @ Join(_, Filter(filter, build: LocalRelation), Inner | LeftOuter | LeftSemi | LeftAnti,
        Some(cond), JoinHint.NONE) if j.resolved && !j.isStreaming &&
          impliedNullChecks(filter, build, cond) =>
      localMembership(j, build)
    case j @ Join(_, build: LocalRelation, Inner | LeftOuter | LeftSemi | LeftAnti, _,
        JoinHint.NONE)
        if j.resolved && !j.isStreaming =>
      localMembership(j, build)
    case j @ Join(Filter(filter, build: LocalRelation), _, Inner | RightOuter, Some(cond),
        JoinHint.NONE)
        if j.resolved && !j.isStreaming && impliedNullChecks(filter, build, cond) =>
      localMembership(j, build, buildLeft = true)
    case j @ Join(build: LocalRelation, _, Inner | RightOuter, _, JoinHint.NONE)
        if j.resolved && !j.isStreaming =>
      localMembership(j, build, buildLeft = true)
    case a: Aggregate if a.hint.isEmpty && a.aggregateExpressions.size <= maxMeasures &&
        a.aggregateExpressions.exists {
          case Alias(AggregateExpression(c @ (_: Count | _: Sum | _: Average),
              Complete, true, filter, _), _) =>
            filter.isDefined || c.children.exists(e => distinctField(e).exists(_._2.isDefined))
          case _ => false
        } && a.resolved && !a.isStreaming =>
      // Prefer sharing the membership scan before rewriting conditional
      // distinct measures into a separate grouping.
      membershipTotal(a).orElse(filteredTotals(a)).getOrElse(a)
    case a @ Aggregate(_, _, u: Union, None) if !u.byName && !u.allowMissingCol &&
        u.children.size >= 2 && u.children.size <= maxMeasures && a.resolved &&
        !a.isStreaming =>
      mergeUnionScan(a, u).getOrElse(a)
    case a: Aggregate if a.groupingExpressions.isEmpty && a.hint.isEmpty &&
        a.aggregateExpressions.size < maxMeasures && a.resolved && !a.isStreaming =>
      membershipTotal(a).getOrElse(a)
    case a: Aggregate if a.child.isInstanceOf[Join] && a.groupingExpressions.nonEmpty &&
        a.hint.isEmpty && a.resolved && !a.isStreaming =>
      groupedMembership(a, maxMeasures).flatMap(mergeJoined)
        .orElse(membershipTotal(a)).getOrElse(a)
    // Column pruning can hide join keys that are not used by the final rollup.
    case a @ Aggregate(_, _, Project(cols,
        join @ Join(_, _, Inner | LeftOuter | RightOuter | FullOuter, Some(_), JoinHint.NONE)), _)
        if a.groupingExpressions.nonEmpty && a.hint.isEmpty && a.resolved && !a.isStreaming &&
          cols.forall(_.isInstanceOf[Attribute]) =>
      weightedTotal(a, join).getOrElse(a)
    case u: Union if !u.byName && u.resolved && !u.isStreaming =>
      mergeUnion(u).getOrElse(u)
    case j @ Join(_, _, Inner | LeftOuter | RightOuter | FullOuter | LeftSemi | LeftAnti,
        Some(_: EqualTo | _: EqualNullSafe | _: And),
        JoinHint.NONE)
        if j.resolved && !j.isStreaming =>
      selfLookup(j).orElse(distinctMembership(j)).orElse(mergeJoined(j))
        .orElse(mergeTrailingSummaries(j)).getOrElse(j)
    case j @ Join(_, _, Inner | Cross, None, JoinHint.NONE) =>
      mergeTotals(j)
    case p @ Project(cols, child) if cols.exists(_.containsPattern(SCALAR_SUBQUERY)) &&
        cols.forall(_.deterministic) =>
      // Branch masks can reuse a bound from the scan predicate. Turning
      // only the projected copy into a cross join would compute it twice.
      val bounds = if (child.containsPattern(SCALAR_SUBQUERY)) {
        child.collect { case Filter(cond, _) =>
          cond.collect { case s: ScalarSubquery => s.exprId }
        }.flatten.toSet
      } else Set.empty[ExprId]
      val subs = cols.flatMap(_.collect {
        case s: ScalarSubquery if !s.isCorrelated && s.joinCond.isEmpty && s.hint.isEmpty &&
            s.plan.output.size == 1 && !bounds.contains(s.exprId) => s
      }).distinctBy(_.exprId)
      // An unrelated scalar (or an unsupported aggregate) must not prevent
      // sharing other scans. Group by the same canonical input used by sameResult.
      val groups = subs.flatMap { sub =>
        sub.plan match {
          case a: Aggregate if eligible(a) =>
            input(a.child).map(i => summarySource(i.base).canonicalized -> sub)
          case _ => None
        }
      }.groupMap(_._1)(_._2).values.filter(_.size > 1).toSeq.sortBy(_.head.exprId.id)
      val (source, replacements) = groups.foldLeft((child, Map.empty[ExprId, Attribute])) {
        case ((current, attrs), group) =>
          merge(group.map(_.plan)) match {
            case Some(agg) if agg.outputSet.intersect(current.outputSet).isEmpty =>
              val joined = current match {
                case _: OneRowRelation => agg
                case _ => Join(current, agg, Cross, None, JoinHint.NONE)
              }
              (joined, attrs ++ group.map(_.exprId).zip(agg.output))
            case _ => (current, attrs)
          }
      }
      if (replacements.isEmpty) p else {
        p.copy(child = source).transformExpressionsUp {
          case s: ScalarSubquery if replacements.contains(s.exprId) => replacements(s.exprId)
        }
      }
    case _ => plan
  }
}
