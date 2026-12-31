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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import scala.jdk.CollectionConverters._
import scala.language.existentials
import scala.util.control.NonFatal

import org.apache.hadoop.fs.{EtagSource, FileStatus}
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.io.api.Binary
import org.apache.parquet.schema.LogicalTypeAnnotation.DecimalLogicalTypeAnnotation

import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Sum}
import org.apache.spark.sql.catalyst.plans.{LeftAnti, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical._
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types.{Decimal, DecimalType, LongType}
import org.apache.spark.util.ThreadUtils

/**
 * Overflow-proven Decimal64 narrowing for repeatable Parquet inputs. Bounds are absolute unscaled
 * integers. Check every intermediate against both its original precision and Decimal64.
 * A row count times the maximum magnitude bounds every subset, including unordered
 * partial reductions. Never substitute a cardinality estimate or assume a unique join key.
 */
private[shims] object GpuDecimalBoundsNarrowing {
  private val SplitShift = 23
  private val SplitBase = 1L << SplitShift
  private val SplitMask = SplitBase - 1L

  private def limit(p: Int): BigInt = BigInt(10).pow(p.min(18)) - 1
  private def fullLimit(p: Int): BigInt = BigInt(10).pow(p) - 1

  private[shims] def fits(bound: BigInt, rows: BigInt, precision: Int): Boolean =
    bound >= 0 && rows >= 0 && bound <= limit(18) && bound * rows <= limit(precision)

  private[shims] def fitsSplit(bound: BigInt, rows: BigInt, precision: Int): Boolean =
    precision > 18 && bound >= 0 && rows > 0 && bound <= (BigInt(10).pow(16) - 1) &&
      bound * rows <= fullLimit(precision) &&
      ((bound >> SplitShift) + 1) * rows <= limit(18) &&
      rows * SplitMask <= limit(18)

  private case class ObjectId(path: String, length: Long, etag: String)
  private case class Snapshot(files: Vector[ObjectId], columns: Seq[(String, DecimalType)])
  private[shims] case class Summary(rows: BigInt, bounds: Map[String, BigInt])

  // Each session retains only small summaries of immutable S3/file objects. A fresh
  // listing with a missing or different ETag cannot hit the old proof. Preserve
  // multiplicity: the same file occurring twice must contribute twice to SUM.
  private[shims] class FooterCache {
    private val recent = new java.util.LinkedHashMap[Snapshot, Summary](32, 0.75f, true) {
      override def removeEldestEntry(e: java.util.Map.Entry[Snapshot, Summary]): Boolean =
        size() > 32
    }

    def resolve(files: Vector[FileStatus], columns: Seq[(String, DecimalType)])
        (load: => Summary): Summary = {
      val ids = files.collect {
        case f: EtagSource if f.getPath.toUri.getScheme == "s3a" &&
            Option(f.getEtag).exists(_.nonEmpty) =>
          ObjectId(f.getPath.toString, f.getLen, f.getEtag)
        case f if !f.isInstanceOf[EtagSource] && f.getLen > 0 && f.getModificationTime > 0 =>
          ObjectId(f.getPath.toString, f.getLen, s"m:${f.getModificationTime}")
      }
      if (ids.isEmpty || ids.size != files.size || ids.size > 16384) load
      else {
        val key = Snapshot(ids, columns)
        Option(recent.synchronized(recent.get(key))).getOrElse {
          val value = load
          recent.synchronized { recent.put(key, value) }
          value
        }
      }
    }
  }
}

private[shims] class GpuDecimalBoundsNarrowing extends Rule[LogicalPlan] {
  import GpuDecimalBoundsNarrowing._

  private val summaries = new FooterCache
  private case class Facts(rows: Option[BigInt], bounds: Map[ExprId, BigInt])
  private val unknown = Facts(None, Map.empty)
  private case class Value(raw: Expression, max: BigInt, scale: Int)

  private def magnitude(x: Any): BigInt = x match {
    case v: Long => BigInt(v).abs
    case v: Int => BigInt(v).abs
    case v: Binary => BigInt(v.getBytes).abs
    case _ => throw new IllegalArgumentException("unsupported Parquet decimal statistics")
  }

  private def footer(fs: HadoopFsRelation, attrs: Seq[Attribute]): Facts = {
    val session = fs.sparkSession.sessionState
    val decimals = attrs.collect {
      case a if a.dataType.isInstanceOf[DecimalType] &&
          fs.dataSchema.fieldNames.contains(a.name) => a
    }
    if (decimals.isEmpty || session.conf.parquetFieldIdReadEnabled ||
        fs.dataSchema.fieldNames.map(_.toLowerCase(java.util.Locale.ROOT)).distinct.length !=
          fs.dataSchema.length) {
      unknown
    } else try {
      val files = fs.location.listFiles(Nil, Nil).iterator.flatMap(_.files)
        .map(_.fileStatus).toVector
      val columns = decimals.map(a => a.name -> a.dataType.asInstanceOf[DecimalType])
      val summary = summaries.resolve(files, columns) {
        val hadoop = session.newHadoopConfWithOptions(fs.options)
        hadoop.setClassLoader(
          Option(Thread.currentThread().getContextClassLoader).getOrElse(getClass.getClassLoader))
        var rows = BigInt(0)
        var bounds = decimals.map(a => a.name -> BigInt(0)).toMap
        def read(file: FileStatus) = {
          val input = HadoopInputFile.fromStatus(file, hadoop)
          scala.util.Using.resource(ParquetFileReader.open(input))(_.getFooter)
        }
        // Hide S3 request latency while bounding both concurrent requests and
        // retained metadata. A failed batch still invalidates the entire proof.
        val remote = files.nonEmpty && files.forall(_.getPath.toUri.getScheme == "s3a")
        val threads = if (remote) 128 else 8
        files.iterator.grouped(if (remote) 1024 else 256).flatMap { batch =>
          if (batch.size == 1) batch.map(read)
          else ThreadUtils.parmap(batch, "decimalFooters", threads.min(batch.size))(read)
        }.foreach { metadata =>
          metadata.getBlocks.asScala.foreach { block =>
            require(block.getRowCount >= 0)
            rows += block.getRowCount
            val cols = block.getColumns.asScala.filter(_.getPath.size() == 1)
            decimals.foreach { a =>
              val dt = a.dataType.asInstanceOf[DecimalType]
              val matching = cols.filter(_.getPath.toArray.head == a.name)
              val bound = matching.headOption.filter(_ => matching.size == 1).flatMap { c =>
                val stats = c.getStatistics
                c.getPrimitiveType.getLogicalTypeAnnotation match {
                  case d: DecimalLogicalTypeAnnotation if d.getScale == dt.scale &&
                      d.getPrecision == dt.precision && stats != null && stats.hasNonNullValue =>
                    Some(magnitude(stats.genericGetMin).max(magnitude(stats.genericGetMax)))
                  case _ => None
                }
              }
              bounds = bounds.updatedWith(a.name)(old =>
                for (x <- old; y <- bound) yield x.max(y))
            }
          }
        }
        Summary(rows, bounds)
      }
      // Self-joins and separately analyzed queries assign fresh expression IDs.
      Facts(Some(summary.rows), decimals.flatMap { a =>
        summary.bounds.get(a.name).map(a.exprId -> _)
      }.toMap)
    } catch {
      case NonFatal(_) => unknown
    }
  }

  // Checked Long sums use two 32-bit chunks on GPU. The new integer operations
  // are only emitted after every intermediate and (for SUM) every partial fits.
  // All unproven operations keep their original evaluation context.
  private def proven = NumericEvalContext(EvalMode.LEGACY)

  private def scaleTo(v: Value, scale: Int): Option[Value] = {
    if (scale < v.scale) None
    else if (scale == v.scale) Some(v)
    else {
      val factor = BigInt(10).pow(scale - v.scale)
      Option.when(factor.isValidLong && v.max * factor <= limit(18))(
        Value(Multiply(v.raw, Literal(factor.toLong), proven), v.max * factor, scale))
    }
  }

  private def lower(e: Expression, facts: Facts): Option[Value] = e.dataType match {
    case dt: DecimalType if dt.scale >= 0 && dt.scale <= 18 =>
      def aligned(x: Expression): Option[Value] = lower(x, facts).flatMap(scaleTo(_, dt.scale))
      val result = e match {
        case a: Attribute if dt.precision <= 18 =>
          Some(Value(UnscaledValue(a), facts.bounds.getOrElse(a.exprId, limit(dt.precision)),
            dt.scale))
        case a: Attribute =>
          // A Project can expose an exact product with a wide declared type.
          // Only cast when every row, including extrema, fits at the same scale.
          facts.bounds.get(a.exprId).filter(_ <= limit(18)).map { bound =>
            Value(UnscaledValue(Cast(a, DecimalType(18, dt.scale))), bound, dt.scale)
          }
        case Literal(null, _) =>
          Some(Value(Literal.create(null, LongType), 0, dt.scale))
        case Literal(d: Decimal, _) =>
          val n = BigInt(d.toJavaBigDecimal.unscaledValue)
          Option.when(n.isValidLong)(Value(Literal(n.toLong), n.abs, dt.scale))
        // Exactly one branch contributes per row. Keep the predicates and SQL
        // null behavior intact, and require a proof for every possible result.
        case i: If =>
          for (t <- aligned(i.trueValue); f <- aligned(i.falseValue))
            yield Value(i.copy(trueValue = t.raw, falseValue = f.raw), t.max.max(f.max), dt.scale)
        case c: CaseWhen =>
          val branches = c.branches.map { case (cond, expr) =>
            aligned(expr).map(v => cond -> v)
          }
          val other = c.elseValue.flatMap(aligned)
          if (branches.exists(_.isEmpty) || other.isDefined != c.elseValue.isDefined) None
          else {
            val values = branches.flatten
            val raw = c.copy(branches = values.map { case (cond, v) => cond -> v.raw },
              elseValue = other.map(_.raw))
            val bound = (values.map(_._2.max) ++ other.map(_.max)).max
            Some(Value(raw, bound, dt.scale))
          }
        case c: Cast => aligned(c.child)
        case m: Multiply =>
          for (a <- lower(m.left, facts); b <- lower(m.right, facts)
               if a.scale + b.scale == dt.scale)
            yield Value(Multiply(a.raw, b.raw, proven), a.max * b.max, dt.scale)
        case a: Add =>
          for (l <- aligned(a.left); r <- aligned(a.right))
            yield Value(Add(l.raw, r.raw, proven), l.max + r.max, dt.scale)
        case s: Subtract =>
          for (l <- aligned(s.left); r <- aligned(s.right))
            yield Value(Subtract(l.raw, r.raw, proven), l.max + r.max, dt.scale)
        case _ => None
      }
      result.filter(_.max <= limit(dt.precision))
    case _ => None
  }

  private def restore(x: Expression, dt: DecimalType): Expression =
    Cast(MakeDecimal(x, 18, dt.scale, nullOnOverflow = false), dt)

  // Two's-complement identity: for every signed 64-bit Long x,
  // x == (x >> 23) * 8388608 + (x & 8388607). Summing both halves in LongType uses
  // 64-bit hardware atomicAdd while preserving exact 128-bit Decimal totals.
  private def restoreSplit(
      a: AggregateExpression,
      sum: Sum,
      raw: Expression,
      dt: DecimalType): Expression = {
    val hiPart = ShiftRight(raw, Literal(SplitShift))
    val loPart = BitwiseAnd(raw, Literal(SplitMask))
    val sumHi = a.copy(
      aggregateFunction = sum.copy(child = hiPart, evalContext = proven),
      resultId = NamedExpression.newExprId)
    val sumLo = a.copy(
      aggregateFunction = sum.copy(child = loPart, evalContext = proven),
      resultId = NamedExpression.newExprId)
    val wide = DecimalType(dt.precision.max(27), dt.scale)
    val scaleLit = Literal.create(Decimal(SplitBase), DecimalType(7, 0))
    val hiDec = Cast(
      Multiply(MakeDecimal(sumHi, 18, dt.scale, nullOnOverflow = false), scaleLit, proven),
      wide)
    val loDec = Cast(MakeDecimal(sumLo, 18, dt.scale, nullOnOverflow = false), wide)
    Cast(Add(hiDec, loDec, proven), dt)
  }

  private def rewrite(a: AggregateExpression, facts: Facts): Expression =
    a.aggregateFunction match {
      case sum: Sum if sum.dataType.isInstanceOf[DecimalType] && !a.isDistinct =>
        val dt = sum.dataType.asInstanceOf[DecimalType]
        lower(sum.child, facts) match {
          case Some(v) if dt.scale == v.scale &&
              facts.rows.exists(fits(v.max, _, dt.precision)) =>
            restore(a.copy(aggregateFunction = sum.copy(child = v.raw, evalContext = proven)), dt)
          case Some(v) if dt.scale == v.scale && a.filter.isEmpty &&
              facts.rows.exists(fitsSplit(v.max, _, dt.precision)) =>
            restoreSplit(a, sum, v.raw, dt)
          case Some(v) if !sum.child.isInstanceOf[Attribute] &&
              sum.child.dataType.asInstanceOf[DecimalType].precision > 18 =>
            // Fanout or total unproven. Narrow only the arithmetic, preserve the SUM.
            a.copy(aggregateFunction = sum.copy(child =
              restore(v.raw, sum.child.dataType.asInstanceOf[DecimalType])))
          case _ => a
        }
      case _ => a
    }

  // One pass may see the same relation below several projects and aggregates.
  // Limit the cache lifetime to this plan. Never reuse stats across snapshots.
  private class Evidence {
    private val cache = new java.util.IdentityHashMap[LogicalPlan, Facts]()

    def factsFor(p: LogicalPlan): Facts = {
      if (!cache.containsKey(p)) cache.put(p, compute(p))
      cache.get(p)
    }

    private def compute(p: LogicalPlan): Facts = p match {
      case l: LogicalRelation => l.relation match {
        case fs: HadoopFsRelation if fs.fileFormat.getClass == classOf[ParquetFileFormat] =>
          footer(fs, l.output)
        case _ => unknown
      }
      case Filter(_, child) => factsFor(child)
      case Project(cols, child) =>
        val in = factsFor(child)
        val bounds = cols.flatMap { col =>
          val e = col match {
            case Alias(x, _) => x
            case other => other
          }
          lower(e, in).map(v => col.exprId -> v.max)
        }
        Facts(in.rows, bounds.toMap)
      case j: Join if j.joinType == LeftSemi || j.joinType == LeftAnti => factsFor(j.left)
      case j: Join =>
        val l = factsFor(j.left)
        val r = factsFor(j.right)
        Facts(None, l.bounds ++ r.bounds)
      case _ => unknown
    }
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    val evidence = new Evidence
    // Prove a parent's reductions before rewriting projected children. Otherwise
    // MakeDecimal would hide the product whose bound the parent needs.
    plan.transformDown {
      case project: Project if !project.isStreaming =>
        lazy val inputs = evidence.factsFor(project.child)
        project.copy(projectList = project.projectList.map {
          // A wide expression can be aliased below a join or a SUM. Preserve the
          // alias ID and declared output type for all other consumers.
          case alias: Alias if alias.dataType.isInstanceOf[DecimalType] &&
              alias.dataType.asInstanceOf[DecimalType].precision > 18 &&
              (alias.child.isInstanceOf[Multiply] || alias.child.isInstanceOf[Add] ||
                alias.child.isInstanceOf[Subtract]) =>
            lower(alias.child, inputs).map { v =>
              alias.withNewChildren(Seq(restore(v.raw, alias.dataType.asInstanceOf[DecimalType])))
                .asInstanceOf[NamedExpression]
            }.getOrElse(alias)
          case other => other
        })
      case agg: Aggregate if !agg.isStreaming =>
        lazy val facts = evidence.factsFor(agg.child)
        agg.copy(aggregateExpressions = agg.aggregateExpressions.map { named =>
          named.transformDown {
            case a: AggregateExpression if a.aggregateFunction.isInstanceOf[Sum] &&
                a.dataType.isInstanceOf[DecimalType] => rewrite(a, facts)
          }.asInstanceOf[NamedExpression]
        })
    }
  }
}
