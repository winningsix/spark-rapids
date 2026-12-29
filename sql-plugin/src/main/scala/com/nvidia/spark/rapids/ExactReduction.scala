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

package com.nvidia.spark.rapids

import java.io.IOException
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, StandardCopyOption}

import ai.rapids.cudf.{ColumnVector, Cuda, DeviceMemoryBuffer, DType, HostMemoryBuffer}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression, NamedExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Partial}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuBasicSum, GpuCount}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}
import org.apache.spark.unsafe.types.UTF8String

private[rapids] class ExactReduction {
  @native def filterRanges(stream: Long, rows: Int, bounds: Array[Long], output: Long): Unit
  @native def filterPredicateTree(stream: Long, rows: Int, program: Array[Long], output: Long): Unit
  @native def runs(stream: Long, scratch: Long, n: Int, keys: Long, values: Long,
      output: Long, stride: Long): Int
  @native def runs2(stream: Long, scratch: Long, n: Int, keys0: Long, keys1: Long, values: Long,
      output: Long, stride: Long): Int
  @native def reduce(stream: Long, scratch: Long, capacity: Long, n: Int,
      offsets: Array[Long], chars: Array[Long], terms: Array[Long]): Array[Long]
  @native def reduceMasked(stream: Long, scratch: Long, capacity: Long, n: Int, mask: Long,
      offsets: Array[Long], chars: Array[Long], cols: Array[Long], consts: Array[Double],
      prog: Array[Int], progOff: Array[Int]): Array[Long]
  @native def reduceGeneral(stream: Long, scratch: Long, capacity: Long, n: Int,
      kinds: Array[Int], data1: Array[Long], data2: Array[Long],
      terms: Array[Long]): Array[Long]
  @native def reduceGeneralMasked(stream: Long, scratch: Long, capacity: Long, n: Int,
      mask: Long, kinds: Array[Int], data1: Array[Long], data2: Array[Long],
      cols: Array[Long], consts: Array[Double], prog: Array[Int], progOff: Array[Int]): Array[Long]
}

private[rapids] object ExactReduction {
  // The experimental build embeds the kernel. Other builds keep the cuDF path.
  private[rapids] lazy val kernel: Option[ExactReduction] = try {
    Option(getClass.getResourceAsStream("/libcudf_spark_exact.so")).map { in =>
      withResource(in) { source =>
        val lib = Files.createTempFile("cudf-spark-exact", ".so")
        try {
          Files.copy(source, lib, StandardCopyOption.REPLACE_EXISTING)
          System.load(lib.toString)
          new ExactReduction
        } finally {
          Files.deleteIfExists(lib)
        }
      }
    }
  } catch {
    case _: IOException | _: UnsatisfiedLinkError => None
  }

  @scala.annotation.nowarn("cat=deprecation")
  private[rapids] def warmupShuffleManager(): Unit = {
    Option(org.apache.spark.SparkEnv.get).foreach { e =>
      e.shuffleManager match {
        case proxy: org.apache.spark.sql.rapids.ProxyRapidsShuffleInternalManagerBase =>
          val _ = proxy.getRealImpl
        case _ =>
      }
    }
  }

  private[rapids] def warmupDevice(): Unit = {
    kernel.foreach { k =>
      withResource(ColumnVector.fromLongs(1L)) { kCol =>
        withResource(ColumnVector.fromDoubles(1.0)) { vCol =>
          withResource(DeviceMemoryBuffer.allocate(8L)) { scratch =>
            withResource(DeviceMemoryBuffer.allocate(32L * 7L * 8L)) { outBuf =>
              val _ = k.runs(Cuda.DEFAULT_STREAM.getStream, scratch.getAddress, 1,
                kCol.getData.getAddress, vCol.getData.getAddress, outBuf.getAddress, 32L)
            }
          }
        }
      }
    }
  }

  // Match the complete IntegralAccumulation partial state, including the round-trip
  // guard, the fallback sum and the overflow mode of each integer digit.
  private[rapids] val FieldsPerTerm = 6
  private val MaxTerms = 8
  private val MaxKeys = 4

  // A repeated comparison can introduce a projection tier. Inline only simple
  // comparisons of input columns and remap every pass-through ordinal too.
  // Leave the original tiers intact for the fallback projector.
  def rangePredicate(tiers: Seq[Seq[GpuExpression]]): Option[Expression] = {
    def comparison(e: Expression): Boolean = e match {
      case GpuIsNull(_: GpuBoundReference) | GpuIsNotNull(_: GpuBoundReference) => true
      case GpuInSet(_: GpuBoundReference, _, _) => true
      case GpuEqualTo(_: GpuBoundReference, _: GpuLiteral) => true
      case GpuEqualTo(GpuBitwiseAnd(_: GpuBoundReference, _: GpuLiteral), _: GpuLiteral) =>
        true
      case GpuStartsWith(_: GpuBoundReference, _: GpuLiteral) => true
      case GpuEndsWith(_: GpuBoundReference, _: GpuLiteral) => true
      case c: CudfBinaryComparison =>
        c.children.forall(x => x.isInstanceOf[GpuBoundReference] || x.isInstanceOf[GpuLiteral])
      case _ => false
    }
    def simple(e: Expression): Boolean = e match {
      case _: GpuBoundReference => true
      case GpuAlias(GpuBitwiseAnd(_: GpuBoundReference, _: GpuLiteral), _) => true
      case GpuAlias(GpuNot(child), _) => comparison(child)
      case GpuAlias(child, _) => comparison(child)
      case _ => false
    }
    def inline(expr: Expression, inputs: Seq[Expression]): Expression =
      expr.transformUp {
        case ref: GpuBoundReference => inputs(ref.ordinal) match {
          case GpuAlias(child, _) => child
          case input => input
        }
      }

    // A comparison and its negation can be shared in successive tiers. Resolve
    // each tier against the previous one, keeping aliases on pass-through inputs.
    // Recheck after substitution so a tier cannot expand a compound subtree.
    tiers.lastOption match {
      case Some(Seq(expr)) if tiers.size == 1 => Some(expr)
      case Some(Seq(expr)) =>
        val first: Option[Seq[Expression]] = Some(tiers.head).filter(_.forall(simple))
        val inputs = tiers.init.tail.foldLeft(first) { (previous, tier) =>
          previous.flatMap { resolved =>
            val next = tier.map {
              case ref: GpuBoundReference => resolved(ref.ordinal)
              case other => inline(other, resolved)
            }
            Some(next).filter(_.forall(simple))
          }
        }
        inputs.map(inline(expr, _))
      case _ => None
    }
  }

  // Only filter masks may map UNKNOWN to false. Keep one pair of inclusive
  // bounds per input, and evaluate nullable keys in the same pass as the ranges.
  private[rapids] def rangeMask(
      expr: Expression,
      cb: ColumnarBatch): Option[(ColumnVector, Boolean)] = {
    case class Bounds(width: Long = 0, lo: Long = Long.MinValue, hi: Long = Long.MaxValue)
    val bounds = scala.collection.mutable.LinkedHashMap.empty[Int, Bounds]
    val isNull = 8192L
    val floatingFlag = 32L // Shared with filter_ranges in ExactReduction.cu.

    def add(left: Expression, right: Expression, lower: Boolean, upper: Boolean,
        strict: Boolean = false): Boolean =
      (left, right) match {
        case (ref: GpuBoundReference, lit: GpuLiteral) if ref.dataType == lit.dataType =>
          def update(value: Long, width: Long): Boolean = {
            val old = bounds.getOrElse(ref.ordinal, Bounds())
            // Widen before adjusting int/date bounds. Impossible strict long
            // bounds use an empty interval instead of wrapping at the endpoints.
            val delta = if (strict) 1L else 0L
            bounds(ref.ordinal) = if (strict && ((lower && value == Long.MaxValue) ||
                (upper && value == Long.MinValue))) {
              Bounds(width, 1L, 0L)
            } else {
              Bounds(width,
                if (lower) math.max(old.lo, value + delta) else old.lo,
                if (upper) math.min(old.hi, value - delta) else old.hi)
            }
            true
          }
          // Signed magnitude maps both zeros to zero. Reserve the largest key
          // for all NaNs so strict and inclusive bounds follow Spark ordering.
          def floating(bits: Long, nan: Boolean, magnitudeMask: Long): Boolean = {
            val ordered = if (bits < 0) -(bits & magnitudeMask) else bits
            update(if (nan) Long.MaxValue else ordered, floatingFlag | lit.dataType.defaultSize)
          }
          (lit.dataType, lit.value) match {
            case (LongType, v: Long) => update(v, java.lang.Long.BYTES)
            case (IntegerType | DateType, v: Int) => update(v, Integer.BYTES)
            case (DoubleType, v: Double) =>
              floating(java.lang.Double.doubleToRawLongBits(v), v.isNaN, Long.MaxValue)
            case (FloatType, v: Float) =>
              floating(java.lang.Float.floatToRawIntBits(v), v.isNaN, Int.MaxValue)
            // Equal scales make signed storage order identical to decimal order.
            // A strict bound advances by one unscaled unit, including below zero.
            case (d: DecimalType, v: Decimal) if d.precision <= Decimal.MAX_LONG_DIGITS &&
                v.scale == d.scale && v.precision <= d.precision =>
              val storage = DecimalUtil.createCudfDecimal(d)
              val col = cb.column(ref.ordinal).asInstanceOf[GpuColumnVector].getBase
              col.getType == storage && update(v.toUnscaledLong, storage.getSizeInBytes)
            case _ => false
          }
        case _ => false
      }

    def collect(e: Expression): Boolean = e match {
      case GpuAnd(l, r) => collect(l) && collect(r)
      case GpuIsNotNull(ref: GpuBoundReference) =>
        bounds.getOrElseUpdate(ref.ordinal, Bounds())
        true
      case GpuGreaterThan(l, r) => add(l, r, lower = true, upper = false, strict = true)
      case GpuLessThan(l, r) => add(l, r, lower = false, upper = true, strict = true)
      case GpuGreaterThanOrEqual(l, r) => add(l, r, lower = true, upper = false)
      case GpuLessThanOrEqual(l, r) => add(l, r, lower = false, upper = true)
      case GpuEqualTo(l, r) => add(l, r, lower = true, upper = true)
      case _ => false
    }

    // Match the bounded kernel arguments in ExactReduction.cu.
    def compatible(index: Int, b: Bounds): Boolean = {
      val col = cb.column(index).asInstanceOf[GpuColumnVector].getBase
      col.getRowCount == cb.numRows() && (b.width == 0 ||
        (col.getType.getSizeInBytes == (b.width & ~floatingFlag) && col.getData != null))
    }
    def collectGroup(e: Expression): Boolean = {
      bounds.clear()
      collect(e) && bounds.size <= MaxTerms &&
        bounds.forall { case (index, b) => compatible(index, b) }
    }

    def descriptor(index: Int, b: Bounds): Iterator[Long] = {
      val col = cb.column(index).asInstanceOf[GpuColumnVector].getBase
      val data = if (b.width == 0 || b.width == isNull) 0L else col.getData.getAddress
      val valid = Option(col.getValid).fold(0L)(_.getAddress)
      Iterator(data, valid, b.width, b.lo, b.hi)
    }

    def needsProgram(e: Expression): Boolean = e.exists {
      case _: GpuBitwiseAnd => true
      case _: GpuIsNull | _: GpuOr | _: GpuInSet | _: GpuStartsWith | _: GpuEndsWith => true
      case GpuNot(_: GpuEqualTo) => true
      case GpuEqualTo(ref: GpuBoundReference, _: GpuLiteral) if ref.dataType == StringType =>
        true
      case c: CudfBinaryComparison => c.right.isInstanceOf[GpuBoundReference]
      case _ => false
    }

    // In a filter made only of AND and OR, mapping UNKNOWN leaves to false preserves
    // exactly the TRUE rows. Merge bounds within a conjunction, never across an OR.
    // Negative widths are postfix operators, matching filter_ranges in ExactReduction.cu.
    def program(): Option[Array[Long]] = {
      val maxInstructions = 63
      val fieldsPerInstruction = 5
      val limit = maxInstructions * fieldsPerInstruction
      val andOp = -1L
      val orOp = -2L
      val code = scala.collection.mutable.ArrayBuffer.empty[Long]
      def emit(op: Long): Unit = code ++= Seq(0L, 0L, op, 0L, 0L)

      // Match the relation bits in filter_ranges. A column comparison uses the
      // two literal slots for the right input's data and validity addresses.
      val less = 64L
      val equal = 128L
      val greater = 256L
      val nullSafe = 16384L
      def compare(l: Expression, r: Expression, accept: Long): Boolean = (l, r) match {
        case (a: GpuBoundReference, b: GpuBoundReference) if a.dataType == b.dataType =>
          val width = a.dataType match {
            case IntegerType | DateType | LongType => a.dataType.defaultSize.toLong
            case FloatType | DoubleType => floatingFlag | a.dataType.defaultSize
            case d: DecimalType if d.precision <= Decimal.MAX_LONG_DIGITS =>
              DecimalUtil.createCudfDecimal(d).getSizeInBytes.toLong
            case _ => 0L
          }
          val rhs = cb.column(b.ordinal).asInstanceOf[GpuColumnVector].getBase
          if (width != 0 && compatible(a.ordinal, Bounds(width)) &&
              compatible(b.ordinal, Bounds(width)) &&
              cb.column(a.ordinal).asInstanceOf[GpuColumnVector].getBase.getType == rhs.getType) {
            code ++= descriptor(a.ordinal, Bounds(width | accept, rhs.getData.getAddress,
              Option(rhs.getValid).fold(0L)(_.getAddress)))
            true
          } else {
            false
          }
        case _ => false
      }

      // Binary UTF-8 tests use one header followed by one descriptor per literal.
      // These flags match filter_ranges in ExactReduction.cu.
      val stringSet = 512L
      val prefix = 1024L
      val suffix = 2048L
      val negate = 4096L
      // Reuse the two bounds as a bit mask and expected value. key_at sign-extends
      // 32-bit inputs, so widen both literals the same way, including the sign bit.
      val maskedEqual = 32768L
      def masked(and: GpuBitwiseAnd, expected: GpuLiteral, flags: Long): Boolean =
        (and.left, and.right) match {
          case (ref: GpuBoundReference, mask: GpuLiteral)
              if ref.dataType == mask.dataType && ref.dataType == expected.dataType =>
            val width = ref.dataType.defaultSize.toLong
            def append(bits: Long, value: Long): Boolean = {
              if (compatible(ref.ordinal, Bounds(width))) {
                val test = Bounds(width | maskedEqual | flags, bits, value)
                code ++= descriptor(ref.ordinal, test)
                true
              } else {
                false
              }
            }
            (ref.dataType, mask.value, expected.value) match {
              case (IntegerType, bits: Int, value: Int) => append(bits, value)
              case (LongType, bits: Long, value: Long) => append(bits, value)
              case _ => false
            }
          case _ => false
        }

      def strings(ref: GpuBoundReference, list: Seq[Any], flags: Long): Boolean = {
        val maxBytes = 2 * java.lang.Long.BYTES
        val col = cb.column(ref.ordinal).asInstanceOf[GpuColumnVector].getBase
        val offsets = col.getOffsets
        val keys = list.collect { case v: UTF8String if v.numBytes() <= maxBytes => v }
        // A miss in a set containing NULL is UNKNOWN even after negation.
        if (ref.dataType != StringType || keys.isEmpty || keys.size != list.count(_ != null) ||
            ((flags & negate) != 0 && keys.size != list.size) ||
            code.size + (1 + keys.size) * fieldsPerInstruction > limit ||
            col.getType != DType.STRING || col.getRowCount != cb.numRows() ||
            offsets == null || offsets.getLength != (col.getRowCount + 1) * Integer.BYTES) {
          false
        } else {
          code ++= Seq(offsets.getAddress, Option(col.getValid).fold(0L)(_.getAddress),
            stringSet | flags, Option(col.getData).fold(0L)(_.getAddress), keys.size.toLong)
          keys.foreach { key =>
            val bytes = ByteBuffer.allocate(maxBytes).order(ByteOrder.LITTLE_ENDIAN)
            bytes.put(key.getBytes)
            code ++= Seq(0L, 0L, key.numBytes().toLong, bytes.getLong(0),
              bytes.getLong(java.lang.Long.BYTES))
          }
          true
        }
      }

      // Invert only a leaf's match bit, before applying the column validity mask.
      def stringTest(e: Expression, flags: Long): Boolean = e match {
        case GpuEqualTo(ref: GpuBoundReference, GpuLiteral(v, StringType)) =>
          strings(ref, Seq(v), flags)
        case GpuStartsWith(ref: GpuBoundReference, GpuLiteral(v, StringType)) =>
          strings(ref, Seq(v), flags | prefix)
        case GpuEndsWith(ref: GpuBoundReference, GpuLiteral(v, StringType)) =>
          strings(ref, Seq(v), flags | suffix)
        case _ => false
      }

      // Compile consecutive literal values into one inclusive interval. A null
      // needle can only turn a miss into UNKNOWN, which still fails this filter.
      // Bound sorting work per batch even for sets that collapse to a single run.
      def membership(ref: GpuBoundReference, list: Seq[Any], exclude: Boolean): Boolean = {
        val maxLiterals = 256
        // A miss with a NULL needle is UNKNOWN. Leave empty lists to Spark's
        // version-specific handling of NULL IN ().
        if (list.size > maxLiterals || (exclude && list.contains(null))) {
          false
        } else if (ref.dataType == StringType) {
          strings(ref, list, if (exclude) negate else 0L)
        } else {
          val literals = list.filterNot(_ == null)
          val values = ref.dataType match {
            case IntegerType | DateType => literals.collect { case v: Int => v.toLong }
            case LongType => literals.collect { case v: Long => v }
            case _ => Seq.empty[Long]
          }
          val width = ref.dataType.defaultSize.toLong
          if (values.isEmpty || values.size != literals.size ||
              !compatible(ref.ordinal, Bounds(width))) {
            false
          } else {
            // Pack nearby runs into a single 64-bit set. Keep long contiguous
            // runs as ranges. Unsigned distance handles the full signed domain.
            val bitmapFlag = 16L // Above both byte widths, shared with filter_ranges.
            val sorted = values.distinct.sorted.toArray
            var start = 0
            while (start < sorted.length && code.size < limit) {
              val lo = sorted(start)
              var end = start + 1
              while (end < sorted.length && sorted(end) == sorted(end - 1) + 1) {
                end += 1
              }
              val runEnd = end
              while (end < sorted.length &&
                  java.lang.Long.compareUnsigned(sorted(end) - lo, java.lang.Long.SIZE) < 0) {
                end += 1
              }
              val bound = if (end == runEnd) {
                Bounds(width, lo, sorted(end - 1))
              } else {
                var bits = 0L
                var i = start
                while (i < end) {
                  bits |= 1L << (sorted(i) - lo).toInt
                  i += 1
                }
                Bounds(width | bitmapFlag, lo, bits)
              }
              // NOT IN must miss every interval and bitmap. Negate each match
              // before applying validity so a null input never passes.
              val term = if (exclude) bound.copy(width = bound.width | negate) else bound
              code ++= descriptor(ref.ordinal, term)
              if (start > 0) emit(if (exclude) andOp else orOp)
              start = end
            }
            start == sorted.length
          }
        }
      }

      def compile(e: Expression): Boolean = {
        def binary(l: Expression, r: Expression, op: Long): Boolean = {
          val ok = compile(l) && compile(r)
          if (ok) emit(op)
          ok
        }

        if (code.size >= limit) {
          false
        } else {
          e match {
            case GpuOr(l, r) => binary(l, r, orOp)
            case GpuAnd(l, r) if needsProgram(e) => binary(l, r, andOp)
            case GpuInSet(ref: GpuBoundReference, list, _) =>
              membership(ref, list, exclude = false)
            case GpuNot(GpuInSet(ref: GpuBoundReference, list, _)) =>
              membership(ref, list, exclude = true)
            case _ if collectGroup(e) =>
              bounds.iterator.zipWithIndex.foreach { case ((index, b), i) =>
                code ++= descriptor(index, b)
                if (i > 0) emit(andOp)
              }
              true
            case GpuIsNull(ref: GpuBoundReference) if compatible(ref.ordinal, Bounds()) =>
              // Only the validity address is needed, even for variable-width columns.
              code ++= descriptor(ref.ordinal, Bounds(isNull))
              true
            case GpuEqualNullSafe(l, r) => compare(l, r, nullSafe | equal)
            case GpuNot(GpuEqualNullSafe(l, r)) => compare(l, r, nullSafe | less | greater)
            case GpuLessThan(l, r) => compare(l, r, less)
            case GpuLessThanOrEqual(l, r) => compare(l, r, less | equal)
            case GpuGreaterThan(l, r) => compare(l, r, greater)
            case GpuGreaterThanOrEqual(l, r) => compare(l, r, greater | equal)
            case GpuEqualTo(l, r: GpuBoundReference) => compare(l, r, equal)
            case GpuNot(GpuEqualTo(l, r: GpuBoundReference)) => compare(l, r, less | greater)
            case GpuEqualTo(and: GpuBitwiseAnd, lit: GpuLiteral) => masked(and, lit, 0L)
            case GpuNot(GpuEqualTo(and: GpuBitwiseAnd, lit: GpuLiteral)) =>
              masked(and, lit, negate)
            case GpuNot(eq @ GpuEqualTo(ref: GpuBoundReference, _: GpuLiteral))
                if collectGroup(eq) =>
              val bound = bounds(ref.ordinal)
              code ++= descriptor(ref.ordinal, bound.copy(width = bound.width | negate))
              true
            case GpuNot(child) => stringTest(child, negate)
            case _ => stringTest(e, 0L)
          }
        }
      }
      if (compile(expr) && code.size <= limit) Some(code.toArray) else None
    }

    val conjunction = cb.numRows() > 0 && collectGroup(expr)
    val descriptors = if (conjunction) {
      Some(bounds.iterator.flatMap { case (index, b) => descriptor(index, b) }.toArray)
    } else if (cb.numRows() > 0 && needsProgram(expr)) {
      program()
    } else {
      None
    }
    descriptors.flatMap { args =>
      kernel.filter(_ => Cuda.getComputeCapabilityMajor >= 8).map { impl =>
        // A null disproves a conjunction, but another branch of an OR may still pass.
        val rejectsNulls = conjunction && bounds.keysIterator.exists(i => cb.column(i).hasNull)
        val rows = cb.numRows()
        val mask = closeOnExcept(DeviceMemoryBuffer.allocate(rows.toLong)) { buffer =>
          val stream = Cuda.DEFAULT_STREAM.getStream
          if (conjunction) {
            impl.filterRanges(stream, rows, args, buffer.getAddress)
          } else {
            impl.filterPredicateTree(stream, rows, args, buffer.getAddress)
          }
          new ColumnVector(DType.BOOL8, rows, java.util.Optional.of(Long.box(0L)),
            buffer, null, null)
        }
        (mask, rejectsNulls)
      }
    }
  }

  private lazy val factor = GpuLiteral((1L << 30).toDouble)
  private def casts(expr: Expression, e: Expression, t: DataType): Boolean = expr match {
    case c: GpuCast => c.child == e && c.dataType == t && (t == DoubleType || !c.ansiMode)
    case _ => false
  }

  private def remainder(e: Expression, x: Expression, d: Expression): Boolean = e match {
    case GpuMultiply(sub: GpuSubtractBase, scale, _) =>
      scale == factor && sub.left == x && casts(sub.right, d, DoubleType)
    case _ => false
  }

  private def valid(e: Expression, x: Expression, low: GpuCast): Boolean = e match {
    case GpuIf(GpuAnd(GpuLessThan(GpuAbs(v, _), scale), GpuEqualTo(r, c)),
        GpuLiteral(1, IntegerType), GpuLiteral(null, IntegerType)) =>
      v == x && scale == factor && r == low.child && casts(c, low, DoubleType)
    case _ => false
  }

  private def measure(group: Seq[GpuAggregateExpression]): Option[Expression] =
    group.map(_.aggregateFunction) match {
      case Seq(GpuCount(Seq(x), _), GpuCount(Seq(test), _),
          GpuBasicSum(h: GpuCast, LongType, false), GpuBasicSum(m: GpuCast, LongType, false),
          GpuBasicSum(l: GpuCast, LongType, false), GpuBasicSum(s, DoubleType, _))
          if x == s && x.deterministic && x.dataType == DoubleType &&
            casts(h, x, IntegerType) && casts(m, m.child, IntegerType) &&
            casts(l, l.child, IntegerType) && remainder(m.child, x, h) &&
            remainder(l.child, m.child, m) && valid(test, x, l) => Some(x)
      case _ => None
    }

  private def supportedKeyType(dt: DataType): Boolean = dt match {
    case StringType | IntegerType | DateType | LongType => true
    case _ => false
  }

  private[rapids] final case class CompiledTerms(
      baseExprs: Seq[Expression],
      consts: Array[Double],
      prog: Array[Int],
      progOff: Array[Int])

  private def compileTerms(terms: Seq[Expression]): CompiledTerms = {
    val MaxCols = 8
    val MaxConsts = 8
    val MaxProgOps = 64
    val MaxStack = 4
    val baseBuf = scala.collection.mutable.ArrayBuffer.empty[Expression]
    val constBuf = scala.collection.mutable.ArrayBuffer.empty[Double]
    val progBuf = scala.collection.mutable.ArrayBuffer.empty[Int]
    val offBuf = scala.collection.mutable.ArrayBuffer[Int](0)

    def unwrapExpr(e: Expression): Expression = e match {
      case GpuNativeExpression(child, _) => unwrapExpr(child)
      case other => other
    }

    terms.foreach { rawTerm =>
      val savedBase = baseBuf.length
      val savedConst = constBuf.length
      val savedProg = progBuf.length
      val localOps = scala.collection.mutable.ArrayBuffer.empty[Int]

      def emitTree(expr: Expression, depth: Int): Boolean = {
        if (depth >= MaxStack || savedProg + localOps.length >= MaxProgOps) {
          false
        } else {
          unwrapExpr(expr) match {
            case a: Attribute if a.dataType == DoubleType =>
              val existing = baseBuf.indexWhere(_.semanticEquals(a))
              val colIdx = if (existing >= 0) {
                existing
              } else if (baseBuf.length < MaxCols) {
                baseBuf += a
                baseBuf.length - 1
              } else {
                -1
              }
              if (colIdx < 0) false else { localOps += colIdx; true }
            case GpuLiteral(v: Double, DoubleType) =>
              val bits = java.lang.Double.doubleToRawLongBits(v)
              val existing = constBuf.indexWhere(
                c => java.lang.Double.doubleToRawLongBits(c) == bits)
              val cIdx = if (existing >= 0) {
                existing
              } else if (constBuf.length < MaxConsts) {
                constBuf += v
                constBuf.length - 1
              } else {
                -1
              }
              if (cIdx < 0) false else { localOps += (100 + cIdx); true }
            case u: GpuUnaryMinus if u.dataType == DoubleType =>
              emitTree(u.child, depth) && {
                if (savedProg + localOps.length < MaxProgOps) {
                  localOps += -5
                  true
                } else false
              }
            case add: GpuAddBase if add.dataType == DoubleType =>
              emitTree(add.left, depth) && emitTree(add.right, depth + 1) && {
                if (savedProg + localOps.length < MaxProgOps) {
                  localOps += -1
                  true
                } else false
              }
            case sub: GpuSubtractBase if sub.dataType == DoubleType =>
              emitTree(sub.left, depth) && emitTree(sub.right, depth + 1) && {
                if (savedProg + localOps.length < MaxProgOps) {
                  localOps += -2
                  true
                } else false
              }
            case mul: GpuMultiply if mul.dataType == DoubleType =>
              emitTree(mul.left, depth) && emitTree(mul.right, depth + 1) && {
                if (savedProg + localOps.length < MaxProgOps) {
                  localOps += -3
                  true
                } else false
              }
            case _ =>
              false
          }
        }
      }

      if (emitTree(rawTerm, 0)) {
        progBuf ++= localOps
        offBuf += progBuf.length
      } else {
        baseBuf.trimEnd(baseBuf.length - savedBase)
        constBuf.trimEnd(constBuf.length - savedConst)
        val existing = baseBuf.indexWhere(_.semanticEquals(rawTerm))
        val colIdx = if (existing >= 0) {
          existing
        } else {
          baseBuf += rawTerm
          baseBuf.length - 1
        }
        progBuf += colIdx
        offBuf += progBuf.length
      }
    }

    if (baseBuf.length > MaxCols || progBuf.length > MaxProgOps) {
      val n = terms.size
      CompiledTerms(
        terms,
        Array.emptyDoubleArray,
        (0 until n).toArray,
        (0 to n).toArray)
    } else {
      CompiledTerms(baseBuf.toSeq, constBuf.toArray, progBuf.toArray, offBuf.toArray)
    }
  }

  def canPlanPartial(
      input: Seq[Attribute],
      keys: Seq[NamedExpression],
      aggs: Seq[GpuAggregateExpression]): Boolean = {
    if (input.isEmpty ||
        keys.size > MaxKeys ||
        !keys.forall(k => k.isInstanceOf[Attribute] && supportedKeyType(k.dataType)) ||
        aggs.size < FieldsPerTerm ||
        aggs.size > MaxTerms * FieldsPerTerm + 1 ||
        !aggs.forall(a => a.mode == Partial && !a.isDistinct && a.filter.isEmpty)) {
      false
    } else {
      val count = aggs.last.aggregateFunction match {
        case GpuCount(Seq(l: GpuLiteral), _) => l.value != null
        case _ => false
      }
      val groups = if (count) aggs.dropRight(1) else aggs
      groups.size % FieldsPerTerm == 0 && groups.nonEmpty &&
        groups.grouped(FieldsPerTerm).forall(g => measure(g).isDefined)
    }
  }

  def plan(input: Seq[Attribute], keys: Seq[NamedExpression],
      aggs: Seq[GpuAggregateExpression], conf: SQLConf,
      metrics: Map[String, GpuMetric]): Option[ExactPlan] = {
    // Complete mode still needs one buffer per group before its final projection.
    val ordered = (keys.size == 1 || keys.size == 2) &&
      keys.forall(k => k.isInstanceOf[Attribute] && k.dataType == LongType) &&
      aggs.size == FieldsPerTerm &&
      aggs.forall(a => a.mode == Complete && !a.isDistinct && a.filter.isEmpty)
    if (ordered) {
      measure(aggs).flatMap { e =>
        kernel.filter(_ => Cuda.getComputeCapabilityMajor >= 8).map { k =>
          val terms = GpuBindReferences.bindGpuReferencesTiered(keys :+ e, input, conf, metrics)
          new ExactPlan(k, keys.map(_.dataType).toArray, terms, aggs.size, runMode = true,
            Array.emptyDoubleArray, Array(0), Array(0, 1))
        }
      }
    } else if (keys.size > MaxKeys || !keys.forall(k =>
        k.isInstanceOf[Attribute] && supportedKeyType(k.dataType)) ||
        aggs.size < FieldsPerTerm || aggs.size > MaxTerms * FieldsPerTerm + 1 ||
        !aggs.forall(a => a.mode == Partial && !a.isDistinct && a.filter.isEmpty)) {
      None
    } else {
      val count = aggs.last.aggregateFunction match {
        case GpuCount(Seq(l: GpuLiteral), _) => l.value != null
        case _ => false
      }
      val groups = if (count) aggs.dropRight(1) else aggs
      val xs = groups.grouped(FieldsPerTerm).map(measure).toList
      if (xs.forall(_.isDefined) && kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8) {
        kernel.map { k =>
          val compiled = compileTerms(xs.flatten)
          val terms = GpuBindReferences.bindGpuReferencesTiered(
            keys ++ compiled.baseExprs, input, conf, metrics)
          new ExactPlan(k, keys.map(_.dataType).toArray, terms, aggs.size, runMode = false,
            compiled.consts, compiled.prog, compiled.progOff)
        }
      } else {
        None
      }
    }
  }
}

// The fast path returns post-update buffers. Any null, unsupported dictionary key,
// excessive cardinality or inexact digit takes the original cuDF path for this batch.
private[rapids] class ExactPlan(kernel: ExactReduction, keyTypes: Array[DataType],
    terms: GpuTieredProject, nAgg: Int, runMode: Boolean,
    consts: Array[Double], prog: Array[Int], progOff: Array[Int]) {
  private val keys = keyTypes.length
  private val valueCount = progOff.length - 1
  private val ScratchBytes = 16 * 1024L // bounded by the native result size assertion
  private val GenScratchBytes = 144 * 1024L
  private val generalFallbacks = new java.util.concurrent.atomic.AtomicInteger(0)

  // Each output column starts on a 256-byte boundary. Bound the speculative allocation
  // for high-cardinality input, where the existing retryable cuDF path is preferable.
  private val RunColumns = keys + ExactReduction.FieldsPerTerm
  private val MaxRunBytes = 512L * 1024 * 1024
  private val Alignment = 32L

  private def sorted(cols: Array[ColumnVector], n: Int): Option[SpillableColumnarBatch] = {
    withResource(DeviceMemoryBuffer.allocate(8L)) { scratch =>
      def run(out: Long, stride: Long): Int = {
        if (keys == 1) {
          kernel.runs(Cuda.DEFAULT_STREAM.getStream,
            scratch.getAddress, n, cols(0).getData.getAddress,
            cols(1).getData.getAddress, out, stride)
        } else {
          kernel.runs2(Cuda.DEFAULT_STREAM.getStream,
            scratch.getAddress, n, cols(0).getData.getAddress, cols(1).getData.getAddress,
            cols(2).getData.getAddress, out, stride)
        }
      }
      val rows = run(0L, 0L)
      val stride = (rows + Alignment - 1) / Alignment * Alignment
      val bytes = stride * RunColumns * java.lang.Long.BYTES
      if (rows <= 0 || bytes > MaxRunBytes) {
        None
      } else {
        withResource(DeviceMemoryBuffer.allocate(bytes)) { buffer =>
          if (run(buffer.getAddress, stride) != rows) {
            None
          } else {
            val dblColIdx = keys + 5
            val result = (0 until RunColumns).toArray.safeMap[SparkColumnVector] { i =>
              val dtype = if (i == dblColIdx) DType.FLOAT64 else DType.INT64
              val col = closeOnExcept(buffer.slice(i * stride * 8, rows.toLong * 8)) { data =>
                new ColumnVector(dtype, rows, java.util.Optional.of(Long.box(0L)),
                  data, null, null)
              }
              GpuColumnVector.from(col, if (i == dblColIdx) DoubleType else LongType)
            }
            Some(SpillableColumnarBatch(new ColumnarBatch(result, rows),
              SpillPriorities.ACTIVE_BATCHING_PRIORITY))
          }
        }
      }
    }
  }

  private def buildAggColumns(
      rows: Array[Array[Long]]): Array[SparkColumnVector] = {
    val numGroups = rows.length
    val colBytes = numGroups.toLong * java.lang.Long.BYTES
    val strideBytes = (colBytes + 63L) & ~63L
    val totalBytes = strideBytes * nAgg
    val devBuf = withResource(HostMemoryBuffer.allocate(totalBytes, false)) { hmb =>
      var colIdx = 0
      while (colIdx < nAgg) {
        val baseOff = colIdx * strideBytes
        val pos = 2 + (colIdx / ExactReduction.FieldsPerTerm) * 4
        val rem = colIdx % ExactReduction.FieldsPerTerm
        var r = 0
        while (r < numGroups) {
          val v = rem match {
            case 0 | 1 => rows(r)(1)
            case 5 => rows(r)(pos + 3)
            case d => rows(r)(pos + d - 2)
          }
          hmb.setLong(baseOff + r.toLong * java.lang.Long.BYTES, v)
          r += 1
        }
        colIdx += 1
      }
      closeOnExcept(DeviceMemoryBuffer.allocate(totalBytes)) { dmb =>
        dmb.copyFromHostBuffer(hmb)
        dmb
      }
    }
    withResource(devBuf) { dmb =>
      (0 until nAgg).toArray.safeMap[SparkColumnVector] { index =>
        val isDbl = (index % ExactReduction.FieldsPerTerm) == 5
        val dt = if (isDbl) DType.FLOAT64 else DType.INT64
        val sparkDt = if (isDbl) DoubleType else LongType
        val cv = closeOnExcept(dmb.slice(index * strideBytes, colBytes)) { slice =>
          new ColumnVector(dt, numGroups, java.util.Optional.of(Long.box(0L)), slice, null, null)
        }
        GpuColumnVector.from(cv, sparkDt)
      }
    }
  }

  private def computeGeneral(
      cols: Array[ColumnVector],
      numRows: Int,
      maskAddr: Long): Option[Option[SpillableColumnarBatch]] = {
    if (keys <= 0 || numRows <= 0 || generalFallbacks.get() >= 2) {
      None
    } else {
      val kinds = new Array[Int](keys)
      val data1 = new Array[Long](keys)
      val data2 = new Array[Long](keys)
      var validCols = true
      var ki = 0
      while (ki < keys && validCols) {
        val c = cols(ki)
        keyTypes(ki) match {
          case IntegerType | DateType
              if c.getData != null && c.getType.getSizeInBytes == Integer.BYTES =>
            kinds(ki) = 1
            data1(ki) = c.getData.getAddress
          case LongType
              if c.getData != null && c.getType.getSizeInBytes == java.lang.Long.BYTES =>
            kinds(ki) = 2
            data1(ki) = c.getData.getAddress
          case StringType
              if c.getType == DType.STRING && c.getOffsets != null &&
                 c.getOffsets.getLength == (numRows.toLong + 1L) * Integer.BYTES =>
            kinds(ki) = 3
            data1(ki) = c.getOffsets.getAddress
            data2(ki) = Option(c.getData).fold(0L)(_.getAddress)
          case _ =>
            validCols = false
        }
        ki += 1
      }
      if (!validCols || cols.drop(keys).exists(_.getData == null)) {
        None
      } else {
        val packed = withResource(DeviceMemoryBuffer.allocate(GenScratchBytes)) { scratch =>
          kernel.reduceGeneralMasked(
            Cuda.DEFAULT_STREAM.getStream,
            scratch.getAddress,
            scratch.getLength,
            numRows,
            maskAddr,
            kinds,
            data1,
            data2,
            cols.drop(keys).map(_.getData.getAddress),
            consts,
            prog,
            progOff)
        }
        if (packed == null) {
          generalFallbacks.incrementAndGet()
          None
        } else if (packed.isEmpty) {
          Some(None)
        } else {
          val width = 2 + 4 * valueCount
          val rows = packed.grouped(width).toArray
          val gatheredKeys = withResource(new ai.rapids.cudf.Table(cols.take(keys): _*)) { kt =>
            withResource(ColumnVector.fromInts(rows.map(_(0).toInt): _*)) { gmap =>
              withResource(kt.gather(gmap)) { gTbl =>
                (0 until keys).toArray.safeMap[SparkColumnVector] { idx =>
                  GpuColumnVector.from(gTbl.getColumn(idx).incRefCount(), keyTypes(idx))
                }
              }
            }
          }
          val outBatch = closeOnExcept(gatheredKeys) { kCols =>
            val aCols = buildAggColumns(rows)
            new ColumnarBatch(kCols ++ aCols, rows.length)
          }
          Some(Some(SpillableColumnarBatch(outBatch, SpillPriorities.ACTIVE_BATCHING_PRIORITY)))
        }
      }
    }
  }

  def computeWithMask(
      cb: ColumnarBatch,
      mask: Option[ColumnVector]): Option[Option[SpillableColumnarBatch]] = {
    if (cb.numRows() <= 0) {
      None
    } else if (runMode && mask.isDefined) {
      None
    } else if (!runMode && keys > 0 && generalFallbacks.get() >= 2 &&
        !keyTypes.forall(_ == StringType)) {
      None
    } else {
      val maskAddr = mask.flatMap(m => Option(m.getData).map(_.getAddress)).getOrElse(0L)
      if (mask.isDefined && maskAddr == 0L) {
        None
      } else {
        withResource(terms.project(cb)) { batch =>
          val cols = GpuColumnVector.extractColumns(batch).map(_.getBase)
          val n = batch.numRows()
          if (cols.exists(_.getNullCount != 0) || cols.drop(keys).exists(_.getData == null)) {
            None
          } else if (runMode && (keys == 1 || keys == 2) &&
              cols.take(keys).forall(_.getType == DType.INT64)) {
            sorted(cols, n).map(Some(_))
          } else if (keyTypes.forall(_ == StringType) &&
              cols.take(keys).forall(c => c.getData != null && c.getData.getLength == n.toLong)) {
            val keyOffAddrs = cols.take(keys).map { c =>
              if (com.nvidia.spark.rapids.parquet.PackedPages.isUnitOffsetColumn(c)) {
                0L
              } else {
                c.getOffsets.getAddress
              }
            }
            val data = withResource(DeviceMemoryBuffer.allocate(ScratchBytes)) { scratch =>
              kernel.reduceMasked(Cuda.DEFAULT_STREAM.getStream, scratch.getAddress,
                scratch.getLength, n, maskAddr, keyOffAddrs,
                cols.take(keys).map(_.getData.getAddress),
                cols.drop(keys).map(_.getData.getAddress), consts, prog, progOff)
            }
            if (data == null) {
              computeGeneral(cols, n, maskAddr)
            } else if (data.isEmpty) {
              Some(None)
            } else {
              val rows = data.grouped(2 + 4 * valueCount).toArray
              val keyCols = (0 until keys).toArray.safeMap[SparkColumnVector] { i =>
                val shift = 8 * (keys - i - 1)
                val names = rows.map(r => ((r(0) >>> shift) & 255).toChar.toString)
                GpuColumnVector.from(ColumnVector.fromStrings(names: _*), StringType)
              }
              val outBatch = closeOnExcept(keyCols) { kCols =>
                new ColumnarBatch(kCols ++ buildAggColumns(rows), rows.length)
              }
              Some(Some(SpillableColumnarBatch(outBatch,
                SpillPriorities.ACTIVE_BATCHING_PRIORITY)))
            }
          } else {
            computeGeneral(cols, n, maskAddr)
          }
        }
      }
    }
  }

  def compute(cb: ColumnarBatch): Option[SpillableColumnarBatch] =
    computeWithMask(cb, None).flatMap(identity)
}
