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

import ai.rapids.cudf.{ColumnVector, Cuda, DeviceMemoryBuffer, HostMemoryBuffer}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId}
import org.apache.spark.sql.rapids.{GpuAnd, GpuBitwiseAnd, GpuEndsWith, GpuEqualNullSafe, GpuEqualTo, GpuGreaterThan, GpuGreaterThanOrEqual, GpuLessThan, GpuLessThanOrEqual, GpuNot, GpuOr, GpuStartsWith}
import org.apache.spark.sql.types.{BooleanType, DateType, Decimal, DecimalType, DoubleType, FloatType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

class ExactReductionSuite extends AnyFunSuite {
  test("range selection preserves order and rejects nulls across validity words") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, LongType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, IntegerType, nullable = true)(ExprId(1), "y")
    val n = 65539
    val values = Array.tabulate[java.lang.Long](n) { i =>
      if (i % 13 == 0) null else Long.box(Long.MinValue + i % 11)
    }
    val flags = Array.tabulate[Integer](n)(i => if (i % 7 == 0) null else Int.box(i % 3))
    val lower = GpuGreaterThanOrEqual(x, GpuLiteral(Long.MinValue + 2))
    val upper = GpuLessThanOrEqual(x, GpuLiteral(Long.MinValue + 7))
    val tighter = GpuGreaterThan(x, GpuLiteral(Long.MinValue + 3))
    val range = GpuAnd(GpuAnd(tighter, lower), upper)
    val condition = GpuAnd(range, GpuEqualTo(y, GpuLiteral(1)))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedLongs(values: _*)) { a =>
        closeOnExcept(ColumnVector.fromBoxedInts(flags: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, LongType),
            GpuColumnVector.from(b, IntegerType)), n)
        }
      }
      withResource(batch) { cb =>
        val (nullable, rejects) = ExactReduction.rangeMask(GpuOr(lower, GpuIsNull(y)), cb).get
        withResource(nullable) { mask =>
          assert(!rejects)
          withResource(mask.copyToHost()) { host =>
            assert(values.indices.forall { i =>
              host.getBoolean(i) == (flags(i) == null || (i % 13 != 0 && i % 11 >= 2))
            })
          }
        }
        val (mixed, rejectsNulls) = ExactReduction.rangeMask(condition, cb).get
        withResource(mixed) { mask =>
          assert(rejectsNulls)
          assert(mask.getNullCount == 0)
          withResource(mask.copyToHost()) { host =>
            assert(values.indices.forall { i =>
              val keep = i % 13 != 0 && i % 7 != 0 && i % 11 >= 4 && i % 11 <= 7 && i % 3 == 1
              host.getBoolean(i) == keep
            })
          }
        }
        val impossible = GpuAnd(GpuIsNotNull(y),
          GpuAnd(upper, GpuGreaterThanOrEqual(x, GpuLiteral(Long.MaxValue))))
        Seq(impossible, GpuAnd(upper, GpuGreaterThan(x, GpuLiteral(Long.MaxValue))),
          GpuAnd(GpuLessThan(x, GpuLiteral(Long.MinValue)), upper),
          GpuAnd(GpuLessThan(y, GpuLiteral(Int.MinValue)), lower)).foreach { predicate =>
          withResource(ExactReduction.rangeMask(predicate, cb).get._1) { mask =>
            withResource(mask.any())(v => assert(!v.getBoolean))
          }
        }
      }
    }
  }

  test("string sets compare exact UTF-8 bytes and lengths in compound filters") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, StringType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, IntegerType, nullable = false)(ExprId(1), "y")
    val full = "12345678éééé"
    val keys = Seq("", "a", "a\u0000b", "12345678", full)
    val samples = keys ++ Seq(null, "a\u0000", "A", full + "x", "12345678éééa", "é")
    val n = 65539
    val values = Array.tabulate(n)(i => samples(i % samples.size))
    val flags = Array.tabulate(n)(_ % 7)
    val in = GpuInSet(x, keys.map(UTF8String.fromString) :+ null)
    val eq = GpuEqualTo(x, GpuLiteral("é"))
    val expr = GpuOr(GpuAnd(in, GpuLessThan(y, GpuLiteral(4))),
      GpuOr(eq, GpuEqualTo(y, GpuLiteral(6))))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromStrings(values: _*)) { a =>
        closeOnExcept(ColumnVector.fromInts(flags: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, StringType),
            GpuColumnVector.from(b, IntegerType)), n)
        }
      }
      withResource(batch) { cb =>
        withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
          withResource(mask.copyToHost()) { host =>
            assert(values.indices.forall { i =>
              val keep = (keys.contains(values(i)) && flags(i) < 4) ||
                values(i) == "é" || flags(i) == 6
              host.getBoolean(i) == keep
            })
          }
        }
        val member = GpuAlias(in, "member")()
        val single = GpuAlias(eq, "single")()
        val shared = GpuOr(
          GpuBoundReference(1, BooleanType, nullable = true)(member.exprId, "member"),
          GpuBoundReference(0, BooleanType, nullable = true)(single.exprId, "single"))
        val project = new GpuTieredProject(Seq(Seq(single, member), Seq(shared))) {
          override def project(batch: ColumnarBatch): ColumnarBatch =
            fail("expected fused string membership")
        }
        withResource(GpuFilter(cb, project)) { filtered =>
          assert(filtered.numRows() == values.count(v => keys.contains(v) || v == "é"))
        }
        val tooLong = GpuEqualTo(x, GpuLiteral(full + "x"))
        assert(ExactReduction.rangeMask(GpuAnd(in, tooLong), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuNot(in), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuInSet(x, Seq.fill(63)(UTF8String.EMPTY_UTF8)), cb)
          .isEmpty)
      }
    }
  }

  test("binary prefix, suffix and exclusions preserve null and byte boundaries") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, StringType, nullable = true)(ExprId(0), "x")
    val full = "12345678éééé"
    val samples = Seq(null, "", "é", "a", "É", "é\u0000", "aé\u0000", full, full + "a",
      "a" + full, full + full, "é\u0000" + full, "a" + full + "é\u0000")
    // Cross the 65536-row filter threshold and include a partial validity word.
    val values = Array.tabulate(65539)(i => samples(i % samples.size))
    val excluded = Seq("a", full).map(UTF8String.fromString)
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromStrings(values: _*)) { a =>
        new ColumnarBatch(Array(GpuColumnVector.from(a, StringType)), values.length)
      }
      withResource(batch) { cb =>
        def check(expr: Expression)(expected: String => Boolean): Unit = {
          withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
            withResource(mask.copyToHost()) { host =>
              assert(values.indices.forall { i =>
                host.getBoolean(i) == (values(i) != null && expected(values(i)))
              })
            }
          }
        }
        for (key <- Seq("", "é", "é\u0000", full)) {
          val starts = GpuStartsWith(x, GpuLiteral(key))
          val ends = GpuEndsWith(x, GpuLiteral(key))
          check(GpuAnd(starts, GpuNot(ends)))(v => v.startsWith(key) && !v.endsWith(key))
          check(GpuOr(GpuNot(starts), ends))(v => !v.startsWith(key) || v.endsWith(key))
          check(GpuAnd(starts, GpuNot(GpuInSet(x, excluded)))) { v =>
            v.startsWith(key) && v != "a" && v != full
          }
          check(GpuAnd(ends, GpuNot(GpuEqualTo(x, GpuLiteral(key))))) { v =>
            v.endsWith(key) && v != key
          }
        }
        val alias = GpuAlias(GpuNot(GpuStartsWith(x, GpuLiteral("é"))), "other")()
        val ref = GpuBoundReference(0, BooleanType, nullable = true)(alias.exprId, "other")
        val project = new GpuTieredProject(Seq(Seq(alias), Seq(GpuAnd(ref, ref)))) {
          override def project(batch: ColumnarBatch): ColumnarBatch =
            fail("expected a fused negated prefix")
        }
        withResource(GpuFilter(cb, project)) { filtered =>
          assert(filtered.numRows() == values.count(v => v != null && !v.startsWith("é")))
        }
        assert(ExactReduction.rangeMask(GpuNot(GpuInSet(x, excluded :+ null)), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuEndsWith(x, GpuLiteral(full + "x")), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuStartsWith(x, x), cb).isEmpty)
      }
    }
  }

  test("shared comparisons bind through successive tiers without expanding compound aliases") {
    val x = GpuBoundReference(0, LongType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, LongType, nullable = true)(ExprId(1), "y")
    val same = GpuAlias(GpuEqualNullSafe(x, y), "same")()
    val first = Seq(y, same)
    val key = GpuBoundReference(0, LongType, nullable = true)(y.exprId, "key")
    val equal = GpuBoundReference(1, BooleanType, nullable = false)(same.exprId, "same")
    val different = GpuAlias(GpuNot(equal), "different")()
    val missing = GpuAlias(GpuIsNull(key), "missing")()
    val second = Seq(equal, different, missing)
    val a = GpuBoundReference(0, BooleanType, nullable = false)(same.exprId, "same")
    val b = GpuBoundReference(1, BooleanType, nullable = false)(different.exprId, "different")
    val c = GpuBoundReference(2, BooleanType, nullable = false)(missing.exprId, "missing")
    val expr = GpuOr(a, GpuAnd(b, c))
    val expected = GpuOr(same.child, GpuAnd(GpuNot(same.child), GpuIsNull(y)))
    assert(ExactReduction.rangePredicate(Seq(first, second, Seq(expr))).contains(expected))
    val compound = GpuAlias(GpuAnd(equal, GpuIsNull(key)), "both")()
    assert(ExactReduction.rangePredicate(Seq(first, Seq(compound), Seq(a))).isEmpty)
  }

  test("shared null checks fuse across empty strings and absent validity buffers") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, StringType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, IntegerType, nullable = false)(ExprId(1), "y")
    val n = 65539
    val strings = Array.tabulate(n)(i => if (i % 3 == 0) null else "")
    val missing = GpuAlias(GpuIsNull(x), "missing")()
    val ref = GpuBoundReference(1, BooleanType, nullable = false)(missing.exprId, "missing")
    val key = GpuBoundReference(0, IntegerType, nullable = false)(y.exprId, "key")
    val condition = GpuOr(GpuIsNull(key), GpuAnd(ref, ref))
    val project = new GpuTieredProject(Seq(Seq(y, missing), Seq(condition))) {
      override def project(batch: ColumnarBatch): ColumnarBatch =
        fail("expected a fused null check")
    }
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromStrings(strings: _*)) { a =>
        closeOnExcept(ColumnVector.fromInts((0 until n): _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, StringType),
            GpuColumnVector.from(b, IntegerType)), n)
        }
      }
      withResource(batch) { cb =>
        withResource(GpuFilter(cb, project)) { filtered =>
          assert(filtered.numRows() == strings.count(_ == null))
          withResource(filtered.column(1).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
            host => assert((0 until filtered.numRows()).forall(i => host.getInt(i) == 3 * i))
          }
        }
      }
    }
  }

  test("nested range filters keep rows when another branch passes a null operand") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, LongType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, IntegerType, nullable = true)(ExprId(1), "y")
    val n = 65539
    val values = Array.tabulate[java.lang.Long](n)(i =>
      if (i % 7 == 0) null else Long.box(i % 13))
    val flags = Array.tabulate[Integer](n)(i => if (i % 5 == 0) null else Int.box(i % 3))
    val range = GpuAnd(GpuGreaterThan(x, GpuLiteral(3L)), GpuLessThan(x, GpuLiteral(7L)))
    val either = GpuOr(range, GpuEqualTo(y, GpuLiteral(1)))
    val condition = GpuOr(GpuAnd(either, GpuLessThan(y, GpuLiteral(2))),
      GpuEqualTo(x, GpuLiteral(10L)))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedLongs(values: _*)) { a =>
        closeOnExcept(ColumnVector.fromBoxedInts(flags: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, LongType),
            GpuColumnVector.from(b, IntegerType)), n)
        }
      }
      withResource(batch) { cb =>
        def keep(i: Int): Boolean = {
          val matched = i % 7 != 0 && i % 13 > 3 && i % 13 < 7
          (i % 5 != 0 && i % 3 < 2 && (matched || i % 3 == 1)) ||
            (i % 7 != 0 && i % 13 == 10)
        }
        val (mask, rejectsNulls) = ExactReduction.rangeMask(condition, cb).get
        withResource(mask) { m =>
          assert(!rejectsNulls)
          withResource(m.copyToHost()) { host =>
            assert(values.indices.forall(i => host.getBoolean(i) == keep(i)))
          }
        }
        val project = new GpuTieredProject(Seq(Seq(condition))) {
          override def project(batch: ColumnarBatch): ColumnarBatch =
            fail("expected a fused range filter")
        }
        withResource(GpuFilter(cb, project)) { filtered =>
          assert(filtered.numRows() == values.indices.count(keep))
        }
        // A right-deep tree needs one stack bit per leaf. The first is the only match.
        val miss = GpuEqualTo(y, GpuLiteral(-1))
        val full = (1 until 32).foldLeft[Expression](
          miss)((acc, i) => GpuOr(if (i == 31) GpuIsNotNull(x) else miss, acc))
        withResource(ExactReduction.rangeMask(full, cb).get._1) { m =>
          withResource(m.copyToHost()) { host =>
            assert(values.indices.forall(i => host.getBoolean(i) == (i % 7 != 0)))
          }
        }
        assert(ExactReduction.rangeMask(GpuOr(miss, full), cb).isEmpty)
      }
    }
  }

  test("integer membership filters merge runs and preserve gaps and null alternatives") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, LongType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, IntegerType, nullable = true)(ExprId(1), "y")
    val keys = Seq[Any](Long.MaxValue, null, Long.MinValue, Long.MaxValue - 1, Long.MaxValue)
    val ids = GpuInSet(y, (40 to 80).reverse ++ Seq(2, 3, 5), useInSetSemantics = false)
    val expr = GpuOr(GpuInSet(x, keys), GpuAnd(ids, GpuLessThan(y, GpuLiteral(80))))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedLongs(Long.MinValue, Long.MaxValue,
          Long.MaxValue - 1, Long.MaxValue - 2, null, null, 0L, 0L, 0L, 0L)) { a =>
        closeOnExcept(ColumnVector.fromBoxedInts(null, 1, 4, 4, 3, null, 40, 79, 80, 39)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, LongType),
            GpuColumnVector.from(b, IntegerType)), 10)
        }
      }
      withResource(batch) { cb =>
        val expected = Seq(true, true, true, false, true, false, true, true, false, false)
        withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
          withResource(mask.copyToHost()) { host =>
            assert(expected.indices.forall(i => host.getBoolean(i) == expected(i)))
          }
        }
        assert(ExactReduction.rangeMask(GpuInSet(y, Seq(null)), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuNot(GpuInSet(x, keys)), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuNot(GpuInSet(y, Seq.empty)), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuInSet(y, 0 to 2048 by 64), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuInSet(y, 0 to 256), cb).isEmpty)
      }
    }
  }

  test("sparse membership bitmaps handle sign boundaries, bit 63 and multiple words") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, LongType, nullable = true)(ExprId(0), "x")
    val keys = Seq(Long.MinValue, Long.MinValue + 63, -31L, 32L, Long.MaxValue - 63,
      Long.MaxValue) ++ (100L to 300L by 2)
    val values = (keys.flatMap(k => Seq(k - 1, k, k + 1)) ++ Seq(0L, -1L)).map(Long.box) :+ null
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedLongs(values: _*)) { col =>
        new ColumnarBatch(Array(GpuColumnVector.from(col, LongType)), values.size)
      }
      withResource(batch) { cb =>
        val include = GpuInSet(x, keys.reverse ++ Seq[Any](null, -31L))
        val exclude = GpuNot(GpuInSet(x, keys.reverse :+ -31L))
        Seq(include -> true, exclude -> false).foreach { case (expr, acceptMatch) =>
          withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
            withResource(mask.copyToHost()) { host =>
              assert(values.indices.forall { i =>
                val expected = values(i) != null &&
                  (keys.contains(values(i).longValue()) == acceptMatch)
                host.getBoolean(i) == expected
              })
            }
          }
        }
      }
    }
  }

  test("exclusions require every range and bitmap to miss but allow a null alternative") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "x")
    val keys = (10 to 100) ++ Seq(101, 130, 193, 400)
    val values = Seq[Integer](null, 9, 10, 101, 102, 130, 131, 193, 194, 400, 401)
    val excluded = GpuNot(GpuInSet(x, keys, useInSetSemantics = false))
    val expr = GpuOr(GpuIsNull(x), GpuAnd(excluded, GpuNot(GpuEqualTo(x, GpuLiteral(131)))))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedInts(values: _*)) { col =>
        new ColumnarBatch(Array(GpuColumnVector.from(col, IntegerType)), values.size)
      }
      withResource(batch) { cb =>
        withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
          withResource(mask.copyToHost()) { host =>
            assert(values.indices.filter(i => host.getBoolean(i)) == Seq(0, 1, 4, 8, 10))
          }
        }
      }
    }
  }

  test("masked comparisons preserve sign bits and nulls under negation and disjunction") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, LongType, nullable = true)(ExprId(1), "y")
    val xs = Seq[Integer](null, Int.MinValue, -1, 0, 1, null, 2)
    val ys = Seq[java.lang.Long](null, null, Long.MinValue, -1L, 0L, 1L, null)
    val negativeEven = GpuEqualTo(GpuBitwiseAnd(x, GpuLiteral(Int.MinValue | 1)),
      GpuLiteral(Int.MinValue))
    val sign = GpuAlias(GpuBitwiseAnd(y, GpuLiteral(Long.MinValue)), "sign")()
    val shared = GpuBoundReference(1, LongType, nullable = true)(sign.exprId, "sign")
    val expr = GpuOr(negativeEven, GpuNot(GpuEqualTo(shared, GpuLiteral(Long.MinValue))))
    val predicate = ExactReduction.rangePredicate(Seq(Seq(x, sign), Seq(expr))).get
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedInts(xs: _*)) { a =>
        closeOnExcept(ColumnVector.fromBoxedLongs(ys: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, IntegerType),
            GpuColumnVector.from(b, LongType)), xs.size)
        }
      }
      withResource(batch) { cb =>
        withResource(ExactReduction.rangeMask(predicate, cb).get._1) { mask =>
          withResource(mask.copyToHost()) { host =>
            assert(xs.indices.filter(i => host.getBoolean(i)) == Seq(1, 4, 5))
          }
        }
        val unsupported = GpuEqualTo(GpuBitwiseAnd(x, x), GpuLiteral(0))
        assert(ExactReduction.rangeMask(GpuOr(negativeEven, unsupported), cb).isEmpty)
      }
    }
  }

  test("floating ranges order NaNs last and compare signed zeros equally") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, DoubleType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, FloatType, nullable = true)(ExprId(1), "y")
    // Indices are in Spark order, including negative NaNs with noncanonical payloads.
    val doubles = Seq(Double.NegativeInfinity, -1.0, -Double.MinPositiveValue, -0.0, 0.0,
      Double.MinPositiveValue, 1.0, Double.PositiveInfinity, Double.NaN,
      java.lang.Double.longBitsToDouble(-1L)).map(Double.box) :+ null
    val floats = Seq(Float.NegativeInfinity, -1.0f, -Float.MinPositiveValue, -0.0f, 0.0f,
      Float.MinPositiveValue, 1.0f, Float.PositiveInfinity, Float.NaN,
      java.lang.Float.intBitsToFloat(-1)).map(Float.box) :+ null
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedDoubles(doubles: _*)) { a =>
        closeOnExcept(ColumnVector.fromBoxedFloats(floats: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, DoubleType),
            GpuColumnVector.from(b, FloatType)), doubles.size)
        }
      }
      withResource(batch) { cb =>
        def check(expr: Expression, expected: Int*): Unit = {
          withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
            withResource(mask.copyToHost()) { host =>
              assert(doubles.indices.filter(i => host.getBoolean(i)) == expected)
            }
          }
        }
        check(GpuEqualTo(x, GpuLiteral(-0.0)), 3, 4)
        check(GpuEqualTo(y, GpuLiteral(Float.NaN)), 8, 9)
        check(GpuNot(GpuEqualTo(x, GpuLiteral(-0.0))), 0, 1, 2, 5, 6, 7, 8, 9)
        check(GpuNot(GpuEqualTo(y, GpuLiteral(Float.NaN))), 0, 1, 2, 3, 4, 5, 6, 7)
        check(GpuGreaterThan(x, GpuLiteral(Double.NaN)))
        check(GpuGreaterThan(y, GpuLiteral(Float.PositiveInfinity)), 8, 9)
        check(GpuAnd(GpuGreaterThan(x, GpuLiteral(-1.0)), GpuLessThan(y, GpuLiteral(0f))), 2)
        check(GpuOr(GpuLessThan(x, GpuLiteral(-Double.MinPositiveValue)),
          GpuGreaterThanOrEqual(y, GpuLiteral(Float.MinPositiveValue))), 0, 1, 5, 6, 7, 8, 9)
        check(GpuAnd(GpuLessThan(x, GpuLiteral(Double.NaN)),
          GpuGreaterThan(y, GpuLiteral(-0.0f))), 5, 6, 7)
      }
    }
  }

  test("date comparisons combine with membership across validity words") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, DateType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, DateType, nullable = true)(ExprId(1), "y")
    val n = 65539
    val left = Array.tabulate[Integer](n)(i => if (i % 7 == 0) null else Int.box(i % 5 - 2))
    val right = Array.tabulate[Integer](n)(i => if (i % 11 == 0) null else Int.box(i % 3 - 1))
    val expr = GpuAnd(GpuLessThan(x, y), GpuInSet(y, Seq(-1, 1)))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.timestampDaysFromBoxedInts(left: _*)) { a =>
        closeOnExcept(ColumnVector.timestampDaysFromBoxedInts(right: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, DateType),
            GpuColumnVector.from(b, DateType)), n)
        }
      }
      withResource(batch) { cb =>
        withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
          withResource(mask.copyToHost()) { host =>
            assert(left.indices.forall { i =>
              val keep = i % 7 != 0 && i % 11 != 0 && i % 3 != 1 && i % 5 - 2 < i % 3 - 1
              host.getBoolean(i) == keep
            })
          }
        }
        val same = GpuAlias(GpuEqualTo(x, y), "same")()
        val ref = GpuBoundReference(1, BooleanType, nullable = true)(same.exprId, "same")
        val date = GpuBoundReference(0, DateType, nullable = true)(y.exprId, "y")
        val condition = GpuOr(ref, GpuAnd(GpuNot(ref), GpuInSet(date, Seq(1))))
        val project = new GpuTieredProject(Seq(Seq(y, same), Seq(condition))) {
          override def project(batch: ColumnarBatch): ColumnarBatch =
            fail("expected a fused shared comparison")
        }
        withResource(GpuFilter(cb, project)) { filtered =>
          assert(filtered.numRows() == left.indices.count { i =>
            i % 7 != 0 && i % 11 != 0 && (i % 5 - 2 == i % 3 - 1 || i % 3 == 2)
          })
        }
        assert(ExactReduction.rangePredicate(Seq(Seq(y, GpuAlias(expr, "complex")()),
          Seq(condition))).isEmpty)
      }
    }
  }

  test("column comparisons use Spark ordering and check both validity masks") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val x = GpuBoundReference(0, DoubleType, nullable = true)(ExprId(0), "x")
    val y = GpuBoundReference(1, DoubleType, nullable = true)(ExprId(1), "y")
    val nan = java.lang.Double.longBitsToDouble(-1L)
    val left = Seq(-1.0, -0.0, Double.NaN, nan, Double.PositiveInfinity, 1.0)
      .map(Double.box) ++ Seq(null, Double.box(1.0), null)
    val right = Seq(-2.0, 0.0, nan, 2.0, Double.NaN, 2.0, 3.0).map(Double.box) ++
      Seq(null, null)
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromBoxedDoubles(left: _*)) { a =>
        closeOnExcept(ColumnVector.fromBoxedDoubles(right: _*)) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, DoubleType),
            GpuColumnVector.from(b, DoubleType)), left.size)
        }
      }
      withResource(batch) { cb =>
        def check(expr: Expression, expected: Int*): Unit = {
          withResource(ExactReduction.rangeMask(expr, cb).get._1) { mask =>
            withResource(mask.copyToHost()) { host =>
              assert(left.indices.filter(i => host.getBoolean(i)) == expected)
            }
          }
        }
        check(GpuEqualNullSafe(x, y), 1, 2, 8)
        check(GpuNot(GpuEqualNullSafe(x, y)), 0, 3, 4, 5, 6, 7)
        check(GpuAnd(GpuIsNull(x), GpuNot(GpuEqualNullSafe(x, y))), 6)
        check(GpuEqualTo(x, y), 1, 2)
        check(GpuNot(GpuEqualTo(x, y)), 0, 3, 4, 5)
        check(GpuGreaterThan(x, y), 0, 3)
        check(GpuGreaterThanOrEqual(x, y), 0, 1, 2, 3)
        check(GpuLessThanOrEqual(x, y), 1, 2, 4, 5)
        check(GpuOr(GpuLessThan(x, y), GpuEqualTo(x, GpuLiteral(1.0))), 4, 5, 7)
        check(GpuAnd(GpuLessThan(x, y), GpuLessThan(y, GpuLiteral(3.0))), 5)
        assert(ExactReduction.rangeMask(GpuNot(GpuLessThan(x, y)), cb).isEmpty)
      }
    }
  }

  test("decimal ranges compare signed unscaled values and require matching scales") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val price = DecimalType(9, 2)
    val amount = DecimalType(18, 4)
    val x = GpuBoundReference(0, price, nullable = true)(ExprId(0), "price")
    val y = GpuBoundReference(1, amount, nullable = true)(ExprId(1), "amount")
    val limit = 999999999999999999L
    val lower = GpuGreaterThan(x, GpuLiteral(Decimal(-101L, 9, 2), price))
    val upper = GpuLessThanOrEqual(y, GpuLiteral(Decimal(limit - 1, 18, 4), amount))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.decimalFromInts(-2, -101, -100, 0, 1, 2)) { a =>
        closeOnExcept(ColumnVector.decimalFromBoxedLongs(-4,
            Long.box(0), Long.box(limit - 1), Long.box(limit), null, Long.box(-limit))) { b =>
          new ColumnarBatch(Array(GpuColumnVector.from(a, price),
            GpuColumnVector.from(b, amount)), 5)
        }
      }
      withResource(batch) { cb =>
        val wrongScale = GpuLiteral(Decimal(-101L, 9, 3), DecimalType(9, 3))
        assert(ExactReduction.rangeMask(GpuEqualTo(x, y), cb).isEmpty)
        assert(ExactReduction.rangeMask(GpuAnd(GpuGreaterThan(x, wrongScale), upper), cb).isEmpty)
        val (mask, rejectsNulls) = ExactReduction.rangeMask(GpuAnd(lower, upper), cb).get
        withResource(mask) { m =>
          assert(rejectsNulls)
          withResource(m.copyToHost()) { host =>
            assert((0 until 5).map(i => host.getBoolean(i)) ==
              Seq(false, true, false, false, true))
          }
        }
      }
    }
  }

  test("strict ranges on non-null keys retain the all-pass check") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val id = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "id")
    val all = GpuAnd(GpuGreaterThan(id, GpuLiteral(-1)), GpuLessThan(id, GpuLiteral(3)))
    withRetryNoSplit[Unit] {
      val batch = closeOnExcept(ColumnVector.fromInts(0, 1, 2)) { ids =>
        new ColumnarBatch(Array(GpuColumnVector.from(ids, IntegerType)), 3)
      }
      withResource(batch) { cb =>
        val (mask, rejectsNulls) = ExactReduction.rangeMask(all, cb).get
        withResource(mask) { m =>
          assert(!rejectsNulls)
          withResource(m.all())(v => assert(v.getBoolean))
        }
      }
    }
  }

  private def reduce(keys: Array[String], values: Array[Double]): Option[Array[Long]] = {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    require(keys.length == values.length)
    withRetryNoSplit[Option[Array[Long]]] {
      withResource(ColumnVector.fromStrings(keys: _*)) { key =>
        withResource(ColumnVector.fromDoubles(values: _*)) { x =>
          withResource(DeviceMemoryBuffer.allocate(16384L)) { scratch =>
            Option(ExactReduction.kernel.get.reduce(Cuda.DEFAULT_STREAM.getStream,
              scratch.getAddress, scratch.getLength, keys.length, Array(key.getOffsets.getAddress),
              Array(key.getData.getAddress), Array(x.getData.getAddress)))
          }
        }
      }
    }
  }

  test("signed digit sums agree with an integer oracle across blocks and partial warps") {
    val radix = 1L << 30
    val keys = Array.tabulate(131089)(i => (65 + i % 13).toChar.toString)
    val values = Array.tabulate(keys.length) { i =>
      val v = i % 5 match {
        case 0 => 2.0
        case 1 => -1.0
        case 2 => -0.5
        case 3 => 0.25 + 1.0 / radix
        case _ => -1.0 / (radix * radix)
      }
      if (i % 3 == 0) -v else v
    }
    val result = reduce(keys, values).get.grouped(6).map { row =>
      val scaled = (BigInt(row(2)) * radix + row(3)) * radix + row(4)
      assert((row(0) >>> 8) == 1L)
      (row(0) & 255).toChar.toString -> (row(1), scaled)
    }.toMap
    val expected = keys.indices.groupBy(keys(_)).map { case (k, indices) =>
      val scaled = indices.map(i => BigInt((values(i) * (radix * radix)).toLong)).sum
      k -> (indices.size.toLong, scaled)
    }
    assert(result == expected)
  }

  test("striped fallback sums and exact digits agree across full and partial warps") {
    val radix = 1L << 30
    val maxDigit = radix - 1
    // All partial sums are exactly representable. Exercise repeated keys in
    // contiguous lanes and at a stride equal to the number of partials.
    val keys = Array.tabulate(99)(i => if (i < 32 || (i >= 64 && i % 4 == 0)) "a" else "b")
    for (digit <- 0 until 3) {
      val x = Math.scalb(maxDigit.toDouble, -30 * digit)
      val values = keys.map(k => if (k == "a") x else -x)
      val result = reduce(keys, values).get.grouped(6).toList
      assert(result.size == 2)
      result.foreach { row =>
        val key = (row(0) & 255).toChar.toString
        val count = keys.count(_ == key)
        val sum = count * (if (key == "a") maxDigit else -maxDigit)
        assert(count > 0 && row(1) == count)
        assert(java.lang.Double.longBitsToDouble(row(5)) == Math.scalb(sum.toDouble, -30 * digit))
        assert(row.slice(2, 5).sameElements(Array.fill[Long](3)(0).updated(digit, sum)))
      }
    }
  }

  test("repeated probes preserve every key in a full dictionary") {
    // Each warp encounters all 32 slots. Repeat across blocks and end with a partial warp.
    val groups = 32
    val rows = 2048 * 256 + 19 // One full grid and a second visit to the first block.
    val keys = Array.tabulate(rows)(i => ('A' + i % groups).toChar.toString)
    val values = Array.tabulate(rows)(i => i % groups - 15.5)
    val result = reduce(keys, values).get.grouped(6).toList
    assert(result.size == groups)
    assert(result.map(row => (row(0) & 255).toChar.toString).toSet == keys.take(groups).toSet)
    result.foreach { row =>
      val index = (row(0) & 255).toInt - 'A'
      val count = (rows + groups - 1 - index) / groups
      val value = index - 15.5
      assert(row(1) == count)
      assert(row(2) == count * value.toLong)
      assert(row(3) == count * Math.scalb(value - value.toLong, 30).toLong)
      assert(row(4) == 0L)
      assert(java.lang.Double.longBitsToDouble(row(5)) == count * value)
    }
  }

  test("unsupported groups and out-of-domain values request a full batch fallback") {
    val many = Array.tabulate(33)(i => (65 + i).toChar.toString)
    assert(reduce(many, Array.fill(many.length)(1.0)).isEmpty)
    assert(reduce(Array("a", "bb"), Array(1.0, 2.0)).isEmpty)
    Seq(Double.NaN, Double.NegativeInfinity, Math.scalb(1.0, -61), Math.scalb(1.0, 30))
      .foreach(x => assert(reduce(Array("a", "a"), Array(1.0, x)).isEmpty))
  }

  test("bounded long key runs emit complete signed buffers or reject the whole input") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    def run(keys: Array[Long], x: Double, expected: Int): Unit = {
      withRetryNoSplit[Unit] {
        withResource(ColumnVector.fromLongs(keys: _*)) { k =>
          withResource(ColumnVector.fromDoubles(Array.fill(keys.length)(x): _*)) { v =>
            withResource(DeviceMemoryBuffer.allocate(8L)) { scratch =>
              def launch(output: Long): Int =
                ExactReduction.kernel.get.runs(Cuda.DEFAULT_STREAM.getStream,
                  scratch.getAddress, keys.length, k.getData.getAddress, v.getData.getAddress,
                  output, 32L)

              val count = launch(0L)
              if (count == 0) {
                assert(expected == 0)
              } else {
                val bytes = 32L * 7 * 8
                withResource(DeviceMemoryBuffer.allocate(bytes)) { out =>
                  assert(launch(out.getAddress) == expected)
                  withResource(HostMemoryBuffer.allocate(bytes)) { host =>
                    host.copyFromDeviceBuffer(out)
                    val actual = (0 until expected).map { row =>
                      def field(i: Int): Long = host.getLong((i * 32L + row) * 8)
                      val n = keys.count(_ == field(0)).toLong
                      assert(n > 0 && n == field(1) && n == field(2))
                      assert(field(3) == -n && field(4) == -n * (1L << 29) && field(5) == 0L)
                      assert(java.lang.Double.longBitsToDouble(field(6)) == n * x)
                      field(0)
                    }
                    if (expected > 0) assert(actual.toSet == keys.toSet)
                  }
                }
              }
            }
          }
        }
      }
    }
    run(Array.fill(128)(-5L) ++ Array(0L, 1L, 1L), -1.5, 3)
    run(Array(2L, 1L), -1.5, 0)
    run(Array.fill(129)(4L), -1.5, 0)
    run(Array(1L, 1L), Double.NaN, 0)
  }

  test("reduceGeneral handles multi-byte strings, integers, and group-count overflow fallback") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    val radix = 1L << 30
    val nations = Array("UNITED STATES", "GERMANY", "SAUDI ARABIA", "INDONESIA", "")
    val years = Array(1992, 1995, 1998)
    val n = 65543
    val k0 = Array.tabulate(n)(i => nations((i * 7) % nations.length))
    val k1 = Array.tabulate(n)(i => years((i * 11) % years.length))
    val v0 = Array.tabulate(n)(i => (i % 17) - 8.25)
    withRetryNoSplit[Unit] {
      withResource(ColumnVector.fromStrings(k0: _*)) { c0 =>
        withResource(ColumnVector.fromInts(k1: _*)) { c1 =>
          withResource(ColumnVector.fromDoubles(v0: _*)) { cv =>
            withResource(DeviceMemoryBuffer.allocate(144 * 1024L)) { scratch =>
              val packed = ExactReduction.kernel.get.reduceGeneral(
                Cuda.DEFAULT_STREAM.getStream,
                scratch.getAddress,
                scratch.getLength,
                n,
                Array(3, 1),
                Array(c0.getOffsets.getAddress, c1.getData.getAddress),
                Array(Option(c0.getData).fold(0L)(_.getAddress), 0L),
                Array(cv.getData.getAddress))
              assert(packed != null)
              val rows = packed.grouped(6).toList
              assert(rows.size == nations.length * years.length)
              val actual = rows.map { r =>
                val ex = r(0).toInt
                val scaled = (BigInt(r(2)) * radix + r(3)) * radix + r(4)
                (k0(ex), k1(ex)) -> (r(1), scaled)
              }.toMap
              val scale60 = BigDecimal(BigInt(1) << 60)
              val expected = (0 until n).groupBy(i => (k0(i), k1(i))).map { case (k, idxs) =>
                val scaled = idxs.map(i => (BigDecimal(v0(i)) * scale60).toBigInt).sum
                k -> (idxs.size.toLong, scaled)
              }
              assert(actual == expected)

              // > 256 distinct groups must cleanly return null for fallback.
              val highCard = Array.tabulate(300)(i => i)
              withResource(ColumnVector.fromInts(highCard: _*)) { hc =>
                withResource(ColumnVector.fromDoubles(Array.fill(300)(1.0): _*)) { hv =>
                  val over = ExactReduction.kernel.get.reduceGeneral(
                    Cuda.DEFAULT_STREAM.getStream,
                    scratch.getAddress,
                    scratch.getLength,
                    300,
                    Array(1),
                    Array(hc.getData.getAddress),
                    Array(0L),
                    Array(hv.getData.getAddress))
                  assert(over == null)
                }
              }
            }
          }
        }
      }
    }
  }

  test("runs2 reduces unsorted secondary keys within bounded sorted primary runs") {
    assume(ExactReduction.kernel.isDefined && Cuda.getComputeCapabilityMajor >= 8)
    def run2(keys0: Array[Long], keys1: Array[Long], x: Double, expected: Int): Unit = {
      withRetryNoSplit[Unit] {
        withResource(ColumnVector.fromLongs(keys0: _*)) { k0 =>
          withResource(ColumnVector.fromLongs(keys1: _*)) { k1 =>
            withResource(ColumnVector.fromDoubles(Array.fill(keys0.length)(x): _*)) { v =>
              withResource(DeviceMemoryBuffer.allocate(8L)) { scratch =>
                def launch(output: Long): Int = ExactReduction.kernel.get.runs2(
                  Cuda.DEFAULT_STREAM.getStream,
                  scratch.getAddress,
                  keys0.length,
                  k0.getData.getAddress,
                  k1.getData.getAddress,
                  v.getData.getAddress,
                  output,
                  32L)
                val count = launch(0L)
                if (count == 0) {
                  assert(expected == 0)
                } else {
                  val bytes = 32L * 8 * 8
                  withResource(DeviceMemoryBuffer.allocate(bytes)) { out =>
                    assert(launch(out.getAddress) == expected)
                    withResource(HostMemoryBuffer.allocate(bytes)) { host =>
                      host.copyFromDeviceBuffer(out)
                      val pairs = keys0.zip(keys1)
                      val actual = (0 until expected).map { row =>
                        def field(i: Int): Long = host.getLong((i * 32L + row) * 8)
                        val pair = (field(0), field(1))
                        val n = pairs.count(_ == pair).toLong
                        assert(n > 0 && n == field(2) && n == field(3))
                        assert(field(4) == -n && field(5) == -n * (1L << 29) && field(6) == 0L)
                        assert(java.lang.Double.longBitsToDouble(field(7)) == n * x)
                        pair
                      }
                      if (expected > 0) assert(actual.toSet == pairs.toSet)
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    run2(Array(10L, 10L, 10L, 12L), Array(50L, 20L, 50L, 20L), -1.5, 3)
    run2(Array(2L, 1L), Array(1L, 2L), -1.5, 0)
    run2(Array.fill(33)(4L), Array.tabulate(33)(_.toLong), -1.5, 0)
    run2(Array(1L, 1L), Array(2L, 3L), Double.NaN, 0)
  }
}
