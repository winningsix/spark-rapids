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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.rapids.{GpuAnd, GpuEqualNullSafe, GpuEqualTo, GpuGreaterThan, GpuLessThan, GpuOr}
import org.apache.spark.sql.types.{BooleanType, DoubleType, IntegerType, ShortType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuFilterSuite extends RmmSparkRetrySuiteBase {
  private val left = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "left")
  private val right = GpuBoundReference(1, IntegerType, nullable = true)(ExprId(1), "right")
  private val both = GpuAnd(GpuIsNotNull(left), GpuIsNotNull(right))

  private def checkFilter(
      condition: GpuExpression,
      lastValue: Integer,
      expected: Seq[Int],
      passThrough: Boolean,
      swapInputs: Boolean = false,
      narrow: Boolean = false): Unit = {
    val tiers = if (swapInputs) Seq(Seq(right, left), Seq(condition)) else Seq(Seq(condition))
    var projected = false
    val project = new GpuTieredProject(tiers) {
      override def project(batch: ColumnarBatch): ColumnarBatch = {
        projected = true
        super.project(batch)
      }
    }
    val input = closeOnExcept(GpuColumnVector.from(ColumnVector.fromInts(1, 2), IntegerType)) {
      first =>
        closeOnExcept(GpuColumnVector.from(ColumnVector.fromBoxedInts(3, lastValue),
          IntegerType)) { second =>
          new ColumnarBatch(Array(first, second), 2)
        }
    }
    val selection = if (narrow) Some(GpuTieredProject(Seq(Seq(left)))) else None
    val batches = GpuFilter.filterAndClose(input, project, NoopMetric, NoopMetric, NoopMetric,
      selection)
    withResource(batches.next()) { output =>
      assert(projected != passThrough)
      assert(output.numCols() == (if (narrow) 1 else 2))
      assert(output.numRows() == expected.size)
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert(expected.indices.map(host.getInt) == expected)
      }
    }
    assert(!batches.hasNext)
  }

  test("non-null filter passes through batches with no nulls in the referenced columns") {
    checkFilter(GpuIsNotNull(left), null, Seq(1, 2), passThrough = true)
    checkFilter(both, 4, Seq(1, 2), passThrough = true)
  }

  test("non-null filter checks each batch and every conjunct") {
    checkFilter(both, null, Seq(1), passThrough = false)
    checkFilter(GpuAnd(GpuIsNotNull(left), GpuIsNull(right)), null, Seq(2), passThrough = false)
  }

  test("a final tier reference can point to a different input column") {
    checkFilter(GpuIsNotNull(left), null, Seq(1), passThrough = false, swapInputs = true)
  }

  test("filter reads a discarded column even when only the left column is gathered") {
    checkFilter(both, 4, Seq(1, 2), passThrough = true, narrow = true)
    checkFilter(both, null, Seq(1), passThrough = false, narrow = true)
    checkFilter(GpuIsNull(right), 4, Seq.empty, passThrough = false, narrow = true)
    checkFilter(GpuIsNotNull(left), null, Seq(1), passThrough = false,
      swapInputs = true, narrow = true)
  }

  test("filter reorders selected columns on each retry split") {
    val input = closeOnExcept(GpuColumnVector.from(ColumnVector.fromInts(1, 2, 3, 4),
      IntegerType)) { first =>
      closeOnExcept(GpuColumnVector.from(ColumnVector.fromBoxedInts(5, null, null, 8),
        IntegerType)) { second =>
        new ColumnarBatch(Array(first, second), 4)
      }
    }
    val project = GpuTieredProject(Seq(Seq(right, left)))
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val batches = GpuFilter.filterAndClose(input, GpuTieredProject(Seq(Seq(both))),
      NoopMetric, NoopMetric, NoopMetric, Some(project))
    val rows = batches.map { batch =>
      withResource(batch) { output =>
        assert(output.numRows() == 1)
        (0 until 2).map { i =>
          withResource(output.column(i).asInstanceOf[GpuColumnVector].copyToHost())(_.getInt(0))
        }
      }
    }.toList
    assert(rows == List(Seq(5, 1), Seq(8, 4)))
  }

  test("a true non-null guard preserves the other operand including nulls") {
    val flag = GpuBoundReference(1, BooleanType, nullable = true)(ExprId(1), "flag")
    val guard = GpuIsNotNull(left)
    val input = closeOnExcept(GpuColumnVector.from(ColumnVector.fromInts(1, 2, 3), IntegerType)) {
      first =>
        closeOnExcept(GpuColumnVector.from(ColumnVector.fromBoxedBooleans(true, null, false),
          BooleanType)) { second =>
          new ColumnarBatch(Array(first, second), 3)
        }
    }
    withResource(input) { batch =>
      Seq(GpuAnd(guard, flag), GpuAnd(flag, guard)).foreach { expr =>
        withResource(expr.columnarEval(batch)) { result =>
          assert(result.getBase eq batch.column(1).asInstanceOf[GpuColumnVector].getBase)
          withResource(result.copyToHost()) { host =>
            assert(host.getBoolean(0) && host.isNullAt(1) && !host.getBoolean(2))
          }
        }
      }
    }
  }

  test("only strict comparisons in a filter conjunction imply non-null inputs") {
    val a = AttributeReference("a", IntegerType)()
    val b = AttributeReference("b", IntegerType)()
    val check = GpuIsNotNull(a)
    val cmp = GpuLessThan(b, a)
    assert(GpuFilter.simplifyCondition(GpuAnd(check, GpuAnd(cmp, GpuIsNotNull(b)))) == cmp)
    val membership = GpuInSet(a, Seq(1, 2, 3))
    assert(GpuFilter.simplifyCondition(GpuAnd(check, membership)) == membership)
    val cast = GpuCast(b, ShortType, ansiMode = true)()
    val guarded = GpuAnd(GpuAnd(check, cmp), GpuIsNotNull(cast))
    assert(GpuFilter.simplifyCondition(guarded) == guarded)
    val other = GpuIsNotNull(a.newInstance())
    val kept = GpuAnd(cmp, other)
    assert(GpuFilter.simplifyCondition(GpuAnd(check, kept)) == kept)
    Seq(GpuEqualNullSafe(a, b), GpuOr(cmp, GpuIsNull(a)),
      GpuEqualTo(GpuIsNull(a), GpuLiteral(true))).foreach { term =>
      val condition = GpuAnd(check, term)
      assert(GpuFilter.simplifyCondition(condition) == condition)
    }
  }

  test("legacy double to int casts preserve nulls and equality on round trip") {
    val ref = GpuBoundReference(0, DoubleType, nullable = true)(ExprId(0), "d")
    val digit = GpuCast(ref, IntegerType)()
    val restored = GpuCast(digit, DoubleType)()
    val values = Seq[java.lang.Double](null, Double.NaN, Double.NegativeInfinity,
      Double.PositiveInfinity, -0.0, -2.5, 3.0, Int.MinValue.toDouble, Int.MaxValue.toDouble)
    val input = ColumnVector.fromBoxedDoubles(values: _*)
    val batch = closeOnExcept(GpuColumnVector.from(input, DoubleType)) { column =>
      new ColumnarBatch(Array(column), values.size)
    }
    withResource(batch) { cb =>
      withResource(digit.columnarEval(cb)) { ints =>
        withResource(ints.copyToHost()) { host =>
          assert(host.isNullAt(0))
          values.indices.drop(1).foreach(i => assert(host.getInt(i) == values(i).intValue()))
        }
      }
      Seq((ref, restored), (restored, ref)).foreach { case (a, b) =>
        Seq(GpuEqualTo(a, b), GpuEqualNullSafe(a, b)).foreach { cmp =>
          withResource(cmp.columnarEval(cb)) { mask =>
            withResource(mask.copyToHost()) { host =>
              if (cmp.nullable) assert(host.isNullAt(0)) else assert(host.getBoolean(0))
              values.indices.drop(1).foreach { i =>
                val value = values(i).doubleValue()
                assert(host.getBoolean(i) == (value == value.toInt.toDouble))
              }
            }
          }
        }
      }
    }
  }

  test("scalar floating comparisons agree with column comparisons in both directions") {
    val ref = GpuBoundReference(0, DoubleType, nullable = true)(ExprId(0), "d")
    val values = Seq[java.lang.Double](null, Double.NaN, Double.NegativeInfinity,
      -0.0, 0.0, 1.0, Double.PositiveInfinity)
    def mask(result: ColumnVector): Seq[Option[Boolean]] = withResource(result) { column =>
      withResource(column.copyToHost()) { host =>
        values.indices.map(i => if (host.isNull(i)) None else Some(host.getBoolean(i)))
      }
    }
    val input = ColumnVector.fromBoxedDoubles(values: _*)
    withResource(GpuColumnVector.from(input, DoubleType)) { column =>
      values.foreach { value =>
        withResource(GpuScalar(value, DoubleType)) { scalar =>
          withResource(GpuColumnVector.from(scalar, values.size)) { repeated =>
            Seq(GpuEqualTo(ref, ref), GpuEqualNullSafe(ref, ref), GpuLessThan(ref, ref),
              GpuGreaterThan(ref, ref)).foreach { op =>
              assert(mask(op.doColumnar(column, scalar)) == mask(op.doColumnar(column, repeated)))
              assert(mask(op.doColumnar(scalar, column)) == mask(op.doColumnar(repeated, column)))
            }
          }
        }
      }
    }
  }
}
