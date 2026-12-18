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

import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.rapids.GpuAnd
import org.apache.spark.sql.types.{BooleanType, IntegerType}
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
      swapInputs: Boolean = false): Unit = {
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
    val batches = GpuFilter.filterAndClose(input, project, NoopMetric, NoopMetric, NoopMetric)
    withResource(batches.next()) { output =>
      assert(projected != passThrough)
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
}
