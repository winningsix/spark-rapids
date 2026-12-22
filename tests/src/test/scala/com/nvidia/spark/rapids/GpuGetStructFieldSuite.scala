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

import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.Mockito.{mock, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{GenericInternalRow, NamedExpression}
import org.apache.spark.sql.execution.BaseSubqueryExec
import org.apache.spark.sql.rapids.{GpuGetStructField, GpuScalarSubquery}
import org.apache.spark.sql.types.{BinaryType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuGetStructFieldSuite extends AnyFunSuite {
  private val schema = new StructType().add("left", BinaryType).add("right", BinaryType)

  private def check(rows: Array[InternalRow], expected: Array[Byte]): Unit = {
    val plan = mock(classOf[BaseSubqueryExec])
    when(plan.schema).thenReturn(new StructType().add("payload", schema))
    when(plan.executeCollect()).thenReturn(rows)
    val subquery = GpuScalarSubquery(plan, NamedExpression.newExprId)
    subquery.updateResult()
    val field = GpuGetStructField(subquery, 1)
    withResource(new ColumnarBatch(Array.empty)) { batch =>
      withResource(field.columnarEvalAny(batch).asInstanceOf[GpuScalar]) { result =>
        assert(result.dataType == BinaryType)
        assert(result.isValid == (expected != null))
        assert(java.util.Arrays.equals(result.getValue.asInstanceOf[Array[Byte]], expected))
      }
    }
  }

  test("binary scalar subquery extraction reads only the requested field") {
    Seq(Array[Byte](0, -1, 127, -128), Array.emptyByteArray, null).foreach { bytes =>
      val row = new GenericInternalRow(Array[Any](Array[Byte](1), bytes)) {
        override protected def genericGet(ordinal: Int): Any = {
          assert(ordinal == 1)
          super.genericGet(ordinal)
        }
      }
      check(Array(InternalRow(row)), bytes)
    }
  }

  test("binary scalar subquery extraction preserves null structs and empty results") {
    check(Array(InternalRow(null)), null)
    check(Array.empty, null)
  }
}
