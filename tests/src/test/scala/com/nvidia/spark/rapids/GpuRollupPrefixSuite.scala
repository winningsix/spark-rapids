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

import ai.rapids.cudf.{ColumnVector, Scalar, Table}
import com.nvidia.spark.rapids.Arm.withResource
import java.math.BigInteger
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.{DataType, DecimalType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuRollupPrefixSuite extends AnyFunSuite {
  private def batch(values: BigInteger*): ColumnarBatch = {
    withResource(ColumnVector.fromStrings(null, null, null, null)) { key =>
      withResource(ColumnVector.fromInts(1, 1, 2, 2)) { detail =>
        withResource(ColumnVector.decimalFromBigInt(-2, values: _*)) { amount =>
          withResource(new Table(key, detail, amount)) { table =>
            GpuColumnVector.from(table, Array[DataType](StringType, IntegerType, DecimalType(20, 2)))
          }
        }
      }
    }
  }

  test("nested rollup preserves null keys, all-null groups and exact subtotals") {
    withResource(batch(BigInteger.TEN, BigInteger.ONE.negate(), null, null)) { cb =>
      withResource(GpuRollupPrefix.reduce(cb, 2).get) { base =>
        assert(base.numRows() == 2)
        assert(base.column(2).numNulls() == 1)
        withResource(GpuRollupPrefix.reduce(base, 1).get) { next =>
          assert(next.numRows() == 1)
          assert(next.column(0).numNulls() == 1)
          assert(next.column(1).numNulls() == 1)
          val amount = next.column(2).asInstanceOf[GpuColumnVector].getBase
          withResource(amount.getScalarElement(0)) { value =>
            assert(value.getBigDecimal == new java.math.BigDecimal("0.09"))
          }
        }
      }
    }
  }

  test("a subtotal wider than the input decimal keeps the original rows") {
    val max = BigInteger.TEN.pow(20).subtract(BigInteger.ONE)
    withResource(batch(max, BigInteger.ONE, null, null)) { cb =>
      assert(GpuRollupPrefix.reduce(cb, 2).isEmpty)
    }
  }

  private def detailBatch(rows: Int, distinct: Int): ColumnarBatch = {
    val types = Array[DataType](StringType, IntegerType, DecimalType(20, 2))
    val keys = withResource(Scalar.fromString("key"))(ColumnVector.fromScalar(_, rows))
    withResource(keys) { key =>
      val cents = withResource(Scalar.fromDecimal(-2, BigInteger.ONE)) { one =>
        ColumnVector.fromScalar(one, rows)
      }
      withResource(cents) { amount =>
        withResource(ColumnVector.fromInts(Array.tabulate(rows)(_ % distinct): _*)) { detail =>
          withResource(new Table(key, detail, amount))(GpuColumnVector.from(_, types))
        }
      }
    }
  }

  test("sparse detail keys keep duplicates for the next prefix, dense keys still reduce") {
    val rows = 1 << 18
    // A single duplicate cannot cross the threshold even if both rows are sampled.
    Seq(rows - 1, 16).foreach { distinct =>
      withResource(detailBatch(rows, distinct)) { cb =>
        withResource(GpuRollupPrefix.reduce(cb, 2)) { result =>
          if (distinct == 16) {
            assert(result.get.numRows() == distinct)
          } else {
            assert(result.isEmpty)
          }
          withResource(GpuRollupPrefix.reduce(result.getOrElse(cb), 1).get) { subtotal =>
            assert(subtotal.numRows() == 1)
            val sum = subtotal.column(2).asInstanceOf[GpuColumnVector].getBase
            withResource(sum.getScalarElement(0)) { value =>
              assert(value.getBigDecimal == java.math.BigDecimal.valueOf(rows, 2))
            }
          }
        }
      }
    }
  }
}
