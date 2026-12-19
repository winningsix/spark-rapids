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

import java.math.BigInteger

import ai.rapids.cudf.{ColumnVector, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{ExceptionWithRowIndex, NativeSubstraitExpr}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.parser.CatalystSqlParser
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.types._

class GpuSubstraitExpressionSuite extends AnyFunSuite {
  private def compile(input: Seq[DataType], roots: Expression*): NativeSubstraitExpr = {
    val attrs = input.zipWithIndex.map { case (t, i) => AttributeReference(s"c$i", t)() }
    val bytes = GpuSubstraitExpressionSerializer.serialize(roots.toList, attrs).get
    assert(NativeSubstraitExpr.checkSupported(bytes))
    NativeSubstraitExpr.compile(bytes)
  }

  private val int =
    GpuBoundReference(0, IntegerType, nullable = true)(NamedExpression.newExprId, "input")
  private val one = GpuLiteral(1, IntegerType)

  test("shared subexpression, legacy overflow and nonzero slice offset") {
    val add = GpuAdd(int, one, failOnError = false)()
    withResource(compile(Seq(IntegerType), add, GpuMultiply(add, add, false)())) { plan =>
      withResource(ColumnVector.fromBoxedInts(99, 2, null, Int.MaxValue)) { values =>
        withResource(values.splitAsViews(1)) { slices =>
          withResource(plan.execute(slices(1))) { result =>
            withResource(result.getColumn(0).copyToHost()) { out =>
              assert(out.getInt(0) == 3 && out.isNull(1) && out.getInt(2) == Int.MinValue)
            }
            withResource(result.getColumn(1).copyToHost()) { out =>
              assert(out.getInt(0) == 9 && out.isNull(1) && out.getInt(2) == 0)
            }
          }
        }
      }
    }
  }

  test("ANSI overflow reports the first row and TRY cast returns null") {
    val add = GpuAdd(int, one, failOnError = true)()
    withResource(ColumnVector.fromInts(0, Int.MaxValue, Int.MaxValue)) { values =>
      withResource(compile(Seq(IntegerType), add)) { plan =>
        val error = intercept[ExceptionWithRowIndex] {
          withResource(plan.execute(values))(_ => fail("expected overflow"))
        }
        assert(error.getRowIndex == 1)
      }
      val attempt = CatalystSqlParser.parseExpression("TRY_CAST(2147483648L AS INT)")
      attempt match {
        case c: Cast =>
          withResource(compile(Seq(IntegerType), attempt)) { plan =>
            withResource(plan.execute(values))(out => assert(out.getColumn(0).getNullCount == 3))
          }
          val first = AttributeReference("first", LongType)()
          val second = AttributeReference("second", LongType)()
          val input = BoundReference(0, LongType, nullable = true)
          val bound = c.withNewChildren(Seq(input))
          val bridge = GpuCpuBridgeExpression(Seq(second), bound, IntegerType, true)
          val bytes = GpuSubstraitExpressionSerializer.serialize(
            Seq(bridge), Seq(first, second)).get
          withResource(NativeSubstraitExpr.compile(bytes)) { plan =>
            withResource(ColumnVector.fromLongs(0, 0)) { left =>
              withResource(ColumnVector.fromLongs(42, Long.MaxValue)) { right =>
                withResource(plan.execute(left, right)) { result =>
                  withResource(result.getColumn(0).copyToHost()) { out =>
                    assert(out.getInt(0) == 42 && out.isNull(1))
                  }
                }
              }
            }
          }
        case other =>
          // Spark 3.3 has a separate TryCast node. Keep it on the original path.
          val input = Seq(AttributeReference("x", IntegerType)())
          assert(GpuSubstraitExpressionSerializer.serialize(Seq(other), input).isEmpty)
      }
    }
  }

  test("IF and CASE guard division by zero in ANSI mode") {
    val a = GpuBoundReference(0, DoubleType, nullable = true)(NamedExpression.newExprId, "input")
    val b = GpuBoundReference(1, DoubleType, nullable = true)(NamedExpression.newExprId, "input")
    val zero = GpuLiteral(0.0, DoubleType)
    val cond = GpuNot(GpuEqualTo(b, zero))
    val div = GpuDivide(a, b, failOnError = true)()
    withResource(compile(Seq(DoubleType, DoubleType), GpuIf(cond, div, zero),
        GpuCaseWhen(Seq(cond -> div), Some(zero)))) { plan =>
      withResource(ColumnVector.fromDoubles(10, 10, 10)) { x =>
        withResource(ColumnVector.fromBoxedDoubles(0.0, null, 4.0)) { y =>
          withResource(plan.execute(x, y)) { result =>
            (0 to 1).foreach { i =>
              withResource(result.getColumn(i).copyToHost()) { out =>
                assert(out.getDouble(0) == 0 && out.getDouble(1) == 0 && out.getDouble(2) == 2.5)
              }
            }
          }
        }
      }
    }
  }

  test("IN with null, conjunction and filter compaction") {
    val cond = GpuAnd(GpuInSet(int, Seq(1, null, 3)), GpuGreaterThan(int, one))
    withResource(compile(Seq(IntegerType), cond)) { plan =>
      withResource(ColumnVector.fromBoxedInts(1, null, 2, 3)) { v =>
        withResource(plan.execute(v)) { result =>
          withResource(result.getColumn(0).copyToHost()) { out =>
            assert(!out.getBoolean(0) && out.isNull(1) && out.isNull(2) && out.getBoolean(3))
          }
        }
        withResource(plan.filter(v)) { result =>
          assert(result.getRowCount == 1)
          withResource(result.getColumn(0).copyToHost())(out => assert(out.getInt(0) == 3))
        }
      }
    }
  }

  test("filter a conjunction of null checks using input validity masks") {
    val second = GpuBoundReference(1, IntegerType, nullable = true)(
      NamedExpression.newExprId, "second")
    val pred = GpuAnd(GpuIsNotNull(int), GpuIsNotNull(second))
    withResource(compile(Seq(IntegerType, IntegerType), pred)) { plan =>
      withResource(ColumnVector.fromBoxedInts(1, null, 3, 4)) { x =>
        withResource(ColumnVector.fromBoxedInts(null, 2, 3, 4)) { y =>
          withResource(plan.filter(x, y)) { result =>
            assert(result.getRowCount == 2)
            withResource(result.getColumn(0).copyToHost()) { out =>
              assert(out.getInt(0) == 3 && out.getInt(1) == 4)
            }
          }
        }
      }
    }
  }

  test("single nullable join key compacts sliced payloads across mask words") {
    val second = GpuBoundReference(1, LongType, nullable = false)(
      NamedExpression.newExprId, "second")
    val pred = GpuAnd(GpuIsNotNull(int), GpuIsNotNull(second))
    val indices = 0 until 549
    val keys = indices.map(i => if (i % 7 == 0) null else Int.box(i))
    val values = indices.map(i => if (i % 3 == 0) null else Long.box(i.toLong << 34))
    def verify(result: Table, expected: Seq[Int]): Unit = {
      assert(result.getRowCount == expected.size)
      assert(result.getColumn(0).getNullCount == 0)
      assert(result.getColumn(2).getNullCount == expected.count(i => values(i) == null))
      withResource(result.getColumn(0).copyToHost()) { out =>
        expected.indices.foreach(i => assert(out.getInt(i) == expected(i)))
      }
      withResource(result.getColumn(1).copyToHost()) { out =>
        expected.indices.foreach(i => assert(out.getLong(i) == expected(i)))
      }
      withResource(result.getColumn(2).copyToHost()) { out =>
        expected.indices.foreach { i =>
          val x = values(expected(i))
          if (x == null) assert(out.isNull(i)) else assert(out.getLong(i) == x)
        }
      }
    }

    val input = new Table.TestBuilder().column(keys: _*)
      .column(indices.map(i => Long.box(i)): _*).column(values: _*)
    withResource(compile(Seq(IntegerType, LongType, LongType), pred)) { plan =>
      withResource(input.build()) { table =>
        // Exercise both the unaligned cuDF fallback and the word-aligned scan.
        for (offset <- Seq(1, 32)) {
          val expected = indices.drop(offset).filter(i => keys(i) != null)
          withResource(table.getColumn(0).splitAsViews(offset)) { k =>
            withResource(table.getColumn(1).splitAsViews(offset)) { d =>
              withResource(table.getColumn(2).splitAsViews(offset)) { v =>
                withResource(plan.filter(k(1), d(1), v(1)))(verify(_, expected))
                // Without a nullable payload there is no null count to publish.
                withResource(plan.filter(k(1), d(1), d(1))) { result =>
                  assert(result.getRowCount == expected.size)
                  assert(result.getColumn(2).getNullCount == 0)
                }
              }
            }
          }
        }
      }
    }
  }

  test("Decimal128 keeps scale and precision above 64 bits") {
    val decimal = DecimalType(38, 2)
    val value = GpuBoundReference(0, decimal, nullable = false)(NamedExpression.newExprId, "input")
    val large = BigInteger.TEN.pow(30)
    withResource(compile(Seq(decimal), GpuAdd(value, value, failOnError = true)())) { plan =>
      withResource(ColumnVector.decimalFromBigInt(-2, large)) { data =>
        withResource(plan.execute(data)) { result =>
          withResource(result.getColumn(0).copyToHost()) { out =>
            assert(out.getBigDecimal(0) == new java.math.BigDecimal(large.add(large), 2))
          }
        }
      }
    }
  }

  test("multiple JSON paths, string operations and coalesce share a projection") {
    val s = GpuBoundReference(0, StringType, nullable = true)(NamedExpression.newExprId, "input")
    val other =
      GpuBoundReference(1, StringType, nullable = true)(NamedExpression.newExprId, "input")
    def path(name: String): Expression =
      GpuGetJsonObject(s, GpuLiteral.create(name, StringType))(None, 0)
    withResource(compile(Seq(StringType, StringType), path("$.a"), path("$.b"),
        GpuReverse(other), GpuCoalesce(Seq(s, other)))) { plan =>
      withResource(ColumnVector.fromStrings("""{"a":1,"b":"two"}""", null)) { json =>
        withResource(ColumnVector.fromStrings("abc", "fallback")) { text =>
          withResource(plan.execute(json, text)) { result =>
            Seq("1", "two", "cba", "fallback").zipWithIndex.foreach { case (expected, i) =>
              withResource(result.getColumn(i).copyToHost()) { out =>
                assert(out.getJavaString(if (i == 3) 1 else 0) == expected)
              }
            }
          }
        }
      }
    }
  }

  test("Catalyst timestamp uses the session timezone for the local date") {
    val ts = BoundReference(0, TimestampType, nullable = false)
    val date = Cast(ts, DateType, Some("America/Los_Angeles"))
    withResource(compile(Seq(TimestampType), date)) { plan =>
      withResource(ColumnVector.timestampMicroSecondsFromLongs(0L)) { input =>
        withResource(plan.execute(input)) { result =>
          withResource(result.getColumn(0).copyToHost())(out => assert(out.getInt(0) == -1))
        }
      }
    }
  }

  test("date and same-scale decimal comparisons accept signed literals") {
    val d = BoundReference(0, DateType, nullable = false)
    val x = BoundReference(1, DecimalType(15, 2), nullable = false)
    val limit = Literal(Decimal("-0.25"), DecimalType(4, 2))
    val pred = And(LessThan(d, Literal(0, DateType)), GreaterThan(x, limit))
    withResource(compile(Seq(d.dataType, x.dataType), pred)) { plan =>
      withResource(ColumnVector.timestampDaysFromBoxedInts(-1, -1, 1)) { dates =>
        withResource(ColumnVector.decimalFromLongs(-2, -30, -20, -10)) { amounts =>
          withResource(plan.execute(dates, amounts)) { result =>
            withResource(result.getColumn(0).copyToHost()) { out =>
              assert(!out.getBoolean(0) && out.getBoolean(1) && !out.getBoolean(2))
            }
          }
        }
      }
    }
  }

  test("a decisive left operand suppresses an ANSI error on the right") {
    val overflow = GpuGreaterThan(GpuAdd(int, one, failOnError = true)(), one)
    val pred = GpuOr(GpuGreaterThan(int, one), overflow)
    withResource(compile(Seq(IntegerType), pred)) { plan =>
      withResource(ColumnVector.fromInts(Int.MaxValue, 0)) { input =>
        withResource(plan.execute(input)) { result =>
          withResource(result.getColumn(0).copyToHost()) { out =>
            assert(out.getBoolean(0) && !out.getBoolean(1))
          }
        }
      }
    }
  }

  test("unsupported nodes and oversized input schemas decline the entire operator") {
    val attr = AttributeReference("x", IntegerType)()
    assert(GpuSubstraitExpressionSerializer.serialize(Seq(int, Rand(1L)), Seq(attr)).isEmpty)
    assert(GpuSubstraitExpressionSerializer.serialize(Seq(int), Seq.fill(9)(attr)).isEmpty)
  }
}
