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

package com.nvidia.spark.rapids.parquet

import java.nio.file.Files
import java.nio.file.attribute.FileTime

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.{GpuColumnVector, NoopMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.PartitionReader
import org.apache.spark.sql.sources.{EqualTo, Filter}
import org.apache.spark.sql.types.{IntegerType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class DimensionCacheSuite extends AnyFunSuite {
  test("evict in access order and never retain oversized or duplicate entries") {
    var freed = List.empty[String]
    val cache = new DimensionLru[Int, String](2, 8L, s => freed = s :: freed)
    cache.put(1, 3)("a")
    cache.put(2, 3)("b")
    cache.put(2, 3)(fail("duplicate"))
    cache.put(3, 9)(fail("oversized"))
    assert(cache.get(1)(identity).contains("a"))
    cache.put(3, 4)("c")
    assert(freed == List("b"))
    cache.put(4, 8)("d")
    assert(freed == List("c", "a", "b"))
    cache.clear()
    assert(freed.head == "d")
  }

  test("publish complete single batches only and keep consumers alive across eviction") {
    val path = Files.createTempFile("dimension", ".parquet")
    try {
      Files.write(path, Array[Byte](1))
      val file = PartitionedFileUtilsShim.newPartitionedFile(
        InternalRow.empty, path.toUri.toString, 0, 1)
      val schema = new StructType().add("k", IntegerType)
      var reads = 0
      def reader(n: Int, predicates: Array[Filter] = Array.empty) =
        DimensionCache.reader(Array(file), schema, predicates, Map.empty, NoopMetric) {
          reads += 1
          new PartitionReader[ColumnarBatch] {
            private var left = n
            override def next(): Boolean = left > 0
            override def get(): ColumnarBatch = {
              left -= 1
              new ColumnarBatch(Array(GpuColumnVector.from(
                ColumnVector.fromInts(1, 2), IntegerType)), 2)
            }
            override def close(): Unit = ()
          }
        }
      withResource(reader(1)) { early =>
        assert(early.next())
        withResource(early.get())(_.numRows())
      }
      withResource(reader(2)) { multi =>
        while (multi.next()) withResource(multi.get())(_.numRows())
      }
      withResource(reader(1)) { complete =>
        assert(complete.next())
        withResource(complete.get())(_.numRows())
        assert(!complete.next())
      }
      assert(reads == 3)
      withResource(reader(1)) { hit =>
        assert(hit.next())
        withResource(hit.get()) { retained =>
          assert(reads == 3)
          withResource(reader(1, Array(EqualTo("k", 1))))(_ => assert(reads == 4))
          Files.setLastModifiedTime(path, FileTime.fromMillis(123456))
          withResource(reader(1))(_ => assert(reads == 5))
          DimensionCache.shutdown()
          withResource(retained.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
            host => assert(host.getInt(1) == 2)
          }
        }
      }
    } finally {
      DimensionCache.shutdown()
      Files.delete(path)
    }
  }
}
