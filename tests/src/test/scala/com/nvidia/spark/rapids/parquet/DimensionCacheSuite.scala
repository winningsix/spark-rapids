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

  test("loopback host normalization and PackedPages row-group stats pruning") {
    assert(DimensionCache.normalizeLoopbackHost("localhost") == "127.0.0.1")
    assert(DimensionCache.normalizeLoopbackHost("127.0.0.1") == "127.0.0.1")
    assert(DimensionCache.normalizeLoopbackHost("::1") == "127.0.0.1")
    assert(DimensionCache.normalizeLoopbackHost("0:0:0:0:0:0:0:1") == "127.0.0.1")
    assert(DimensionCache.normalizeLoopbackHost("10.0.0.5") == "10.0.0.5")

    import java.io.ByteArrayOutputStream
    import java.nio.{ByteBuffer, ByteOrder}
    import java.util.Arrays
    import org.apache.parquet.format.{ColumnChunk, ColumnMetaData, CompressionCodec, Encoding,
      FieldRepetitionType, FileMetaData, RowGroup, SchemaElement, Statistics => PqStats,
      Type, Util}
    import org.apache.spark.sql.sources.{GreaterThan, In, IsNotNull, LessThanOrEqual}
    import org.apache.spark.sql.types.{LongType, StringType}

    def le32(v: Int): Array[Byte] =
      ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()
    def le64(v: Long): Array[Byte] =
      ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array()

    val fields = Arrays.asList(
      new SchemaElement("schema").setNum_children(2),
      new SchemaElement("k").setType(Type.INT32).setRepetition_type(FieldRepetitionType.OPTIONAL),
      new SchemaElement("v").setType(Type.INT64).setRepetition_type(FieldRepetitionType.OPTIONAL))

    def makeRg(kLo: Int, kHi: Int, vNulls: Long, vLo: Long, vHi: Long): RowGroup = {
      val kStats = new PqStats().setNull_count(0L).setMin_value(le32(kLo)).setMax_value(le32(kHi))
      val kMeta = new ColumnMetaData(Type.INT32, Arrays.asList(Encoding.PLAIN),
        Arrays.asList("k"), CompressionCodec.SNAPPY, 2L, 8L, 8L, 4L).setStatistics(kStats)
      val vStats = new PqStats().setNull_count(vNulls)
      if (vNulls < 2L) {
        vStats.setMin_value(le64(vLo)).setMax_value(le64(vHi))
      }
      val vMeta = new ColumnMetaData(Type.INT64, Arrays.asList(Encoding.PLAIN),
        Arrays.asList("v"), CompressionCodec.SNAPPY, 2L, 16L, 16L, 12L).setStatistics(vStats)
      new RowGroup(Arrays.asList(
        new ColumnChunk(4L).setMeta_data(kMeta),
        new ColumnChunk(12L).setMeta_data(vMeta)), 24L, 2L)
    }

    val md = new FileMetaData(1, fields, 4L, Arrays.asList(
      makeRg(10, 20, 0L, 100L, 200L),
      makeRg(50, 60, 2L, 0L, 0L)))
    val out = new ByteArrayOutputStream()
    Util.writeFileMetaData(md, out)
    val footerBytes = out.toByteArray
    val schema = new StructType().add("k", IntegerType).add("v", LongType)
    val rgs = Array(0, 1)

    assert(PackedPages.pruneRowGroupsWithStats(
      footerBytes, rgs, schema, Array(LessThanOrEqual("k", 25)), isCaseSensitive = true)
      .exists(_.sameElements(Array(0))))
    assert(PackedPages.pruneRowGroupsWithStats(
      footerBytes, rgs, schema, Array(GreaterThan("k", 30)), isCaseSensitive = true)
      .exists(_.sameElements(Array(1))))
    assert(PackedPages.pruneRowGroupsWithStats(
      footerBytes, rgs, schema, Array(In("k", Array[Any](15, 55))), isCaseSensitive = true)
      .exists(_.sameElements(Array(0, 1))))
    assert(PackedPages.pruneRowGroupsWithStats(
      footerBytes, rgs, schema, Array(IsNotNull("v")), isCaseSensitive = true)
      .exists(_.sameElements(Array(0))))
    assert(PackedPages.pruneRowGroupsWithStats(
      footerBytes, rgs, new StructType().add("s", StringType),
      Array(EqualTo("s", "x")), isCaseSensitive = true).isEmpty)
  }

  test("projectedFooterFromFull reuses full footer across distinct projected schemas") {
    import java.util.{Arrays, Collections}
    import org.apache.hadoop.fs.Path
    import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath,
      CompressionCodecName, FileMetaData, ParquetMetadata}
    import org.apache.parquet.schema.{MessageType, MessageTypeParser, PrimitiveType, Types}
    import org.apache.spark.sql.types.{LongType, StringType}

    val tmp = Files.createTempFile("full-footer-cache", ".parquet")
    try {
      Files.write(tmp, Array[Byte](1, 2, 3, 4))
      val hPath = new Path(tmp.toUri)
      val fullSchema: MessageType = MessageTypeParser.parseMessageType(
        "message spark_schema { optional int32 a; optional int64 b; }")
      val blk = new BlockMetaData()
      blk.setRowCount(10L)
      val encs = new java.util.HashSet[org.apache.parquet.column.Encoding]()
      encs.add(org.apache.parquet.column.Encoding.PLAIN)
      blk.addColumn(ColumnChunkMetaData.get(
        ColumnPath.get("a"),
        Types.optional(PrimitiveType.PrimitiveTypeName.INT32).named("a"),
        CompressionCodecName.SNAPPY, null, encs, null, 4L, 4L, 10L, 40L, 40L))
      blk.addColumn(ColumnChunkMetaData.get(
        ColumnPath.get("b"),
        Types.optional(PrimitiveType.PrimitiveTypeName.INT64).named("b"),
        CompressionCodecName.SNAPPY, null, encs, null, 44L, 44L, 10L, 80L, 80L))
      val fullMeta = new ParquetMetadata(
        new FileMetaData(fullSchema, Collections.emptyMap[String, String](), "test"),
        Arrays.asList(blk))

      var fullReads = 0
      var fbReads = 0
      val (p1, c1) = DimensionCache.projectedFooterFromFull(
        hPath, new StructType().add("a", IntegerType),
        caseSensitive = true, returnNullStructIfAllFieldsMissing = false)({
        fullReads += 1
        fullMeta
      })({
        fbReads += 1
        fullMeta
      })
      assert(c1 && fullReads == 1 && fbReads == 0)
      assert(p1.getFileMetaData.getSchema.getFieldCount == 1)
      assert(p1.getBlocks.get(0).getColumns.size() == 1)

      val (p2, c2) = DimensionCache.projectedFooterFromFull(
        hPath, new StructType().add("b", LongType),
        caseSensitive = true, returnNullStructIfAllFieldsMissing = false)({
        fullReads += 1
        fullMeta
      })({
        fbReads += 1
        fullMeta
      })
      assert(c2 && fullReads == 1 && fbReads == 0)
      assert(p2.getFileMetaData.getSchema.getFieldName(0) == "b")

      val (_, c3) = DimensionCache.projectedFooterFromFull(
        hPath, new StructType().add("missing", StringType),
        caseSensitive = true, returnNullStructIfAllFieldsMissing = false)({
        fullReads += 1
        fullMeta
      })({
        fbReads += 1
        fullMeta
      })
      assert(!c3 && fullReads == 1 && fbReads == 1)
    } finally {
      DimensionCache.shutdown()
      Files.deleteIfExists(tmp)
    }
  }

  test("projectedFooterFromFull deduplicates concurrent full-footer parses") {
    import java.util.{Arrays, Collections}
    import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
    import java.util.concurrent.atomic.AtomicInteger
    import org.apache.hadoop.fs.Path
    import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath,
      CompressionCodecName, FileMetaData, ParquetMetadata}
    import org.apache.parquet.schema.{MessageType, MessageTypeParser, PrimitiveType, Types}
    import org.apache.spark.sql.types.LongType

    val tmp = Files.createTempFile("full-footer-singleflight", ".parquet")
    val pool = Executors.newFixedThreadPool(8)
    try {
      Files.write(tmp, Array[Byte](9, 8, 7, 6))
      val hPath = new Path(tmp.toUri)
      val fullSchema: MessageType = MessageTypeParser.parseMessageType(
        "message spark_schema { optional int32 a; optional int64 b; }")
      val blk = new BlockMetaData()
      blk.setRowCount(5L)
      val encs = new java.util.HashSet[org.apache.parquet.column.Encoding]()
      encs.add(org.apache.parquet.column.Encoding.PLAIN)
      blk.addColumn(ColumnChunkMetaData.get(
        ColumnPath.get("a"),
        Types.optional(PrimitiveType.PrimitiveTypeName.INT32).named("a"),
        CompressionCodecName.SNAPPY, null, encs, null, 4L, 4L, 5L, 20L, 20L))
      blk.addColumn(ColumnChunkMetaData.get(
        ColumnPath.get("b"),
        Types.optional(PrimitiveType.PrimitiveTypeName.INT64).named("b"),
        CompressionCodecName.SNAPPY, null, encs, null, 24L, 24L, 5L, 40L, 40L))
      val fullMeta = new ParquetMetadata(
        new FileMetaData(fullSchema, Collections.emptyMap[String, String](), "test"),
        Arrays.asList(blk))

      val fullReads = new AtomicInteger(0)
      val startGate = new CountDownLatch(1)
      val tasks = (0 until 8).map { i =>
        val schema = if (i % 2 == 0) {
          new StructType().add("a", IntegerType)
        } else {
          new StructType().add("b", LongType)
        }
        pool.submit(new java.util.concurrent.Callable[Boolean] {
          override def call(): Boolean = {
            startGate.await(5, TimeUnit.SECONDS)
            val (_, ok) = DimensionCache.projectedFooterFromFull(
              hPath, schema, caseSensitive = true, returnNullStructIfAllFieldsMissing = false)({
              fullReads.incrementAndGet()
              Thread.sleep(25L)
              fullMeta
            })(fullMeta)
            ok
          }
        })
      }
      startGate.countDown()
      assert(tasks.forall(_.get(10, TimeUnit.SECONDS)))
      assert(fullReads.get() == 1)
    } finally {
      pool.shutdownNow()
      DimensionCache.shutdown()
      Files.deleteIfExists(tmp)
    }
  }
}
