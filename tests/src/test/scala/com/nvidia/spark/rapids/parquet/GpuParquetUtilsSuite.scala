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

import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets
import java.util.Collections

import scala.collection.JavaConverters._
import scala.collection.mutable.{ArrayBuffer, LinkedHashMap}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{DataBlockBase, GpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.ParquetFooter
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import com.nvidia.spark.rapids.shims.parquet.GpuParquetUtilsShims
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.bytes.BytesUtils
import org.apache.parquet.column.Encoding
import org.apache.parquet.column.statistics.Statistics
import org.apache.parquet.hadoop.ParquetInputFormat
import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, CompressionCodecName, FileMetaData}
import org.apache.parquet.schema.{MessageTypeParser, PrimitiveType}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.parquet.schema.Type.Repetition
import org.mockito.Mockito.{mock, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.sources.{And, EqualTo, Filter, GreaterThan, IsNull, LessThan, Or}
import org.apache.spark.sql.types.{IntegerType, MetadataBuilder, StructField, StructType}

class GpuParquetUtilsSuite extends AnyFunSuite {
  test("share the Hadoop configuration only for read-only footer filtering") {
    val conf = new Configuration(false)
    val ranges = Array[Filter](Or(IsNull("id"), And(GreaterThan("id", 4), LessThan("id", 9))))
    assert(GpuParquetFileFilterHandler.filterConf(conf, Array.empty) eq conf)
    assert(GpuParquetFileFilterHandler.filterConf(conf, ranges) eq conf)

    val mixed = Array[Filter](And(ranges.head, EqualTo("other", 2)))
    val worker = GpuParquetFileFilterHandler.filterConf(conf, mixed)
    assert(worker ne conf)
    assert(worker ne GpuParquetFileFilterHandler.filterConf(conf, mixed))

    conf.setBoolean(ParquetInputFormat.STATS_FILTERING_ENABLED, false)
    assert(GpuParquetFileFilterHandler.filterConf(conf, ranges) ne conf)
    assert(GpuParquetFileFilterHandler.filterConf(conf, Array.empty) eq conf)

    GpuParquetFileFilterHandler.PARQUET_ENCRYPTION_CONFS.foreach { key =>
      val encrypted = new Configuration(false)
      encrypted.set(key, "test")
      val copy = GpuParquetFileFilterHandler.filterConf(encrypted, Array.empty)
      copy.unset(key)
      assert(encrypted.get(key) == "test")
    }
  }

  test("share equality filter configuration when only statistics filtering is enabled") {
    val filters = Array[Filter](EqualTo("id", 42))
    for (dictionary <- Seq(true, false); bloom <- Seq(true, false)) {
      val conf = new Configuration(false)
      conf.setBoolean(ParquetInputFormat.DICTIONARY_FILTERING_ENABLED, dictionary)
      conf.setBoolean(ParquetInputFormat.BLOOM_FILTERING_ENABLED, bloom)
      val worker = GpuParquetFileFilterHandler.filterConf(conf, filters)
      assert((worker eq conf) == (!dictionary && !bloom))
      conf.setBoolean(ParquetInputFormat.STATS_FILTERING_ENABLED, false)
      assert(GpuParquetFileFilterHandler.filterConf(conf, filters) ne conf)
    }
  }

  test("share equality filter configuration for small local files with stats enabled") {
    val conf = new Configuration(false)
    val filters = Array[Filter](EqualTo("id", 42))
    val limit = 1024L * 1024
    def split(path: String, size: Long) =
      PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, path, 0, 16)
        .copy(fileSize = size)

    val local = split("file:///small", limit)
    val small = Array(local, split("file:///other", 128))
    assert(GpuParquetFileFilterHandler.filterConf(conf, filters, small) eq conf)
    Seq(split("file:///large", limit + 1), split("file:///unknown", -1),
        split("file:///empty", 0), split("hdfs://host/path", 128)).foreach { other =>
      assert(GpuParquetFileFilterHandler.filterConf(conf, filters, Array(local, other)) ne conf)
    }
    conf.setBoolean(ParquetInputFormat.STATS_FILTERING_ENABLED, false)
    assert(GpuParquetFileFilterHandler.filterConf(conf, filters, small) ne conf)
  }

  private class ScanReader(override val compressCfg: CpuCompressionConfig)
      extends ParquetPartitionReaderBase {
    override def fileIO: RapidsFileIO = throw new UnsupportedOperationException
    override def conf: Configuration = new Configuration(false)
    override def execMetrics: Map[String, GpuMetric] = Map.empty
    override def isSchemaCaseSensitive: Boolean = true

    def relocate(blocks: Seq[BlockMetaData], start: Long): Seq[BlockMetaData] =
      computeBlockMetaData(blocks, start)
  }

  private val ScanMetadata = new ScanReader(CpuCompressionConfig.disabled())

  private def column(name: String, data: Long, dictionary: Long,
      bytes: Long): ColumnChunkMetaData = {
    val primitive = new PrimitiveType(Repetition.REQUIRED, PrimitiveTypeName.INT64, name)
    val encoding = if (dictionary > 0) Encoding.RLE_DICTIONARY else Encoding.PLAIN
    ColumnChunkMetaData.get(ColumnPath.get(name), primitive, CompressionCodecName.UNCOMPRESSED,
      null, Collections.singleton(encoding), Statistics.createStats(primitive),
      data, dictionary, 7L, bytes, bytes * 2)
  }

  private def block(columns: ColumnChunkMetaData*): BlockMetaData = {
    val result = new BlockMetaData
    result.setRowCount(7L)
    columns.foreach(result.addColumn)
    result.setTotalByteSize(columns.map(_.getTotalUncompressedSize).sum)
    result
  }

  test("coalesced footer matches worker offsets and excludes skipped or rewritten files") {
    val schema = ParquetSchemaWrapper(MessageTypeParser.parseMessageType(
      "message root { required int64 a; }"))
    val first = block(column("a", 120L, 100L, 80L))
    val second = block(column("a", 20L, 0L, 40L))
    def file(b: BlockMetaData): ArrayBuffer[DataBlockBase] =
      ArrayBuffer(ParquetDataBlock(b, ScanMetadata.compressCfg))
    val files = LinkedHashMap(new Path("z") -> file(first), new Path("a") -> file(second))
    val batch = ScanMetadata.prepareCoalescedFooter(files, schema)
      .asInstanceOf[EncodedParquetBatch]
    val expected = new ByteArrayOutputStream()
    val metadata = new FileMetaData(schema.schema, Collections.emptyMap[String, String](),
      ParquetPartitionReader.PARQUET_CREATOR)
    val copied = ScanMetadata.relocate(Seq(first), 4L) ++ ScanMetadata.relocate(Seq(second), 84L)
    GpuParquetUtils.writeFooter(expected, metadata, copied)
    val end = 124L
    assert(batch.footerFor(end, 2).get.toByteArray.sameElements(expected.toByteArray))
    assert(batch.outputSize == end + expected.size() + 8)
    assert(batch.footerFor(end, 1).isEmpty)
    // If the first file is skipped, the second still starts after its reserved space.
    val remaining = batch.blocksFor(new Path("a"), 84L).get
    assert(remaining.size == 1)
    assert(remaining.head.getColumns.get(0).getStartingPos == 84L)
    assert(batch.blocksFor(new Path("a"), 4L).isEmpty)
    assert(batch.blocksFor(new Path("missing"), 84L).isEmpty)
    val dict = batch.blocksFor(new Path("z"), 4L).get.head.getColumns.get(0)
    assert(dict.getDictionaryPageOffset == 4L)
    assert(first.getColumns.get(0).getStartingPos == 100L)
    assert(batch.footerFor(end + 1, 2).isEmpty)

    val compressed = mock(classOf[ColumnChunkMetaData])
    when(compressed.getCodec).thenReturn(CompressionCodecName.SNAPPY)
    val cpu = new ScanReader(CpuCompressionConfig(true, false, false))
    files(new Path("a")) = file(block(compressed))
    assert(!cpu.prepareCoalescedFooter(files, schema).isInstanceOf[EncodedParquetBatch])
  }

  test("coalesced offsets span multiple chunks, row groups and large files") {
    val schema = ParquetSchemaWrapper(MessageTypeParser.parseMessageType(
      "message root { required int64 a; required int64 b; }"))
    val large = 1L << 30
    val first = block(column("a", 20L, 0L, large), column("b", large + 40L, large + 20L, 80L))
    val next = block(column("a", 200L, 0L, 30L), column("b", 260L, 240L, 60L))
    def file(groups: BlockMetaData*): ArrayBuffer[DataBlockBase] =
      ArrayBuffer(groups.map(b => ParquetDataBlock(b, ScanMetadata.compressCfg)): _*)
    val files = LinkedHashMap(new Path("z") -> file(first, first), new Path("a") -> file(next))
    val batch = ScanMetadata.prepareCoalescedFooter(files, schema)
      .asInstanceOf[EncodedParquetBatch]
    val start = 4L + 2 * (large + 80L)
    val end = start + 90L
    assert(batch.blocksFor(new Path("z"), 4L).get.last.getColumns.get(1)
      .getDictionaryPageOffset == start - 80L)
    assert(batch.blocksFor(new Path("a"), start).get.head.getColumns.get(1)
      .getStartingPos == start + 30L)
    assert(batch.footerFor(end, 3).isDefined)
    assert(ParquetPartitionReader.computeOutputSize(Seq(first, first, next),
      ScanMetadata.compressCfg) == end - 4L)
    assert(ScanMetadata.relocate(Seq(block(), next), 17L).last.getStartingPos == 17L)
    intercept[ArithmeticException] {
      ScanMetadata.relocate(Seq(next), Long.MaxValue - 50L)
    }
  }

  test("output sizing retains per-codec bounds on the CPU decompression path") {
    val codecs = Seq(CompressionCodecName.SNAPPY, CompressionCodecName.LZ4,
      CompressionCodecName.ZSTD)
    val columns = codecs.map { codec =>
      val c = mock(classOf[ColumnChunkMetaData])
      when(c.getCodec).thenReturn(codec)
      when(c.getTotalSize).thenReturn(100L)
      when(c.getTotalUncompressedSize).thenReturn(200L)
      c
    }
    val cfg = CpuCompressionConfig(true, false, true)
    // Snappy allows one header adjustment, LZ4 reserves the entire encoded size.
    assert(ParquetPartitionReader.computeOutputSize(block(columns: _*), cfg) ==
      (200L + 8L) + (200L + 100L) + 100L)
    assert(ParquetPartitionReader.computeOutputSize(block(), cfg) == 0L)
  }

  test("coalesced footer writes every segment in order on repeated copies") {
    val name = "long_column_name_" * 12
    val schema = ParquetSchemaWrapper(MessageTypeParser.parseMessageType(
      s"message root { required int64 $name; }"))
    val blocks = (0 until 128).map(i => block(column(name, 4L + i * 40L, 0L, 40L)))
    val data = ArrayBuffer.empty[DataBlockBase]
    blocks.foreach(b => data += ParquetDataBlock(b, ScanMetadata.compressCfg))
    val batch = ScanMetadata.prepareCoalescedFooter(LinkedHashMap(new Path("a") -> data), schema)
      .asInstanceOf[EncodedParquetBatch]
    val expected = new ByteArrayOutputStream()
    val metadata = new FileMetaData(schema.schema, Collections.emptyMap[String, String](),
      ParquetPartitionReader.PARQUET_CREATOR)
    GpuParquetUtils.writeFooter(expected, metadata, ScanMetadata.relocate(blocks, 4L))
    val end = 4L + blocks.size * 40L
    assert(batch.outputSize == end + expected.size() + 8)
    val footer = batch.footerFor(end, blocks.size).get
    for (_ <- 1 to 2) {
      val copy = new ByteArrayOutputStream()
      footer.writeTo(copy)
      assert(copy.toByteArray.sameElements(expected.toByteArray))
    }
  }

  test("only the temporary scan footer omits column statistics after pruning") {
    val schema = MessageTypeParser.parseMessageType("message root { required int64 a; }")
    val input = block(column("a", 120L, 100L, 80L))
    val stats = input.getColumns.get(0).getStatistics
    stats.updateStats(42L)
    def encode(b: BlockMetaData): org.apache.parquet.format.ColumnMetaData = {
      val out = new ByteArrayOutputStream()
      val metadata = new FileMetaData(schema, Collections.emptyMap[String, String](), "test")
      GpuParquetUtils.writeFooter(out, metadata, Seq(b))
      org.apache.parquet.format.Util.readFileMetaData(
        new java.io.ByteArrayInputStream(out.toByteArray))
        .getRow_groups.get(0).getColumns.get(0).getMeta_data
    }
    val scan = encode(ScanMetadata.relocate(Seq(input), 4L).head)
    val cache = encode(GpuParquetUtils.relocateBlock(input, 4L))
    assert(!scan.isSetStatistics)
    assert(cache.isSetStatistics)
    assert(!stats.isEmpty)
    cache.unsetStatistics()
    assert(scan == cache)
  }

  test("unfiltered footer reads keep all row groups and independent statistics") {
    val schema = MessageTypeParser.parseMessageType("message root { required int64 a; }")
    val metadata = new FileMetaData(schema, Collections.emptyMap[String, String](), "test")
    val blocks = Seq(4L, 44L).map { pos =>
      val b = block(column("a", pos, 0L, 40L))
      b.getColumns.get(0).getStatistics.updateStats(pos)
      b
    }
    val out = new ByteArrayOutputStream()
    val magic = "PAR1".getBytes(StandardCharsets.US_ASCII)
    out.write(magic)
    out.write(new Array[Byte](80))
    val start = out.size()
    GpuParquetUtils.writeFooter(out, metadata, blocks)
    BytesUtils.writeIntLittleEndian(out, out.size() - start)
    out.write(magic)
    val file = ParquetCachedBatchFiles.inputFile(ParquetCachedBatchFiles.fromBytes(out.toByteArray))
    val first = GpuParquetUtilsShims.readUnfilteredFooter(file)
    first.getBlocks.get(0).setRowCount(0L)
    val next = GpuParquetUtilsShims.readUnfilteredFooter(file).getBlocks.asScala
    assert(next.map(_.getRowCount) == blocks.map(_.getRowCount))
    assert(next.map(_.getColumns.get(0).getStatistics.genericGetMin) == Seq(4L, 44L))
  }

  test("native whole-file and split reads preserve file-global row indices") {
    val schema = MessageTypeParser.parseMessageType("message root { required int64 a; }")
    val metadata = new FileMetaData(schema, Collections.emptyMap[String, String](), "test")
    val bytes = new ByteArrayOutputStream()
    val blocks = Seq(4L, 44L).map(pos => block(column("a", pos, 0L, 40L)))
    GpuParquetUtils.writeFooter(bytes, metadata, blocks)
    val size = 84L + bytes.size() + 8L
    val readSchema = ParquetFooter.StructElement.builder()
      .addChild("a", new ParquetFooter.ValueElement()).build()
    withResource(HostMemoryBuffer.allocate(bytes.size())) { buffer =>
      buffer.setBytes(0, bytes.toByteArray, 0, bytes.size())
      def check(start: Long, length: Long, listed: Long, offsets: Seq[Long]): Unit = {
        val file = PartitionedFileUtilsShim.newPartitionedFile(
          InternalRow.empty, "file:///values", start, length).copy(fileSize = listed)
        val len = GpuParquetFileFilterHandler.nativeSplitLength(file)
        assert(len == (if (start == 0 && length == size && listed == size) -1L else length))
        withResource(ParquetFooter.readAndFilter(buffer, start, len, readSchema, false)) { f =>
          assert(f.getRowIndexOffsets.toSeq == offsets)
          assert(f.getNumRows == offsets.size * 7L)
        }
      }
      check(0L, size, size, Seq(0L, 7L))
      check(0L, size, -1L, Seq(0L, 7L))
      check(0L, 44L, size, Seq(0L))
      check(44L, size - 44L, size, Seq(7L))
      check(84L, size - 84L, size, Seq.empty)
      check(0L, 0L, 0L, Seq.empty)
    }
  }

  test("native footer frames preserve row group statistics and column offsets") {
    val schema = MessageTypeParser.parseMessageType("message root { required int64 a; }")
    val metadata = new FileMetaData(schema, Collections.singletonMap("key", "value"), "test")
    val first = block(column("a", 500L, 0L, 40L))
    val second = block(column("a", 600L, 0L, 80L))
    first.getColumns.get(0).getStatistics.updateStats(42L)
    second.getColumns.get(0).getStatistics.updateStats(99L)
    val framed = new ByteArrayOutputStream()
    val magic = "PAR1".getBytes(StandardCharsets.US_ASCII)
    framed.write(magic)
    GpuParquetUtils.writeFooter(framed, metadata, Seq(first, second))
    BytesUtils.writeIntLittleEndian(framed, framed.size() - magic.length)
    framed.write(magic)

    withResource(HostMemoryBuffer.allocate(framed.size())) { buffer =>
      buffer.setBytes(0, framed.toByteArray, 0, framed.size())
      val footer = GpuParquetUtilsShims.readFilteredFooter(new HMBInputFile(buffer))
      assert(footer.getFileMetaData.getKeyValueMetaData.get("key") == "value")
      val columns = footer.getBlocks.asScala.map(_.getColumns.get(0))
      assert(columns.map(_.getStartingPos) == Seq(500L, 600L))
      assert(columns.map(_.getStatistics.genericGetMin) == Seq(42L, 99L))
    }
  }

  test("scan relocation preserves column chunk starts across blocks and footer round trips") {
    val dictionary = column("dictionary", 120L, 100L, 80L)
    val plain = column("plain", 500L, 0L, 40L)
    val other = column("other", 950L, 900L, 100L)
    val originals = Seq(block(dictionary, plain), block(other))
    val relocated = ScanMetadata.relocate(originals, 64L)
    val first = relocated.head.getColumns.asScala
    assert(first(0).getDictionaryPageOffset == 64L)
    assert(first(0).getFirstDataPageOffset == 64L)
    assert(first(0).getStartingPos == 64L)
    assert(first(1).getFirstDataPageOffset == 144L)
    assert(!first(1).hasDictionaryPage)
    val second = relocated(1).getColumns.get(0)
    assert(second.getDictionaryPageOffset == 184L)
    assert(second.getFirstDataPageOffset == 184L)
    assert(relocated.map(_.getRowCount) == originals.map(_.getRowCount))
    assert(dictionary.getFirstDataPageOffset == 120L)
    assert(dictionary.getDictionaryPageOffset == 100L)
    assert(plain.getFirstDataPageOffset == 500L)
    assert(other.getDictionaryPageOffset == 900L)

    // Older files have dictionary offsets without page encoding statistics.
    assert(first.forall(_.getEncodingStats == null))
    val schema = MessageTypeParser.parseMessageType(
      "message test { required int64 dictionary; required int64 plain; }")
    val output = new ByteArrayOutputStream()
    GpuParquetUtils.writeFooter(output,
      new FileMetaData(schema, Collections.emptyMap[String, String](), "test"),
      Seq(relocated.head))
    val magic = "PAR1".getBytes(StandardCharsets.US_ASCII)
    val framed = new ByteArrayOutputStream()
    framed.write(magic)
    val dataEnd = first.last.getStartingPos + first.last.getTotalSize
    framed.write(new Array[Byte](dataEnd.toInt - magic.length))
    framed.write(output.toByteArray)
    BytesUtils.writeIntLittleEndian(framed, output.size())
    framed.write(magic)
    val reread = ParquetCachedBatchFiles.readFooter(
      ParquetCachedBatchFiles.fromBytes(framed.toByteArray)).getBlocks.get(0).getColumns.asScala
    // Parquet's converter may omit dictionary offsets without encoding stats. Both scan and
    // cache copies must still start at the dictionary page, not at the first data page.
    assert(reread(0).getStartingPos == 64L)
    assert(reread(1).getStartingPos == 144L)

    // The scan adjusts block metadata after each native read. Reusing options must
    // leave the next read independent, even when it reads the same footer bytes.
    withResource(HostMemoryBuffer.allocate(framed.size())) { buffer =>
      buffer.setBytes(0, framed.toByteArray, 0, framed.size())
      val file = new HMBInputFile(buffer)
      val firstRead = GpuParquetUtilsShims.readFilteredFooter(file)
      firstRead.getBlocks.get(0).setRowCount(0L)
      val nextRead = GpuParquetUtilsShims.readFilteredFooter(file)
      assert(nextRead.getFileMetaData.getSchema == schema)
      assert(nextRead.getBlocks.size() == 1)
      assert(nextRead.getBlocks.get(0).getRowCount == relocated.head.getRowCount)
      assert(nextRead.getBlocks.get(0).getColumns.get(1).getStartingPos == 144L)
    }
  }

  @scala.annotation.nowarn("msg=method getPath in class ColumnChunkMetaData is deprecated")
  private def column(path: String*): ColumnChunkMetaData = {
    val result = mock(classOf[ColumnChunkMetaData])
    when(result.getPath).thenReturn(ColumnPath.get(path: _*))
    when(result.getTotalUncompressedSize).thenReturn(32L)
    result
  }

  test("scan clipping reuses projected blocks and corrects their byte counts") {
    val schema = MessageTypeParser.parseMessageType("message root { required int64 a; }")
    val first = column("a", 100L, 0L, 40L)
    val second = column("b", 180L, 0L, 20L)
    val projected = block(first)
    val full = block(first, second)
    val stale = block(first)
    stale.setTotalByteSize(full.getTotalByteSize)
    def clip(groups: BlockMetaData*): Seq[BlockMetaData] =
      GpuParquetUtils.clipScanBlocksInPlace(schema, groups.asJava)

    assert(clip(projected).head eq projected)
    assert(clip(block(second)).head.getColumns.isEmpty)
    clip(projected, full, stale).foreach { result =>
      assert(result.getColumns.asScala.toSeq == Seq(first))
      assert(result.getTotalByteSize == first.getTotalUncompressedSize)
    }
    assert(clip(stale).head.getTotalByteSize == first.getTotalUncompressedSize)
    assert(full.getColumns.size == 2)
    assert(clip(stale).head eq stale)
  }

  for ((schema, selected) <- Seq(
        ("optional int32 a.b;", Seq(1)),
        ("optional group a { optional int32 b; }", Seq(0)),
        ("optional group a.b { optional int32 c; }", Seq(2)),
        ("optional group a { optional int32 b.c; }", Seq(3)))) {
    test(s"clip dotted path components: $schema") {
      val columns = Seq(column("a", "b"), column("a.b"),
        column("a.b", "c"), column("a", "b.c"), column("unrelated"))
      val block = new BlockMetaData()
      block.setRowCount(13L)
      columns.foreach(block.addColumn)
      val readSchema = MessageTypeParser.parseMessageType(s"message root { $schema }")
      val clipped = GpuParquetUtils.clipBlocksToSchema(
        readSchema, Collections.singletonList(block))
      assert(clipped.length == 1)
      assert(clipped.head.getRowCount == 13L)
      assert(clipped.head.getColumns.asScala.toSeq == selected.map(columns))
      assert(clipped.head.getTotalByteSize == 32L)
      assert(block.getColumns.asScala.toSeq == columns)
    }
  }

  for (nested <- Seq(false, true)) {
    test(s"field-ID clipping excludes case-distinct physical siblings: nested=$nested") {
      val id = new MetadataBuilder().putLong("parquet.field.id", 1).build()
      val fields = "optional int32 A = 5; optional int32 a = 1;"
      val physicalFields = if (nested) s"optional group s { $fields }" else fields
      val fileSchema = MessageTypeParser.parseMessageType(s"message root { $physicalFields }")
      val requested = StructType(Seq(StructField("x", IntegerType, metadata = id)))
      val readSchema = if (nested) StructType(Seq(StructField("s", requested))) else requested
      val clippedSchema = ParquetSchemaUtils.clipParquetSchema(
        fileSchema, readSchema, caseSensitive = false, useFieldId = true)
      val columns = fileSchema.getPaths.asScala.map(path => column(path: _*)).toSeq
      val block = new BlockMetaData()
      block.setRowCount(2L)
      columns.foreach(block.addColumn)
      val clipped = GpuParquetUtils.clipBlocksToSchema(
        clippedSchema, Collections.singletonList(block))
      assert(clipped.head.getColumns.asScala.toSeq == Seq(columns(1)))
      assert(clipped.head.getRowCount == 2L)
      assert(clipped.head.getTotalByteSize == 32L)
      assert(block.getColumns.asScala.toSeq == columns)
    }
  }
}
