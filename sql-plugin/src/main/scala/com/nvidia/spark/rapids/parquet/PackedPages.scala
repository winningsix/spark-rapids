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

import java.io.{ByteArrayInputStream, IOException}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, StandardCopyOption}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ByteRange, ColumnVector, Cuda, DeviceMemoryBuffer, DType, HostMemoryBuffer, HybridScanReader, ParquetOptions, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.parquet.format.{CompressionCodec, ConvertedType, Encoding, FieldRepetitionType, PageType, SchemaElement, Type, Util}
import org.xerial.snappy.Snappy

import org.apache.spark.sql.types._

private[parquet] class PackedPages {
  @native def unpackBytes(stream: Long, chars: Long, offsets: Long, rows: Int,
      dictionary: Array[Byte]): Unit
  @native def expand(input: Long, size: Int, output: Long, count: Int,
      base: Int, entries: Int): Boolean
  @native def expandRemap(input: Long, size: Int, output: Long, count: Int,
      remap: Array[Byte]): Boolean
  @native def decode(stream: Long, scratch: Long, capacity: Long, input: Array[Long]): Boolean
}

/** A fast path for flat Snappy V1 chunks. The native decoder validates definition levels,
 * dictionary indexes and literal run lengths before any result can escape to Spark.
 */
private[rapids] object PackedPages {
  private lazy val kernel: Option[PackedPages] = try {
    Option(getClass.getResourceAsStream("/libpacked_pages_trusted.so")).map { in =>
      withResource(in) { source =>
        val lib = Files.createTempFile("packed-pages", ".so")
        try {
          Files.copy(source, lib, StandardCopyOption.REPLACE_EXISTING)
          System.load(lib.toString)
          new PackedPages
        } finally {
          Files.deleteIfExists(lib)
        }
      }
    }
  } catch {
    case _: IOException | _: UnsatisfiedLinkError => None
  }

  private[rapids] def warmup(): Unit = {
    val _ = kernel.isDefined
  }

  private[rapids] def warmupDevice(): Unit = {
    kernel.foreach { k =>
      withResource(DeviceMemoryBuffer.allocate(16L)) { chars =>
        withResource(DeviceMemoryBuffer.allocate(32L)) { offsets =>
          k.unpackBytes(Cuda.DEFAULT_STREAM.getStream, chars.getAddress,
            offsets.getAddress, 4, Array[Byte](65))
        }
      }
    }
  }

  // The caller can release the host buffer immediately after open. Capture only
  // the compact Thrift bytes on the decoding task, never a borrowed host address.
  final class Reader(footer: HostMemoryBuffer, options: ParquetOptions,
      val metadata: Array[Byte]) extends HybridScanReader(footer, options)

  def open(footer: HostMemoryBuffer, options: ParquetOptions): HybridScanReader = {
    if (org.apache.spark.TaskContext.get() != null && footer.getLength <= (1 << 22) &&
        kernel.isDefined) {
      new Reader(footer, options,
        ParquetFooterUtils.readBytesFromBuffer(footer, 0, footer.getLength.toInt))
    } else {
      new HybridScanReader(footer, options)
    }
  }

  private def dtype(t: DataType): Option[DType] = t match {
    case StringType => Some(DType.STRING)
    case LongType => Some(DType.INT64)
    case IntegerType => Some(DType.INT32)
    case DoubleType => Some(DType.FLOAT64)
    case DateType => Some(DType.TIMESTAMP_DAYS)
    case _ => None
  }

  private def matches(t: DataType, field: SchemaElement): Boolean = {
    val plain = !field.isSetConverted_type && !field.isSetLogicalType
    field.repetition_type == FieldRepetitionType.OPTIONAL && (t match {
      case StringType => field.getType == Type.BYTE_ARRAY &&
        field.converted_type == ConvertedType.UTF8 &&
        (!field.isSetLogicalType || field.logicalType.isSetSTRING)
      case LongType => plain && field.getType == Type.INT64
      case IntegerType => plain && field.getType == Type.INT32
      case DoubleType => plain && field.getType == Type.DOUBLE
      case DateType => field.getType == Type.INT32 && field.converted_type == ConvertedType.DATE &&
        (!field.isSetLogicalType || field.logicalType.isSetDATE)
      case _ => false
    })
  }

  private case class Page(chunk: Int, offset: Long, compressed: Int, size: Int,
      column: Int, row: Long, count: Int, dictionary: Int)

  private class Strings(rows: Int, ids: HostMemoryBuffer, offset: Long) {
    val values = ArrayBuffer.empty[Array[Byte]]
    private val indexByBytes = scala.collection.mutable.HashMap.empty[ByteBuffer, Int]
    private var currentRemap: Array[Byte] = Array.emptyByteArray
    private var contiguousBase: Int = -1

    def append(p: Page, chunk: HostMemoryBuffer, k: PackedPages,
        temp: HostMemoryBuffer): Unit = {
      require(p.count <= (1 << 24) && p.compressed <= (1 << 24))
      val raw = chunk.asByteBuffer(p.offset, p.compressed)
      val b = temp.asByteBuffer(0, p.size).order(ByteOrder.LITTLE_ENDIAN)
      require(Snappy.uncompress(raw, b) == p.size)
      if (p.row < 0) {
        require(p.count > 0 && p.count <= 256)
        val remap = new Array[Byte](p.count)
        var idx = 0
        while (idx < p.count) {
          val len = b.getInt()
          require(len >= 0 && len <= 64 && b.remaining() >= len)
          val value = new Array[Byte](len)
          b.get(value)
          val globalId = indexByBytes.getOrElseUpdate(ByteBuffer.wrap(value), {
            require(values.size < 256)
            values += value
            values.size - 1
          })
          remap(idx) = globalId.toByte
          idx += 1
        }
        require(!b.hasRemaining)
        currentRemap = remap
        val b0 = remap(0) & 0xff
        val isContig = (0 until p.count).forall(i => (remap(i) & 0xff) == b0 + i)
        contiguousBase = if (isContig) b0 else -1
      } else {
        require(p.dictionary >= 0 && currentRemap.nonEmpty && p.row + p.count <= rows)
        val ok = if (contiguousBase >= 0) {
          k.expand(temp.getAddress, p.size, ids.getAddress + offset + p.row, p.count,
            contiguousBase, currentRemap.length)
        } else {
          k.expandRemap(temp.getAddress, p.size, ids.getAddress + offset + p.row, p.count,
            currentRemap)
        }
        require(ok)
      }
    }

    // A one-byte dictionary needs neither a size pass nor a variable-length gather.
    // The index allocation becomes the final character buffer.
    def materialize(k: PackedPages): ColumnVector = if (values.forall(_.length == 1)) {
      closeOnExcept(DeviceMemoryBuffer.allocate(rows)) { chars =>
        closeOnExcept(DeviceMemoryBuffer.allocate((rows + 1L) * Integer.BYTES)) { offsets =>
          chars.copyFromHostBuffer(0, ids, offset, rows)
          k.unpackBytes(Cuda.DEFAULT_STREAM.getStream, chars.getAddress, offsets.getAddress,
            rows, values.map(_(0)).toArray)
          new ColumnVector(DType.STRING, rows, java.util.Optional.of(Long.box(0L)),
            chars, null, offsets)
        }
      }
    } else {
      withResource(ColumnVector.fromUTF8Strings(values.toArray: _*)) { dict =>
        withResource(new Table(dict)) { table =>
          val indices = closeOnExcept(DeviceMemoryBuffer.allocate(rows)) { device =>
            device.copyFromHostBuffer(0, ids, offset, rows)
            new ColumnVector(DType.UINT8, rows, java.util.Optional.of(Long.box(0L)),
              device, null, null)
          }
          withResource(indices) { map =>
            withResource(table.gather(map))(_.getColumn(0).incRefCount())
          }
        }
      }
    }
  }

  class Plan private[PackedPages](types: Array[DType], rows: Long, pages: Array[Page],
      kernel: PackedPages, strings: Map[Int, Strings],
      host: Option[HostMemoryBuffer]) extends AutoCloseable {
    override def close(): Unit = host.foreach(_.safeClose())
    // Include page padding, pointer arrays, descriptors and decompressor workspace.
    private val scratchSize = pages.map(p => p.size.toLong + 512).sum + (1 << 20)
    def materialize(chunks: Array[DeviceMemoryBuffer]): Option[Table] = {
      val numeric = types.indices.filterNot(strings.contains).toArray
      val outputs = numeric.safeMap(i =>
        DeviceMemoryBuffer.allocate(rows * types(i).getSizeInBytes))
      withResource(outputs) { _ =>
        val byColumn = numeric.zip(outputs).toMap
        val args = pages.flatMap { p =>
          val width = types(p.column).getSizeInBytes
          val out = if (p.row < 0) 0L else byColumn(p.column).getAddress + p.row * width
          Array[Long](chunks(p.chunk).getAddress + p.offset, p.compressed, p.size, out,
            width, p.count, p.dictionary)
        }
        val ok = withResource(DeviceMemoryBuffer.allocate(scratchSize)) { scratch =>
          kernel.decode(Cuda.DEFAULT_STREAM.getStream, scratch.getAddress, scratchSize, args)
        }
        if (ok) {
          val cols = types.indices.toArray.safeMap { i =>
            if (strings.contains(i)) strings(i).materialize(kernel)
            else closeOnExcept(byColumn(i).slice(0, byColumn(i).getLength)) { data =>
              new ColumnVector(types(i), rows, java.util.Optional.of(Long.box(0L)),
                data, null, null)
            }
          }
          withResource(cols)(_ => Some(new Table(cols: _*)))
        } else None
      }
    }
  }

  private def appendPages(chunk: HostMemoryBuffer, index: Int, col: Int, first: Long,
      rows: Long, pages: ArrayBuffer[Page]): Unit = {
    var pos = 0L
    var row = first
    var dict = -1
    while (pos < chunk.getLength) {
      // Bound metadata copied from pinned memory. Longer headers use the standard reader.
      val bytes = ParquetFooterUtils.readBytesFromBuffer(chunk, pos,
        math.min(512L, chunk.getLength - pos).toInt)
      val in = new ByteArrayInputStream(bytes)
      val h = Util.readPageHeader(in)
      pos += bytes.length - in.available()
      val size = h.uncompressed_page_size
      val compressed = h.compressed_page_size
      require(size > 0 && size <= (1 << 24) && compressed > 0 &&
        pos + compressed <= chunk.getLength && !h.isSetCrc && pages.size < 8192)
      // This optional library is for trusted Snappy streams only. Check the declared
      // expansion before handing nvCOMP the output allocation.
      require(Snappy.uncompressedLength(chunk.asByteBuffer(pos, compressed)) == size)
      h.getType match {
        case PageType.DICTIONARY_PAGE =>
          val d = h.dictionary_page_header
          require(row == first && dict == -1 && d.encoding == Encoding.PLAIN && d.num_values > 0)
          dict = pages.size
          pages += Page(index, pos, compressed, size, col, -1, d.num_values, -1)
        case PageType.DATA_PAGE =>
          val d = h.data_page_header
          require(d.definition_level_encoding == Encoding.RLE && d.num_values > 0)
          val dictionary = if (d.encoding == Encoding.PLAIN) -1 else {
            require(d.encoding == Encoding.RLE_DICTIONARY && dict >= 0)
            dict
          }
          pages += Page(index, pos, compressed, size, col, row, d.num_values, dictionary)
          row += d.num_values
        case _ => throw new IllegalArgumentException("Unsupported page type")
      }
      pos += compressed
    }
    require(row == first + rows)
  }

  def plan(bytes: Array[Byte], schema: StructType, fetched: FetchedColumnChunks,
      ranges: => Array[ByteRange]): Option[Plan] = {
    val types = schema.fields.flatMap(f => dtype(f.dataType))
    val stringColumns = types.indices.filter(i => types(i) == DType.STRING)
    // Share a bounded host index buffer across small dictionaries. Keep the general
    // reader for all-string projections and wide variable-width inputs.
    if (types.length != schema.length || stringColumns.length > 2 ||
        types.length == stringColumns.length) {
      None
    } else {
      kernel.flatMap { k =>
        try {
          val md = Util.readFileMetaData(new ByteArrayInputStream(bytes))
          require(md.schema.size == md.schema.get(0).num_children + 1)
          val fields = (1 until md.schema.size).map(i => md.schema.get(i).name -> (i - 1)).toMap
          require(fields.size == md.schema.size - 1)
          val requested = ranges
          val index = requested.indices.map(i => requested(i).offset() -> i).toMap
          require(index.size == requested.length && requested.length == fetched.hostChunks.length)
          val pages = ArrayBuffer.empty[Page]
          val columns = schema.fields.map { field =>
            val i = fields(field.name)
            require(matches(field.dataType, md.schema.get(i + 1)))
            i
          }
          var rows = 0L
          fetched.rowGroups.foreach { id =>
            val rg = md.row_groups.get(id)
            require(rg.num_rows > 0 && rg.num_rows <= Int.MaxValue - rows)
            columns.indices.foreach { i =>
              val c = rg.columns.get(columns(i)).meta_data
              require(c.codec == CompressionCodec.SNAPPY && c.num_values == rg.num_rows &&
                c.getType == md.schema.get(columns(i) + 1).getType &&
                c.path_in_schema.size == 1 && c.path_in_schema.get(0) == schema(i).name)
              val offset = if (c.isSetDictionary_page_offset) c.dictionary_page_offset
                else c.data_page_offset
              val j = index(offset)
              val chunk = fetched.hostChunks(j)
              require(chunk.getLength == c.total_compressed_size &&
                requested(j).size() == chunk.getLength)
              appendPages(chunk, j, i, rows, rg.num_rows, pages)
            }
            rows += rg.num_rows
          }
          require(rows > 0 && pages.map(_.size.toLong).sum < Int.MaxValue &&
            types.forall(t => rows * t.getSizeInBytes <= Int.MaxValue))
          require(rows * stringColumns.length <= (128L << 20))
          // A dictionary is addressed by page index. Rebase the index when dropping
          // the string pages from the batch sent to the device.
          val numeric = ArrayBuffer.empty[Page]
          val remap = Array.fill(pages.size)(-1)
          pages.indices.foreach { i =>
            val page = pages(i)
            if (types(page.column) != DType.STRING) {
              remap(i) = numeric.size
              numeric += (if (page.dictionary < 0) page else {
                require(remap(page.dictionary) >= 0)
                page.copy(dictionary = remap(page.dictionary))
              })
            }
          }
          if (stringColumns.isEmpty) {
            Some(new Plan(types, rows, numeric.toArray, k, Map.empty, None))
          } else {
            val strPages = pages.filter(p => types(p.column) == DType.STRING)
            require(strPages.forall(p => if (p.row < 0) p.count <= 256 else p.dictionary >= 0))
            // Allow two string columns when either has single-byte entries or low cardinality.
            require(stringColumns.length == 1 || stringColumns.exists { col =>
              strPages.forall(p => p.column != col || p.row >= 0 ||
                p.size == p.count * 5 || p.count <= 32)
            })
            closeOnExcept(HostMemoryBuffer.allocate(rows * stringColumns.length)) { ids =>
              val strings = stringColumns.zipWithIndex.map { case (col, i) =>
                col -> new Strings(rows.toInt, ids, rows * i)
              }.toMap
              val maxPageSize = strPages.map(_.size).max
              if (stringColumns.length == 1) {
                withResource(HostMemoryBuffer.allocate(maxPageSize, false)) { temp =>
                  strPages.foreach { p =>
                    strings(p.column).append(p, fetched.hostChunks(p.chunk), k, temp)
                  }
                }
              } else {
                val pagesByCol = strPages.groupBy(_.column)
                val okCols = java.util.stream.IntStream.range(0, stringColumns.length)
                  .parallel()
                  .allMatch { idx =>
                    try {
                      val col = stringColumns(idx)
                      val colPages = pagesByCol.getOrElse(col, ArrayBuffer.empty)
                      withResource(HostMemoryBuffer.allocate(maxPageSize, false)) { temp =>
                        colPages.foreach { p =>
                          strings(col).append(p, fetched.hostChunks(p.chunk), k, temp)
                        }
                      }
                      true
                    } catch {
                      case scala.util.control.NonFatal(_) => false
                    }
                  }
                require(okCols)
              }
              strings.values.foreach { s =>
                require(rows * s.values.map(_.length).max <= Int.MaxValue)
              }
              Some(new Plan(types, rows, numeric.toArray, k, strings, Some(ids)))
            }
          }
        } catch {
          case _: IOException | _: IllegalArgumentException | _: NoSuchElementException |
              _: IndexOutOfBoundsException => None
        }
      }
    }
  }
}
