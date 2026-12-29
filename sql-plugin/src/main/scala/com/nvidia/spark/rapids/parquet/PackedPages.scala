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
  @native def initNvcomp(path: String): Boolean
  @native def initOffsets(stream: Long, offsets: Long, rows: Int): Unit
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
  private def openResource(name: String): Option[java.io.InputStream] = {
    Option(getClass.getResourceAsStream("/" + name)).orElse {
      Option(getClass.getClassLoader).flatMap(cl => Option(cl.getResourceAsStream(name)))
    }
  }

  private def initEmbeddedOrSystemNvcomp(inst: PackedPages): Boolean = {
    openResource("libnvcomp_packed.so") match {
      case Some(nvIn) =>
        withResource(nvIn) { nvSrc =>
          val nvLib = Files.createTempFile("packed-nvcomp", ".so")
          try {
            Files.copy(nvSrc, nvLib, StandardCopyOption.REPLACE_EXISTING)
            inst.initNvcomp(nvLib.toString)
          } finally {
            Files.deleteIfExists(nvLib)
          }
        }
      case None =>
        inst.initNvcomp("")
    }
  }

  private[parquet] lazy val kernel: Option[PackedPages] = try {
    openResource("libpacked_pages_trusted.so").flatMap { in =>
      val inst = withResource(in) { source =>
        val lib = Files.createTempFile("packed-pages", ".so")
        try {
          Files.copy(source, lib, StandardCopyOption.REPLACE_EXISTING)
          System.load(lib.toString)
          new PackedPages
        } finally {
          Files.deleteIfExists(lib)
        }
      }
      if (initEmbeddedOrSystemNvcomp(inst)) Some(inst) else None
    }
  } catch {
    case _: IOException | _: UnsatisfiedLinkError => None
  }

  private val MaxUnitOffsetRows: Int = 36 * 1024 * 1024
  private val ThreadScratchBytes: Int = 2 << 20
  @volatile private var unitOffsetsBuf: DeviceMemoryBuffer = _
  @volatile private var unitOffsetsAddr: Long = 0L
  private val cachedMetaData = new java.util.concurrent.ConcurrentHashMap[
    (Int, Int), (Array[Byte], org.apache.parquet.format.FileMetaData)]()
  private val allocatedThreadScratch =
    new java.util.concurrent.ConcurrentLinkedQueue[HostMemoryBuffer]()
  @volatile private var threadScratchPool = new ThreadLocal[HostMemoryBuffer]()

  private def withScratchBuffer[T](needed: Int)(fn: HostMemoryBuffer => T): T = {
    if (needed > ThreadScratchBytes) {
      withResource(HostMemoryBuffer.allocate(needed, false))(fn)
    } else {
      val tl = threadScratchPool
      var buf = tl.get()
      if (buf == null) {
        val raw = HostMemoryBuffer.allocateRaw(ThreadScratchBytes)
        allocatedThreadScratch.add(raw)
        tl.set(raw)
        buf = raw
      }
      fn(buf)
    }
  }

  private def parseOrCacheMetaData(bytes: Array[Byte]): org.apache.parquet.format.FileMetaData = {
    val key = (bytes.length, java.util.Arrays.hashCode(bytes))
    val hit = cachedMetaData.get(key)
    if (hit != null && java.util.Arrays.equals(hit._1, bytes)) {
      hit._2
    } else {
      val parsed = Util.readFileMetaData(new ByteArrayInputStream(bytes))
      if (cachedMetaData.size() < 512) {
        cachedMetaData.putIfAbsent(key, (bytes, parsed))
      }
      parsed
    }
  }

  private[parquet] def rowGroupsInScope(
      bytes: Array[Byte],
      splitStart: Long,
      splitEnd: Long): Option[Array[Int]] = {
    try {
      val md = parseOrCacheMetaData(bytes)
      val rgs = md.row_groups
      if (rgs == null) {
        None
      } else {
        val n = rgs.size()
        val buf = new ArrayBuffer[Int](n)
        var rgIdx = 0
        while (rgIdx < n) {
          val cols = rgs.get(rgIdx).columns
          if (cols == null || cols.isEmpty) {
            if (splitStart == 0L) buf += rgIdx
          } else {
            var minOff = Long.MaxValue
            var cIdx = 0
            val cLen = cols.size()
            while (cIdx < cLen) {
              val cm = cols.get(cIdx).meta_data
              if (cm == null) return None
              val off = if (cm.isSetDictionary_page_offset && cm.dictionary_page_offset > 0L) {
                math.min(cm.dictionary_page_offset, cm.data_page_offset)
              } else {
                cm.data_page_offset
              }
              if (off < minOff) minOff = off
              cIdx += 1
            }
            if (minOff >= splitStart && minOff < splitEnd) {
              buf += rgIdx
            }
          }
          rgIdx += 1
        }
        Some(buf.toArray)
      }
    } catch {
      case _: Throwable => None
    }
  }

  private final case class StatsConjunct(
      colIdx: Int,
      isInt32: Boolean,
      op: Int,
      target: Long,
      inSet: Array[Long])

  private def toEpochOrLong(dt: DataType, raw: Any): Option[Long] = (dt, raw) match {
    case (_, null) => None
    case (IntegerType, v: Int) => Some(v.toLong)
    case (LongType, v: Long) => Some(v)
    case (DateType, v) => FilterToAstConverter.dateLiteralDays(v).map(_.toLong)
    case _ => None
  }

  private def decodeLittleEndianSigned(arr: Array[Byte], isInt32: Boolean): Option[Long] = {
    if (arr == null) {
      None
    } else if (isInt32 && arr.length == 4) {
      Some(ByteBuffer.wrap(arr).order(ByteOrder.LITTLE_ENDIAN).getInt.toLong)
    } else if (!isInt32 && arr.length == 8) {
      Some(ByteBuffer.wrap(arr).order(ByteOrder.LITTLE_ENDIAN).getLong)
    } else {
      None
    }
  }

  private[parquet] def pruneRowGroupsWithStats(
      bytes: Array[Byte],
      rowGroups: Array[Int],
      readDataSchema: StructType,
      pushed: Array[org.apache.spark.sql.sources.Filter],
      isCaseSensitive: Boolean): Option[Array[Int]] = {
    import org.apache.spark.sql.sources._
    if (rowGroups.isEmpty || pushed.isEmpty) {
      Some(rowGroups)
    } else {
      try {
        val md = parseOrCacheMetaData(bytes)
        if (md.schema == null || md.schema.isEmpty ||
            md.schema.size != md.schema.get(0).num_children + 1 ||
            md.row_groups == null) {
          None
        } else {
          def norm(s: String): String =
            if (isCaseSensitive) s else s.toLowerCase(java.util.Locale.ROOT)
          val fileFieldByNorm = scala.collection.mutable.HashMap.empty[String, Int]
          var valid = true
          var idx = 1
          while (valid && idx < md.schema.size) {
            val k = norm(md.schema.get(idx).name)
            if (fileFieldByNorm.contains(k)) {
              valid = false
            } else {
              fileFieldByNorm.put(k, idx - 1)
            }
            idx += 1
          }
          val schemaByNorm = scala.collection.mutable.HashMap.empty[String, DataType]
          var sIdx = 0
          val sFields = readDataSchema.fields
          while (valid && sIdx < sFields.length) {
            val k = norm(sFields(sIdx).name)
            if (schemaByNorm.contains(k)) {
              valid = false
            } else {
              schemaByNorm.put(k, sFields(sIdx).dataType)
            }
            sIdx += 1
          }
          val conjuncts = new ArrayBuffer[StatsConjunct](pushed.length)
          def resolveCol(colName: String): Option[(Int, DataType, Boolean)] = {
            val k = norm(colName)
            for {
              dt <- schemaByNorm.get(k)
              if dt == IntegerType || dt == DateType || dt == LongType
              cIdx <- fileFieldByNorm.get(k)
              if matches(dt, md.schema.get(cIdx + 1))
            } yield (cIdx, dt, dt != LongType)
          }
          var pIdx = 0
          while (valid && pIdx < pushed.length) {
            val ok = pushed(pIdx) match {
              case IsNotNull(c) =>
                resolveCol(c).exists { case (ci, _, i32) =>
                  conjuncts += StatsConjunct(ci, i32, 0, 0L, null)
                  true
                }
              case EqualTo(c, v) =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  toEpochOrLong(dt, v).exists { lv =>
                    conjuncts += StatsConjunct(ci, i32, 1, lv, null)
                    true
                  }
                }
              case LessThan(c, v) =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  toEpochOrLong(dt, v).exists { lv =>
                    conjuncts += StatsConjunct(ci, i32, 2, lv, null)
                    true
                  }
                }
              case LessThanOrEqual(c, v) =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  toEpochOrLong(dt, v).exists { lv =>
                    conjuncts += StatsConjunct(ci, i32, 3, lv, null)
                    true
                  }
                }
              case GreaterThan(c, v) =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  toEpochOrLong(dt, v).exists { lv =>
                    conjuncts += StatsConjunct(ci, i32, 4, lv, null)
                    true
                  }
                }
              case GreaterThanOrEqual(c, v) =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  toEpochOrLong(dt, v).exists { lv =>
                    conjuncts += StatsConjunct(ci, i32, 5, lv, null)
                    true
                  }
                }
              case In(c, vals) if vals != null && vals.nonEmpty =>
                resolveCol(c).exists { case (ci, dt, i32) =>
                  val mapped = vals.flatMap(toEpochOrLong(dt, _))
                  if (mapped.length == vals.length) {
                    conjuncts += StatsConjunct(ci, i32, 6, 0L, mapped)
                    true
                  } else {
                    false
                  }
                }
              case _ => false
            }
            if (!ok) valid = false
            pIdx += 1
          }
          if (!valid) {
            None
          } else {
            val kept = new ArrayBuffer[Int](rowGroups.length)
            val cjArr = conjuncts.toArray
            var rPos = 0
            while (valid && rPos < rowGroups.length) {
              val rgId = rowGroups(rPos)
              val rg = md.row_groups.get(rgId)
              var keepRg = rg.num_rows > 0
              var cPos = 0
              while (valid && keepRg && cPos < cjArr.length) {
                val cj = cjArr(cPos)
                val cm = rg.columns.get(cj.colIdx).meta_data
                if (cm == null || cm.path_in_schema == null || cm.path_in_schema.size != 1) {
                  valid = false
                } else if (cm.isSetStatistics) {
                  val st = cm.statistics
                  if (cm.num_values > 0L && st.isSetNull_count && st.null_count >= cm.num_values) {
                    keepRg = false
                  } else if (cj.op != 0) {
                    val rawMin = if (st.isSetMin_value) st.getMin_value
                      else if (st.isSetMin) st.getMin else null
                    val rawMax = if (st.isSetMax_value) st.getMax_value
                      else if (st.isSetMax) st.getMax else null
                    (decodeLittleEndianSigned(rawMin, cj.isInt32),
                        decodeLittleEndianSigned(rawMax, cj.isInt32)) match {
                      case (Some(lo), Some(hi)) if lo <= hi =>
                        cj.op match {
                          case 1 => if (cj.target < lo || cj.target > hi) keepRg = false
                          case 2 => if (lo >= cj.target) keepRg = false
                          case 3 => if (lo > cj.target) keepRg = false
                          case 4 => if (hi <= cj.target) keepRg = false
                          case 5 => if (hi < cj.target) keepRg = false
                          case 6 =>
                            var anyIn = false
                            var vi = 0
                            val arr = cj.inSet
                            while (!anyIn && vi < arr.length) {
                              val v = arr(vi)
                              if (v >= lo && v <= hi) anyIn = true
                              vi += 1
                            }
                            if (!anyIn) keepRg = false
                          case _ =>
                        }
                      case _ =>
                    }
                  }
                }
                cPos += 1
              }
              if (valid && keepRg) kept += rgId
              rPos += 1
            }
            if (valid) Some(kept.toArray) else None
          }
        }
      } catch {
        case _: Throwable => None
      }
    }
  }

  private def sliceUnitOffsets(k: PackedPages, rows: Int): Option[DeviceMemoryBuffer] = {
    val isClusterExec = Option(org.apache.spark.SparkEnv.get).exists(_.executorId != "driver")
    if (!isClusterExec || rows <= 0 || rows > MaxUnitOffsetRows) {
      None
    } else {
      var buf = unitOffsetsBuf
      if (buf == null) {
        synchronized {
          buf = unitOffsetsBuf
          if (buf == null) {
            closeOnExcept(DeviceMemoryBuffer.allocate(
                (MaxUnitOffsetRows + 1L) * Integer.BYTES)) { created =>
              k.initOffsets(Cuda.DEFAULT_STREAM.getStream, created.getAddress, MaxUnitOffsetRows)
              Cuda.DEFAULT_STREAM.sync()
              unitOffsetsAddr = created.getAddress
              unitOffsetsBuf = created
              buf = created
            }
          }
        }
      }
      synchronized {
        if (unitOffsetsBuf != null) {
          Some(unitOffsetsBuf.slice(0L, (rows + 1L) * Integer.BYTES))
        } else {
          None
        }
      }
    }
  }

  private[rapids] def isUnitOffsetColumn(cv: ColumnVector): Boolean = {
    val addr = unitOffsetsAddr
    addr != 0L && cv.getOffsets != null && cv.getOffsets.getAddress == addr
  }

  def shutdown(): Unit = synchronized {
    cachedMetaData.clear()
    threadScratchPool = new ThreadLocal[HostMemoryBuffer]()
    var sb = allocatedThreadScratch.poll()
    while (sb != null) {
      sb.safeClose()
      sb = allocatedThreadScratch.poll()
    }
    val old = unitOffsetsBuf
    unitOffsetsBuf = null
    unitOffsetsAddr = 0L
    if (old != null) {
      old.safeClose()
    }
  }

  private[rapids] def warmup(): Unit = {
    val _ = kernel.isDefined
  }

  private[rapids] def warmupDevice(): Unit = {
    kernel.foreach { k =>
      val isClusterExec = Option(org.apache.spark.SparkEnv.get)
        .exists(_.executorId != "driver")
      if (isClusterExec) {
        sliceUnitOffsets(k, 1).foreach(_.safeClose())
      }
      val rawPage = Array[Byte](2, 0, 0, 0, 2, 1, 0, 0, 0, 0)
      val compPage = Snappy.compress(rawPage)
      withResource(DeviceMemoryBuffer.allocate(compPage.length)) { compDev =>
        compDev.copyFromHostBuffer(
          withResource(HostMemoryBuffer.allocate(compPage.length, false)) { hb =>
            hb.setBytes(0, compPage, 0, compPage.length)
            hb
          })
        withResource(DeviceMemoryBuffer.allocate(16L)) { outDev =>
          withResource(DeviceMemoryBuffer.allocate(1L << 20)) { scrDev =>
            val args = Array[Long](
              compDev.getAddress, compPage.length, rawPage.length,
              outDev.getAddress, 4L, 1L, -1L)
            val _ = k.decode(
              Cuda.DEFAULT_STREAM.getStream, scrDev.getAddress, scrDev.getLength, args)
          }
        }
      }
      withResource(DeviceMemoryBuffer.allocate(16L)) { chars =>
        withResource(DeviceMemoryBuffer.allocate(32L)) { offsets =>
          k.unpackBytes(Cuda.DEFAULT_STREAM.getStream, chars.getAddress,
            offsets.getAddress, 4, Array[Byte](65))
        }
      }
      val phOut = new java.io.ByteArrayOutputStream(32)
      val ph = new org.apache.parquet.format.PageHeader(PageType.DATA_PAGE, 10, compPage.length)
      ph.setData_page_header(
        new org.apache.parquet.format.DataPageHeader(1, Encoding.PLAIN, Encoding.RLE, Encoding.RLE))
      Util.writePageHeader(ph, phOut)
      val framed = phOut.toByteArray ++ compPage
      withScratchBuffer(64) { scratch =>
        scratch.setBytes(0, framed, 0, framed.length)
        val hdrBuf = new Array[Byte](512)
        val tmpPages = ArrayBuffer.empty[Page]
        var iter = 0
        while (iter < 256) {
          tmpPages.clear()
          withResource(scratch.slice(0, framed.length)) { slice =>
            appendPages(slice, 0, 0, 0L, 1L, tmpPages, hdrBuf)
          }
          iter += 1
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
      val len = footer.getLength.toInt
      val bytes = new Array[Byte](len)
      footer.getBytes(bytes, 0, 0L, len)
      new Reader(footer, options, bytes)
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

  private class Strings(rows: Int, val ids: HostMemoryBuffer, val offset: Long) {
    val values = ArrayBuffer.empty[Array[Byte]]
    private val indexByBytes = scala.collection.mutable.HashMap.empty[ByteBuffer, Int]
    private var directAscii: Boolean = true

    def parseDictionary(
        p: Page,
        chunk: HostMemoryBuffer,
        temp: HostMemoryBuffer): (Array[Byte], Int) = {
      require(p.row < 0 && p.count > 0 && p.count <= 256 && p.compressed <= (1 << 24))
      val raw = chunk.asByteBuffer(p.offset, p.compressed)
      val b = temp.asByteBuffer(0, p.size).order(ByteOrder.LITTLE_ENDIAN)
      require(Snappy.uncompress(raw, b) == p.size)
      val entries = new Array[Array[Byte]](p.count)
      var allSingleAscii = directAscii
      var idx = 0
      while (idx < p.count) {
        val len = b.getInt()
        require(len >= 0 && len <= 64 && b.remaining() >= len)
        val value = new Array[Byte](len)
        b.get(value)
        entries(idx) = value
        if (len != 1 || value(0) <= 0) {
          allSingleAscii = false
        }
        idx += 1
      }
      require(!b.hasRemaining)
      require(!(directAscii && !allSingleAscii && values.nonEmpty))
      directAscii = allSingleAscii
      val remap = new Array[Byte](p.count)
      idx = 0
      while (idx < p.count) {
        val value = entries(idx)
        if (directAscii) {
          indexByBytes.getOrElseUpdate(ByteBuffer.wrap(value), {
            require(values.size < 256)
            values += value
            values.size - 1
          })
          remap(idx) = value(0)
        } else {
          val globalId = indexByBytes.getOrElseUpdate(ByteBuffer.wrap(value), {
            require(values.size < 256)
            values += value
            values.size - 1
          })
          remap(idx) = globalId.toByte
        }
        idx += 1
      }
      val contigBase = if (directAscii) {
        -1
      } else {
        val b0 = remap(0) & 0xff
        val isContig = (0 until p.count).forall(i => (remap(i) & 0xff) == b0 + i)
        if (isContig) b0 else -1
      }
      (remap, contigBase)
    }

    def expandDataPage(
        p: Page,
        chunk: HostMemoryBuffer,
        k: PackedPages,
        temp: HostMemoryBuffer,
        remap: Array[Byte],
        contigBase: Int): Boolean = {
      if (p.count <= 0 || p.count > (1 << 24) || p.compressed <= 0 ||
          p.compressed > (1 << 24) || remap.isEmpty || p.row + p.count > rows) {
        false
      } else {
        val raw = chunk.asByteBuffer(p.offset, p.compressed)
        val b = temp.asByteBuffer(0, p.size).order(ByteOrder.LITTLE_ENDIAN)
        if (Snappy.uncompress(raw, b) != p.size) {
          false
        } else if (contigBase >= 0) {
          k.expand(temp.getAddress, p.size, ids.getAddress + offset + p.row, p.count,
            contigBase, remap.length)
        } else {
          k.expandRemap(temp.getAddress, p.size, ids.getAddress + offset + p.row, p.count, remap)
        }
      }
    }

    // A one-byte dictionary needs neither a size pass nor a variable-length gather.
    // The index allocation becomes the final character buffer.
    def materialize(k: PackedPages): ColumnVector = if (directAscii && values.nonEmpty) {
      sliceUnitOffsets(k, rows) match {
        case Some(sharedOffsets) =>
          closeOnExcept(sharedOffsets) { offsets =>
            closeOnExcept(DeviceMemoryBuffer.allocate(rows)) { chars =>
              chars.copyFromHostBuffer(0, ids, offset, rows)
              new ColumnVector(DType.STRING, rows, java.util.Optional.of(Long.box(0L)),
                chars, null, offsets)
            }
          }
        case None =>
          closeOnExcept(DeviceMemoryBuffer.allocate(rows)) { chars =>
            closeOnExcept(DeviceMemoryBuffer.allocate((rows + 1L) * Integer.BYTES)) { offsets =>
              chars.copyFromHostBuffer(0, ids, offset, rows)
              k.initOffsets(Cuda.DEFAULT_STREAM.getStream, offsets.getAddress, rows)
              new ColumnVector(DType.STRING, rows, java.util.Optional.of(Long.box(0L)),
                chars, null, offsets)
            }
          }
      }
    } else if (values.forall(_.length == 1)) {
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
    private val closed = new java.util.concurrent.atomic.AtomicBoolean(false)
    override def close(): Unit = if (closed.compareAndSet(false, true)) {
      host.foreach(_.safeClose())
    }
    // Include page padding, pointer arrays, descriptors and decompressor workspace.
    private val scratchSize = pages.map(p => p.size.toLong + 512).sum + (1 << 20)
    def materialize(chunks: Array[DeviceMemoryBuffer]): Option[Table] = {
      val numeric = types.indices.filterNot(strings.contains).toArray
      val outputs = numeric.safeMap(i =>
        DeviceMemoryBuffer.allocate(rows * types(i).getSizeInBytes))
      withResource(outputs) { _ =>
        val byColumn = new Array[DeviceMemoryBuffer](types.length)
        var ni = 0
        while (ni < numeric.length) {
          byColumn(numeric(ni)) = outputs(ni)
          ni += 1
        }
        val args = new Array[Long](pages.length * 7)
        var pi = 0
        while (pi < pages.length) {
          val p = pages(pi)
          val width = types(p.column).getSizeInBytes
          val out = if (p.row < 0) 0L else byColumn(p.column).getAddress + p.row * width
          val base = pi * 7
          args(base) = chunks(p.chunk).getAddress + p.offset
          args(base + 1) = p.compressed
          args(base + 2) = p.size
          args(base + 3) = out
          args(base + 4) = width
          args(base + 5) = p.count
          args(base + 6) = p.dictionary
          pi += 1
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

  private def readSnappyLength(baseAddr: Long, compLen: Int): Int = {
    var shift = 0
    var result = 0L
    var i = 0
    val limit = math.min(5, compLen)
    while (i < limit) {
      val b = org.apache.spark.unsafe.Platform.getByte(null, baseAddr + i) & 0xff
      result |= (b & 0x7fL) << shift
      if ((b & 0x80) == 0) {
        return if (result <= Int.MaxValue) result.toInt else -1
      }
      shift += 7
      i += 1
    }
    -1
  }

  private def appendPages(chunk: HostMemoryBuffer, index: Int, col: Int, first: Long,
      rows: Long, pages: ArrayBuffer[Page], hdrScratch: Array[Byte]): Unit = {
    var pos = 0L
    var row = first
    var dict = -1
    val chunkAddr = chunk.getAddress
    val chunkLen = chunk.getLength
    while (pos < chunkLen) {
      // Bound metadata copied from pinned memory. Longer headers use the standard reader.
      val fastLen = math.min(96L, chunkLen - pos).toInt
      org.apache.spark.unsafe.Platform.copyMemory(
        null, chunkAddr + pos, hdrScratch, org.apache.spark.unsafe.Platform.BYTE_ARRAY_OFFSET,
        fastLen)
      var readLen = fastLen
      var in = new ByteArrayInputStream(hdrScratch, 0, readLen)
      val h = try {
        Util.readPageHeader(in)
      } catch {
        case _: IOException if fastLen < hdrScratch.length && (chunkLen - pos) > fastLen =>
          readLen = math.min(hdrScratch.length.toLong, chunkLen - pos).toInt
          org.apache.spark.unsafe.Platform.copyMemory(
            null, chunkAddr + pos, hdrScratch, org.apache.spark.unsafe.Platform.BYTE_ARRAY_OFFSET,
            readLen)
          in = new ByteArrayInputStream(hdrScratch, 0, readLen)
          Util.readPageHeader(in)
      }
      pos += readLen - in.available()
      val size = h.uncompressed_page_size
      val compressed = h.compressed_page_size
      require(size > 0 && size <= (1 << 24) && compressed > 0 &&
        pos + compressed <= chunkLen && !h.isSetCrc && pages.size < 8192)
      // This optional library is for trusted Snappy streams only. Check the declared
      // expansion before handing nvCOMP the output allocation.
      require(readSnappyLength(chunkAddr + pos, compressed) == size)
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
          val md = parseOrCacheMetaData(bytes)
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
          val hdrScratch = new Array[Byte](512)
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
              appendPages(chunk, j, i, rows, rg.num_rows, pages, hdrScratch)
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
              val dictRemapByPage = scala.collection.mutable.HashMap.empty[Int, (Array[Byte], Int)]
              val dataPagesBuf = ArrayBuffer.empty[Page]
              pages.indices.foreach { pIdx =>
                val p = pages(pIdx)
                if (types(p.column) == DType.STRING) {
                  if (p.row < 0) {
                    val parsed = withScratchBuffer(p.size) { temp =>
                      strings(p.column).parseDictionary(p, fetched.hostChunks(p.chunk), temp)
                    }
                    dictRemapByPage.put(pIdx, parsed)
                  } else {
                    require(dictRemapByPage.contains(p.dictionary))
                    dataPagesBuf += p
                  }
                }
              }
              val dataPages = dataPagesBuf.toArray
              if (dataPages.length <= 2 || rows < 524288L) {
                dataPages.foreach { p =>
                  val (rm, cb) = dictRemapByPage(p.dictionary)
                  val ok = withScratchBuffer(p.size) { temp =>
                    strings(p.column).expandDataPage(
                      p, fetched.hostChunks(p.chunk), k, temp, rm, cb)
                  }
                  require(ok)
                }
              } else {
                val okAll = java.util.stream.IntStream.range(0, dataPages.length)
                  .parallel()
                  .allMatch { di =>
                    try {
                      val p = dataPages(di)
                      val (rm, cb) = dictRemapByPage(p.dictionary)
                      withScratchBuffer(p.size) { temp =>
                        strings(p.column).expandDataPage(
                          p, fetched.hostChunks(p.chunk), k, temp, rm, cb)
                      }
                    } catch {
                      case scala.util.control.NonFatal(_) => false
                    }
                  }
                require(okAll)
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
