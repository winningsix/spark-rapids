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

package com.nvidia.spark.rapids.shuffle

import java.nio.{ByteBuffer, ByteOrder}
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import ai.rapids.cudf.{ContiguousTable, Cuda, DeviceMemoryBuffer, HostMemoryBuffer, MemoryBuffer, PinnedMemoryPool, Table}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.format.TableMeta
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer
import com.nvidia.spark.rapids.spill.{SpillableHostBufferHandle, SpillFramework}
import net.jpountz.lz4.LZ4Factory

import org.apache.spark.{SparkConf, SparkEnv, TaskContext}
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.RapidsUcxPeerInfo
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Direct GPU streaming exchange packet (`cudf::packed_columns` / `TableMeta` +
 * `DeviceMemoryBuffer`, with automatic startup overflow spill to `HostMemoryBuffer`
 * before all consumer partitions have launched).
 */
final class RapidsUcxPacket(
    val tableMeta: TableMeta,
    @volatile private var _serializedMeta: Array[Byte],
    @volatile private var _devBuf: DeviceMemoryBuffer,
    @volatile private var _hostBuf: HostMemoryBuffer,
    @volatile private var _dataSize: Long,
    val atEnd: Boolean,
    private val local: SpillableColumnarBatch = null,
    val kudoRowCount: Int = -1,
    @volatile private var _fromLocalExecutor: Boolean = false,
    @volatile private var _kudoLz4RawSize: Int = -1) extends AutoCloseable {

  def serializedMeta: Array[Byte] = _serializedMeta

  def dataSize: Long = _dataSize

  def kudoLz4RawSize: Int = _kudoLz4RawSize

  def isInProcess: Boolean = local != null

  def isKudoPacket: Boolean = kudoRowCount >= 0

  def isKudoLz4: Boolean = _kudoLz4RawSize >= 0

  def kudoRawSize: Long = if (_kudoLz4RawSize >= 0) _kudoLz4RawSize.toLong else _dataSize

  def isLocalRead: Boolean = local != null || _fromLocalExecutor

  def markFromLocalExecutor(): Unit = {
    _fromLocalExecutor = true
  }

  private val closed = new AtomicBoolean(false)

  def currentDevBuf: DeviceMemoryBuffer = _devBuf

  // A disk packet is single-use. Materialize only after dequeue, when the local
  // reader or UCX send worker owns the packet, outside the queue monitor.
  private var disk: SpillableHostBufferHandle = _
  private[shuffle] var _batchSuperHost: HostMemoryBuffer = null
  @volatile private var _spilledFromDeviceQueue: Boolean = false

  def wasSpilledFromDeviceQueue: Boolean = _spilledFromDeviceQueue

  private[shuffle] def stageOnDisk(): Unit = {
    if (_devBuf != null) {
      val rawSz = uncompressedDataSize
      _spilledFromDeviceQueue = true
      RapidsUcxOutputQueueManager.recordHostSpilledPacketBytes(rawSz)
      disk = SpillFramework.stores.hostStore.stageOnDisk(_devBuf)
      withResource(_devBuf) { _ => _devBuf = null }
    } else if (_hostBuf != null) {
      disk = SpillFramework.stores.hostStore.stageHostOnDisk(_hostBuf)
      withResource(_hostBuf) { _ => _hostBuf = null }
    }
  }

  def hasDiskPayload: Boolean =
    disk != null && _hostBuf == null && dataSize > 0L

  private[shuffle] def stageDiskIntoSlice(dst: HostMemoryBuffer): Unit = {
    if (!closed.get() && disk != null && _hostBuf == null) {
      closeOnExcept(dst) { _ =>
        withResource(disk.materialize()) { tmp =>
          dst.copyFromHostBuffer(0L, tmp, 0L, dataSize)
        }
        withResource(disk) { _ => disk = null }
        _hostBuf = dst
      }
    } else {
      dst.close()
    }
  }

  private[shuffle] def residentSize: Long = if (disk == null) dataSize else 0L

  def currentHostBuf: HostMemoryBuffer = {
    if (disk != null && _hostBuf == null) {
      _hostBuf = disk.materialize()
    }
    _hostBuf
  }

  def hasPayload: Boolean = dataSize > 0L && (_devBuf != null || _hostBuf != null || disk != null)

  def deviceDataSize: Long = if (isInProcess || _devBuf != null) dataSize else 0L

  def rowCount: Long = {
    if (isInProcess) {
      local.numRows().toLong
    } else if (isKudoPacket) {
      kudoRowCount.toLong
    } else if (tableMeta != null) {
      tableMeta.rowCount()
    } else {
      0L
    }
  }

  def uncompressedDataSize: Long = {
    if (isInProcess) {
      dataSize
    } else if (isKudoPacket) {
      kudoRawSize
    } else if (tableMeta != null && tableMeta.bufferMeta() != null &&
        tableMeta.bufferMeta().uncompressedSize() > 0L) {
      math.max(dataSize, tableMeta.bufferMeta().uncompressedSize())
    } else {
      dataSize
    }
  }

  private[shuffle] def promoteToDeviceSlice(db: DeviceMemoryBuffer): Unit = {
    if (!closed.get() && _devBuf == null && !isInProcess) {
      _devBuf = db
      if (disk != null) {
        withResource(disk) { _ => disk = null }
      }
      if (_hostBuf != null) {
        _hostBuf.close()
        _hostBuf = null
      }
    } else {
      db.close()
    }
  }

  // Degenerate (row-count-only) packets also occupy replay history.
  def replayBytes: Long = dataSize + serializedMeta.length + java.lang.Long.BYTES

  def needsGpuToMaterialize: Boolean = {
    if (isInProcess) {
      true
    } else if (_devBuf != null) {
      false
    } else if (_hostBuf != null || disk != null) {
      true
    } else {
      tableMeta != null && tableMeta.packedMetaAsByteBuffer() != null
    }
  }

  /**
   * Spill a newly created packet from GPU RMM memory to off-heap host memory before
   * inserting into `RapidsUcxOutputQueue`. Called only while thread-local to the writer thread.
   */
  def attachSpilledHostSlice(
      hb: HostMemoryBuffer,
      newDataSize: Long = -1L,
      newMeta: Array[Byte] = null,
      lz4RawSize: Int = -1): Unit = {
    if (!closed.get() && _devBuf != null && _hostBuf == null) {
      val rawSz = uncompressedDataSize
      if (!_spilledFromDeviceQueue) {
        _spilledFromDeviceQueue = true
        RapidsUcxOutputQueueManager.recordHostSpilledPacketBytes(rawSz)
      }
      _devBuf.close()
      _devBuf = null
      _hostBuf = hb
      if (newDataSize >= 0L) _dataSize = newDataSize
      if (newMeta != null) _serializedMeta = newMeta
      if (lz4RawSize >= 0) _kudoLz4RawSize = lz4RawSize
    } else {
      hb.close()
    }
  }

  private[shuffle] def replaceWithDecompressedHostSlice(
      hb: HostMemoryBuffer,
      rawBytes: Long): Unit = {
    if (!closed.get() && _devBuf == null) {
      if (disk != null) {
        withResource(disk) { _ => disk = null }
      }
      if (_hostBuf != null) {
        _hostBuf.close()
      }
      _hostBuf = hb
      _dataSize = rawBytes
      _kudoLz4RawSize = -1
      _serializedMeta = RapidsUcxPacket.encodeKudoMeta(kudoRowCount)
    } else {
      hb.close()
    }
  }

  def retainCopy(): RapidsUcxPacket = {
    val d = _devBuf
    val h = currentHostBuf
    if (isInProcess) {
      // SpillableColumnarBatch reference counts are not atomic. Replay readers can
      // release their independent references concurrently with queue cleanup.
      local.synchronized {
        RapidsUcxPacket.fromLocal(local.incRefCount())
      }
    } else if (d != null) {
      d.incRefCount()
      new RapidsUcxPacket(tableMeta, _serializedMeta, d, null, _dataSize, atEnd,
        kudoRowCount = kudoRowCount, _fromLocalExecutor = _fromLocalExecutor,
        _kudoLz4RawSize = _kudoLz4RawSize)
    } else if (h != null) {
      h.incRefCount()
      new RapidsUcxPacket(tableMeta, _serializedMeta, null, h, _dataSize, atEnd,
        kudoRowCount = kudoRowCount, _fromLocalExecutor = _fromLocalExecutor,
        _kudoLz4RawSize = _kudoLz4RawSize)
    } else {
      new RapidsUcxPacket(tableMeta, _serializedMeta, null, null, _dataSize, atEnd,
        kudoRowCount = kudoRowCount, _fromLocalExecutor = _fromLocalExecutor,
        _kudoLz4RawSize = _kudoLz4RawSize)
    }
  }

  def toColumnarBatch(sparkTypes: Array[DataType]): ColumnarBatch = {
    withResource(this) { _ =>
      if (isInProcess) {
        RapidsUcxOutputQueueManager.recordDeviceDirectBytes(uncompressedDataSize)
        RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
          local.getColumnarBatch()
        }
      } else if (isKudoPacket) {
        if (sparkTypes.isEmpty) {
          new ColumnarBatch(Array.empty, kudoRowCount)
        } else if (kudoRowCount <= 0 || dataSize <= 0L) {
          GpuColumnVector.emptyBatchFromTypes(sparkTypes)
        } else {
          if (isKudoLz4) {
            RapidsUcxPacket.decompressHostKudoBeforeSemaphore(Array(this))
          }
          RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
            RapidsUcxPacket.assembleKudoNonEmpty(Array(this), sparkTypes)
          }
        }
      } else if (_devBuf != null) {
        if (!_spilledFromDeviceQueue) {
          RapidsUcxOutputQueueManager.recordDeviceDirectBytes(uncompressedDataSize)
        }
        val bufferMeta = tableMeta.bufferMeta()
        if (bufferMeta == null || bufferMeta.codecBufferDescrsLength() == 0) {
          MetaUtils.getBatchFromMeta(_devBuf, tableMeta, sparkTypes)
        } else {
          GpuCompressedColumnVector.from(_devBuf, tableMeta)
        }
      } else if (currentHostBuf != null) {
        RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
          withResource(DeviceMemoryBuffer.allocate(dataSize)) { dBuf =>
            dBuf.copyFromHostBuffer(_hostBuf)
            val bufferMeta = tableMeta.bufferMeta()
            if (bufferMeta == null || bufferMeta.codecBufferDescrsLength() == 0) {
              MetaUtils.getBatchFromMeta(dBuf, tableMeta, sparkTypes)
            } else {
              GpuCompressedColumnVector.from(dBuf, tableMeta)
            }
          }
        }
      } else {
        val rowCount = tableMeta.rowCount()
        val packedMeta = tableMeta.packedMetaAsByteBuffer()
        if (packedMeta != null) {
          withResource(DeviceMemoryBuffer.allocate(0)) { emptyBuf =>
            withResource(Table.fromPackedTable(packedMeta, emptyBuf)) { tbl =>
              GpuColumnVectorFromBuffer.from(tbl, emptyBuf, tableMeta, sparkTypes)
            }
          }
        } else {
          new ColumnarBatch(Array.empty, rowCount.toInt)
        }
      }
    }
  }

  override def close(): Unit = {
    if (closed.compareAndSet(false, true)) {
      if (isInProcess) {
        local.synchronized {
          Arm.withResource(local)(_ => ())
        }
      }
      if (_devBuf != null) {
        _devBuf.close()
        _devBuf = null
      }
      if (disk != null) {
        withResource(disk) { _ => disk = null }
      }
      if (_hostBuf != null) {
        _hostBuf.close()
        _hostBuf = null
      }
      if (_batchSuperHost != null) {
        _batchSuperHost.close()
        _batchSuperHost = null
      }
    }
  }
}

// Charge the entire allocation until the last slice (possibly owned by UCX)
// is released. Never hold the accounting lock across a blocking host allocation.
private[rapids] final class UcxPinnedOverflow {
  private var used = 0L

  def tryAllocate(bytes: Long, limit: Long): Option[HostMemoryBuffer] = {
    val reserved = synchronized {
      val fits = bytes <= limit - used
      if (fits) used += bytes
      fits
    }
    def release(): Unit = synchronized { used -= bytes }
    if (!reserved) {
      None
    } else {
      try {
        closeOnExcept(HostMemoryBuffer.allocate(bytes, true)) { buffer =>
          val result = Some(buffer)
          HostAlloc.addEventHandler(buffer, new MemoryBuffer.EventHandler {
            override def onClosed(refCount: Int): Unit = if (refCount == 0) release()
          })
          result
        }
      } catch {
        case t: Throwable =>
          release()
          throw t
      }
    }
  }
}

object RapidsUcxPacket {
  val EMPTY_ARRAY: Array[RapidsUcxPacket] = Array.empty[RapidsUcxPacket]
  private val MaxPinnedOverflow = 2L << 30
  private val overflow = new UcxPinnedOverflow
  private val KUDO_PACKET_MAGIC: Int = 0x4B55444F // 'KUDO'
  private val KUDO_LZ4_PACKET_MAGIC: Int = 0x4B554C5A // 'KULZ'

  private[shuffle] def encodeKudoMeta(rows: Int): Array[Byte] = {
    val arr = new Array[Byte](8)
    ByteBuffer.wrap(arr).order(ByteOrder.LITTLE_ENDIAN)
      .putInt(KUDO_PACKET_MAGIC)
      .putInt(rows)
    arr
  }

  private[shuffle] def encodeKudoLz4Meta(rows: Int, rawBytes: Int): Array[Byte] = {
    val arr = new Array[Byte](12)
    ByteBuffer.wrap(arr).order(ByteOrder.LITTLE_ENDIAN)
      .putInt(KUDO_LZ4_PACKET_MAGIC)
      .putInt(rows)
      .putInt(rawBytes)
    arr
  }

  private def decodeKudoMeta(metaBytes: Array[Byte]): (Int, Int) = {
    if (metaBytes != null && metaBytes.length == 8) {
      val bb = ByteBuffer.wrap(metaBytes).order(ByteOrder.LITTLE_ENDIAN)
      if (bb.getInt(0) == KUDO_PACKET_MAGIC) (bb.getInt(4), -1) else (-1, -1)
    } else if (metaBytes != null && metaBytes.length == 12) {
      val bb = ByteBuffer.wrap(metaBytes).order(ByteOrder.LITTLE_ENDIAN)
      if (bb.getInt(0) == KUDO_LZ4_PACKET_MAGIC) (bb.getInt(4), bb.getInt(8)) else (-1, -1)
    } else {
      (-1, -1)
    }
  }

  def fromKudoDevice(
      devBuf: DeviceMemoryBuffer,
      rows: Int,
      fromLocal: Boolean = false): RapidsUcxPacket = {
    devBuf.incRefCount()
    closeOnExcept(devBuf) { _ =>
      new RapidsUcxPacket(null, encodeKudoMeta(rows), devBuf, null, devBuf.getLength,
        atEnd = false, kudoRowCount = rows, _fromLocalExecutor = fromLocal)
    }
  }

  def fromKudoEmpty(rows: Int, fromLocal: Boolean = false): RapidsUcxPacket = {
    new RapidsUcxPacket(null, encodeKudoMeta(rows), null, null, 0L,
      atEnd = false, kudoRowCount = rows, _fromLocalExecutor = fromLocal)
  }

  // Takes one reference. No wire header, host staging buffer or raw device address.
  def fromLocal(batch: SpillableColumnarBatch): RapidsUcxPacket = {
    closeOnExcept(batch) { held =>
      new RapidsUcxPacket(null, Array.emptyByteArray, null, null, held.sizeInBytes,
        atEnd = false, local = held, _fromLocalExecutor = true)
    }
  }

  val EndMarker: RapidsUcxPacket =
    new RapidsUcxPacket(null, Array.emptyByteArray, null, null, 0L, true)

  private def serializeTableMeta(meta: TableMeta): (TableMeta, Array[Byte]) = {
    val src = meta.getByteBuffer.duplicate()
    val bytes = new Array[Byte](src.remaining())
    src.get(bytes)
    val direct = ByteBuffer.allocateDirect(bytes.length).order(ByteOrder.LITTLE_ENDIAN)
    direct.put(bytes)
    direct.flip()
    (TableMeta.getRootAsTableMeta(direct), bytes)
  }

  def fromDirectMetaBytes(metaBytes: Array[Byte], devBuf: DeviceMemoryBuffer): RapidsUcxPacket = {
    closeOnExcept(devBuf) { _ =>
      val (kRows, kRaw) = decodeKudoMeta(metaBytes)
      val sz = if (devBuf != null) devBuf.getLength else 0L
      if (kRows >= 0) {
        new RapidsUcxPacket(null, metaBytes, devBuf, null, sz, atEnd = false,
          kudoRowCount = kRows, _kudoLz4RawSize = kRaw)
      } else {
        val direct = ByteBuffer.allocateDirect(metaBytes.length).order(ByteOrder.LITTLE_ENDIAN)
        direct.put(metaBytes)
        direct.flip()
        val meta = TableMeta.getRootAsTableMeta(direct)
        new RapidsUcxPacket(meta, metaBytes, devBuf, null, sz, atEnd = false)
      }
    }
  }

  def fromHostMetaBytes(metaBytes: Array[Byte], hostBuf: HostMemoryBuffer): RapidsUcxPacket = {
    closeOnExcept(hostBuf) { _ =>
      val (kRows, kRaw) = decodeKudoMeta(metaBytes)
      val sz = if (hostBuf != null) hostBuf.getLength else 0L
      if (kRows >= 0) {
        new RapidsUcxPacket(null, metaBytes, null, hostBuf, sz, atEnd = false,
          kudoRowCount = kRows, _kudoLz4RawSize = kRaw)
      } else {
        val direct = ByteBuffer.allocateDirect(metaBytes.length).order(ByteOrder.LITTLE_ENDIAN)
        direct.put(metaBytes)
        direct.flip()
        val meta = TableMeta.getRootAsTableMeta(direct)
        new RapidsUcxPacket(meta, metaBytes, null, hostBuf, sz, atEnd = false)
      }
    }
  }

  def fromContiguousTable(ct: ContiguousTable): RapidsUcxPacket = {
    val rawMeta = MetaUtils.buildTableMeta(0, ct)
    val (directMeta, bytes) = serializeTableMeta(rawMeta)
    val buf = ct.getBuffer
    buf.incRefCount()
    closeOnExcept(buf) { _ =>
      new RapidsUcxPacket(directMeta, bytes, buf, null, buf.getLength, atEnd = false)
    }
  }

  def fromCompressedBatch(cb: ColumnarBatch): RapidsUcxPacket = {
    val comp = cb.column(0).asInstanceOf[GpuCompressedColumnVector]
    val (directMeta, bytes) = serializeTableMeta(comp.getTableMeta)
    val buf = comp.getTableBuffer
    buf.incRefCount()
    closeOnExcept(buf) { _ =>
      new RapidsUcxPacket(directMeta, bytes, buf, null, buf.getLength, atEnd = false)
    }
  }

  def fromDegenerateMeta(rawMeta: TableMeta): RapidsUcxPacket = {
    val (directMeta, bytes) = serializeTableMeta(rawMeta)
    new RapidsUcxPacket(directMeta, bytes, null, null, 0L, atEnd = false)
  }

  private def allocateHostStaging(
      bytes: Long,
      overflowShuffle: Option[Int]): HostMemoryBuffer = {
    overflowShuffle match {
      case Some(id) =>
        val limit = math.min(MaxPinnedOverflow, PinnedMemoryPool.getTotalPoolSizeBytes / 8)
        overflow.tryAllocate(bytes, limit).orElse(HostAlloc.tryAllocPageable(bytes))
          .getOrElse(throw new PipelinedGroupLostException(id, "host staging budget exhausted"))
      case None =>
        HostAlloc.tryAllocPageable(bytes)
          .getOrElse(HostMemoryBuffer.allocate(bytes, false))
    }
  }

  /**
   * Spill a batch of newly created packets into a single contiguous `HostMemoryBuffer`
   * using asynchronous D2H copies and a single stream sync. On single-executor shuffles with
   * sufficient host staging headroom (`preferUncompressedHost = true`), Kudo slices remain
   * uncompressed in host memory to eliminate CPU LZ4 compression and decompression.
   */
  def spillBatchToHost(
      packets: ArrayBuffer[RapidsUcxPacket],
      overflowShuffle: Option[Int] = None,
      preferUncompressedHost: Boolean = false): Unit = {
    var totalBytes = 0L
    var canCompressKudo = false
    var i = 0
    while (i < packets.length) {
      val p = packets(i)
      val dbSz = p.deviceDataSize
      totalBytes += dbSz
      if (!preferUncompressedHost &&
          dbSz >= 2048L && dbSz <= (1L << 30) && p.isKudoPacket && !p.isKudoLz4 && !p.isInProcess) {
        canCompressKudo = true
      }
      i += 1
    }
    if (totalBytes > 0L && !canCompressKudo) {
      val staging = allocateHostStaging(totalBytes, overflowShuffle)
      withResource(staging) { superHost =>
        val slices = new ArrayBuffer[HostMemoryBuffer](packets.length)
        closeOnExcept(slices) { _ =>
          var off = 0L
          var k = 0
          try {
            while (k < packets.length) {
              val p = packets(k)
              val db = p.currentDevBuf
              if (db != null && p.dataSize > 0L) {
                val len = p.dataSize
                val hs = superHost.slice(off, len)
                slices += hs
                hs.copyFromDeviceBufferAsync(db, Cuda.DEFAULT_STREAM)
                off += len
              }
              k += 1
            }
          } finally {
            Cuda.DEFAULT_STREAM.sync()
          }
        }
        var sIdx = 0
        var m = 0
        while (m < packets.length) {
          val p = packets(m)
          if (p.currentDevBuf != null && p.dataSize > 0L) {
            p.attachSpilledHostSlice(slices(sIdx))
            sIdx += 1
          }
          m += 1
        }
      }
    } else if (totalBytes > 0L) {
      val lz4 = LZ4Factory.fastestInstance().fastCompressor()
      withResource(HostMemoryBuffer.allocate(totalBytes, false)) { rawHost =>
        var off = 0L
        var k = 0
        var maxCompTotal = 0L
        try {
          while (k < packets.length) {
            val p = packets(k)
            val db = p.currentDevBuf
            if (db != null && p.dataSize > 0L) {
              val len = p.dataSize
              withResource(rawHost.slice(off, len)) { hs =>
                hs.copyFromDeviceBufferAsync(db, Cuda.DEFAULT_STREAM)
              }
              off += len
              if (p.isKudoPacket && !p.isKudoLz4 &&
                  len >= 2048L && len <= (1L << 30)) {
                maxCompTotal += lz4.maxCompressedLength(len.toInt).toLong
              } else {
                maxCompTotal += len
              }
            }
            k += 1
          }
        } finally {
          Cuda.DEFAULT_STREAM.sync()
        }
        val compWork = allocateHostStaging(maxCompTotal, overflowShuffle)
        withResource(compWork) { cw =>
          val outLens = new ArrayBuffer[Long](packets.length)
          val outRaws = new ArrayBuffer[Int](packets.length)
          var srcOff = 0L
          var dstOff = 0L
          var c = 0
          while (c < packets.length) {
            val p = packets(c)
            if (p.currentDevBuf != null && p.dataSize > 0L) {
              val rawLenLong = p.dataSize
              if (p.isKudoPacket && !p.isKudoLz4 &&
                  rawLenLong >= 2048L && rawLenLong <= (1L << 30)) {
                val rawLen = rawLenLong.toInt
                val maxDst = lz4.maxCompressedLength(rawLen)
                val compLen = lz4.compress(
                  rawHost.asByteBuffer(srcOff, rawLen), 0, rawLen,
                  cw.asByteBuffer(dstOff, maxDst), 0, maxDst)
                if (compLen < rawLen - (rawLen >>> 3)) {
                  outLens += compLen.toLong
                  outRaws += rawLen
                  dstOff += compLen.toLong
                } else {
                  cw.copyFromHostBuffer(dstOff, rawHost, srcOff, rawLenLong)
                  outLens += rawLenLong
                  outRaws += -1
                  dstOff += rawLenLong
                }
              } else {
                cw.copyFromHostBuffer(dstOff, rawHost, srcOff, rawLenLong)
                outLens += rawLenLong
                outRaws += -1
                dstOff += rawLenLong
              }
              srcOff += rawLenLong
            }
            c += 1
          }
          def attachFromBacking(fh: HostMemoryBuffer): Unit = {
            val slices = new ArrayBuffer[HostMemoryBuffer](outLens.length)
            closeOnExcept(slices) { _ =>
              var fOff = 0L
              var s = 0
              while (s < outLens.length) {
                val sl = outLens(s)
                slices += fh.slice(fOff, sl)
                fOff += sl
                s += 1
              }
            }
            var sIdx = 0
            var m = 0
            while (m < packets.length) {
              val p = packets(m)
              if (p.currentDevBuf != null && p.dataSize > 0L) {
                val sl = outLens(sIdx)
                val rw = outRaws(sIdx)
                val meta = if (rw >= 0) encodeKudoLz4Meta(p.kudoRowCount, rw) else null
                p.attachSpilledHostSlice(slices(sIdx), sl, meta, rw)
                sIdx += 1
              }
              m += 1
            }
          }
          if (dstOff > 0L && dstOff < (maxCompTotal * 3L) / 4L) {
            withResource(allocateHostStaging(dstOff, overflowShuffle)) { fh =>
              fh.copyFromHostBuffer(0L, cw, 0L, dstOff)
              attachFromBacking(fh)
            }
          } else {
            attachFromBacking(cw)
          }
        }
      }
    }
  }

  /**
   * Prepare host-resident Kudo packets on the consumer CPU thread BEFORE acquiring `GpuSemaphore`:
   * decompresses any host-LZ4 slices and coalesces multi-packet host slices into a single
   * contiguous (pinned-preferred) `HostMemoryBuffer` so `assembleKudoNonEmpty` executes one single
   * H2D DMA with zero host allocations or CPU copies while holding the GPU semaphore.
   */
  def decompressHostKudoBeforeSemaphore(packets: Array[RapidsUcxPacket]): Unit = {
    var hasLz4 = false
    var rawHostTotal = 0L
    var hostCount = 0
    var firstHostPkt: RapidsUcxPacket = null
    var i = 0
    while (i < packets.length) {
      val p = packets(i)
      if (p.isKudoLz4) hasLz4 = true
      if (!p.isInProcess && p.currentDevBuf == null && p.dataSize > 0L && p.isKudoPacket) {
        rawHostTotal += p.kudoRawSize
        hostCount += 1
        if (firstHostPkt == null) firstHostPkt = p
      }
      i += 1
    }
    if (rawHostTotal > 0L && (hasLz4 || (hostCount > 1 && firstHostPkt._batchSuperHost == null))) {
      val fastDec = if (hasLz4) LZ4Factory.fastestInstance().fastDecompressor() else null
      val maxPinnedChunk = math.min(256L << 20, PinnedMemoryPool.getTotalPoolSizeBytes / 4)
      val pinnedOpt = if (rawHostTotal <= maxPinnedChunk && maxPinnedChunk > 0L) {
        Option(PinnedMemoryPool.tryAllocate(rawHostTotal))
      } else {
        None
      }
      val superDecomp = pinnedOpt
        .orElse(HostAlloc.tryAllocPageable(rawHostTotal))
        .getOrElse(HostMemoryBuffer.allocate(rawHostTotal, false))
      withResource(superDecomp) { sd =>
        var off = 0L
        var k = 0
        while (k < packets.length) {
          val p = packets(k)
          if (p.isKudoLz4 && p.currentDevBuf == null && p.dataSize > 0L) {
            val hb = p.currentHostBuf
            val compLen = Math.toIntExact(p.dataSize)
            val rawLen = p.kudoLz4RawSize
            fastDec.decompress(
              hb.asByteBuffer(0L, compLen), 0,
              sd.asByteBuffer(off, rawLen), 0, rawLen)
            val hs = sd.slice(off, rawLen.toLong)
            p.replaceWithDecompressedHostSlice(hs, rawLen.toLong)
            off += rawLen.toLong
          } else if (!p.isInProcess && p.currentDevBuf == null &&
              p.dataSize > 0L && p.isKudoPacket) {
            val hb = p.currentHostBuf
            val len = p.dataSize
            sd.copyFromHostBuffer(off, hb, 0L, len)
            val hs = sd.slice(off, len)
            p.replaceWithDecompressedHostSlice(hs, len)
            off += len
          }
          k += 1
        }
        if (firstHostPkt != null) {
          if (firstHostPkt._batchSuperHost != null) {
            firstHostPkt._batchSuperHost.close()
          }
          firstHostPkt._batchSuperHost = sd.slice(0L, rawHostTotal)
        }
      }
    }
  }

  def stageDiskPacketsToContiguousHost(packets: Array[RapidsUcxPacket]): Unit = {
    var diskBytes = 0L
    var i = 0
    while (i < packets.length) {
      val p = packets(i)
      if (p.hasDiskPayload) {
        diskBytes += p.dataSize
      }
      i += 1
    }
    if (diskBytes > 0L) {
      val backing = HostAlloc.tryAllocPageable(diskBytes)
        .getOrElse(HostMemoryBuffer.allocate(diskBytes, false))
      withResource(backing) { superHost =>
        var off = 0L
        var k = 0
        while (k < packets.length) {
          val p = packets(k)
          if (p.hasDiskPayload) {
            val slice = superHost.slice(off, p.dataSize)
            p.stageDiskIntoSlice(slice)
            off += p.dataSize
          }
          k += 1
        }
      }
    }
  }

  private def splitBatchesFn: BatchesToCoalesce => Seq[BatchesToCoalesce] = { bc =>
    closeOnExcept(bc) { _ =>
      val arr = bc.batches
      if (arr.length <= 1) {
        throw new com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM(
          s"Cannot split a sequence of ${arr.length} batches")
      }
      val (l, r) = arr.splitAt(arr.length / 2)
      Seq(BatchesToCoalesce(l), BatchesToCoalesce(r))
    }
  }

  private final case class KudoPacketsToAssemble(packets: Array[RapidsUcxPacket])
      extends AutoCloseable {
    override def close(): Unit = packets.safeClose()
  }

  private def splitKudoPacketsFn: KudoPacketsToAssemble => Seq[KudoPacketsToAssemble] = { kp =>
    closeOnExcept(kp) { _ =>
      val arr = kp.packets
      if (arr.length <= 1) {
        throw new com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM(
          s"Cannot split a sequence of ${arr.length} Kudo packets")
      }
      val (l, r) = arr.splitAt(arr.length / 2)
      Seq(KudoPacketsToAssemble(l), KudoPacketsToAssemble(r))
    }
  }

  private[shuffle] def assembleKudoNonEmpty(
      pkts: Array[RapidsUcxPacket],
      sparkTypes: Array[DataType]): ColumnarBatch = {
    var directBytes = 0L
    var di = 0
    while (di < pkts.length) {
      val dp = pkts(di)
      if (!dp.wasSpilledFromDeviceQueue && dp.currentDevBuf != null) {
        directBytes += dp.uncompressedDataSize
      }
      di += 1
    }
    if (directBytes > 0L) {
      RapidsUcxOutputQueueManager.recordDeviceDirectBytes(directBytes)
    }
    val schema = GpuColumnVector.from(sparkTypes)
    if (pkts.length == 1 && pkts(0).currentDevBuf != null) {
      val db = pkts(0).currentDevBuf
      val len = pkts(0).dataSize
      withResource(HostMemoryBuffer.allocate(16L, false)) { offHost =>
        offHost.setLong(0L, 0L)
        offHost.setLong(8L, len)
        withResource(DeviceMemoryBuffer.allocate(16L)) { offDev =>
          offDev.copyFromHostBuffer(offHost)
          withResource(KudoGpuSerializer.assembleFromDeviceRaw(schema, db, offDev)) { tbl =>
            GpuColumnVector.from(tbl, sparkTypes)
          }
        }
      }
    } else {
      val n = pkts.length
      var totalBytes = 0L
      var i = 0
      while (i < n) {
        totalBytes += pkts(i).dataSize
        i += 1
      }
      val offLen = 8L * (n + 1)
      withResource(HostMemoryBuffer.allocate(offLen, false)) { offHost =>
        var curOff = 0L
        var j = 0
        while (j < n) {
          offHost.setLong(j * 8L, curOff)
          curOff += pkts(j).dataSize
          j += 1
        }
        offHost.setLong(n * 8L, totalBytes)
        withResource(DeviceMemoryBuffer.allocate(totalBytes)) { mergedDev =>
          withResource(DeviceMemoryBuffer.allocate(offLen)) { offDev =>
            var superHost: HostMemoryBuffer = null
            var iSuper = 0
            while (iSuper < n && superHost == null) {
              if (pkts(iSuper)._batchSuperHost != null) {
                superHost = pkts(iSuper)._batchSuperHost
              }
              iSuper += 1
            }
            var mOff = 0L
            var k = 0
            try {
              while (k < n) {
                val p = pkts(k)
                val len = p.dataSize
                if (len <= 0L) {
                  k += 1
                } else if (p.currentDevBuf != null) {
                  mergedDev.copyFromDeviceBufferAsync(
                    mOff, p.currentDevBuf, 0L, len, Cuda.DEFAULT_STREAM)
                  mOff += len
                  k += 1
                } else if (superHost != null &&
                    p.currentHostBuf.getAddress >= superHost.getAddress &&
                    p.currentHostBuf.getAddress + len <=
                      superHost.getAddress + superHost.getLength) {
                  // Coalesce adjacent slices inside the pre-coalesced superHost into 1 H2D DMA!
                  val startHostOff = p.currentHostBuf.getAddress - superHost.getAddress
                  var hostEndAddr = p.currentHostBuf.getAddress + len
                  var hostSpan = len
                  var nextK = k + 1
                  while (nextK < n && pkts(nextK).currentDevBuf == null &&
                      pkts(nextK).dataSize > 0L &&
                      pkts(nextK).currentHostBuf.getAddress == hostEndAddr &&
                      hostEndAddr + pkts(nextK).dataSize <=
                        superHost.getAddress + superHost.getLength) {
                    val nl = pkts(nextK).dataSize
                    hostEndAddr += nl
                    hostSpan += nl
                    nextK += 1
                  }
                  mergedDev.copyFromHostBufferAsync(
                    mOff, superHost, startHostOff, hostSpan, Cuda.DEFAULT_STREAM)
                  mOff += hostSpan
                  k = nextK
                } else {
                  // Fallback when assembleKudoNonEmpty is called directly without pre-coalescing.
                  val hb = p.currentHostBuf
                  mergedDev.copyFromHostBufferAsync(mOff, hb, 0L, len, Cuda.DEFAULT_STREAM)
                  mOff += len
                  k += 1
                }
              }
              offDev.copyFromHostBufferAsync(0L, offHost, 0L, offLen, Cuda.DEFAULT_STREAM)
            } finally {
              Cuda.DEFAULT_STREAM.sync()
            }
            withResource(KudoGpuSerializer.assembleFromDeviceRaw(schema, mergedDev, offDev)) {
              tbl => GpuColumnVector.from(tbl, sparkTypes)
            }
          }
        }
      }
    }
  }

  /**
   * Coalesce and decompress an array of pre-fetched `RapidsUcxPacket`s into GPU `ColumnarBatch`es
   * under a single `GpuSemaphore` acquisition, uploading host-resident payloads in one contiguous
   * `DeviceMemoryBuffer` and batch-decompressing compressed chunks in one `BatchDecompressor` pass.
   */
  def coalescePacketsToBatches(
      packets: Array[RapidsUcxPacket],
      sparkTypes: Array[DataType],
      codecConfigs: TableCompressionCodecConfig,
      maxDecompressBatchMemory: Long): Iterator[ColumnarBatch] = {
    if (packets.isEmpty) {
      Iterator.empty
    } else if (packets.forall(_.isKudoPacket)) {
      if (sparkTypes.isEmpty) {
        withResource(packets) { _ =>
          val rows = packets.iterator.map(_.rowCount).sum
          if (rows == 0L) {
            Iterator.empty
          } else {
            Iterator.single(new ColumnarBatch(Array.empty, Math.toIntExact(rows)))
          }
        }
      } else {
        var sawZeroRow = false
        val kept = new ArrayBuffer[RapidsUcxPacket](packets.length)
        closeOnExcept(kept) { _ =>
          var idx = 0
          try {
            while (idx < packets.length) {
              val p = packets(idx)
              if (p.rowCount <= 0L || p.dataSize <= 0L) {
                if (p.rowCount == 0L) sawZeroRow = true
                p.close()
              } else {
                kept += p
              }
              idx += 1
            }
          } catch {
            case t: Throwable =>
              while (idx < packets.length) {
                packets(idx).safeClose(t)
                idx += 1
              }
              throw t
          }
        }
        if (kept.isEmpty) {
          if (sawZeroRow) {
            Iterator.single(GpuColumnVector.emptyBatchFromTypes(sparkTypes))
          } else {
            Iterator.empty
          }
        } else {
          val keptArr = kept.toArray
          if (keptArr.exists(_.isKudoLz4)) {
            decompressHostKudoBeforeSemaphore(keptArr)
          }
          RmmRapidsRetryIterator.withRetry(
              KudoPacketsToAssemble(keptArr), splitKudoPacketsFn) {
            attempt => assembleKudoNonEmpty(attempt.packets, sparkTypes)
          }
        }
      }
    } else if (packets.length == 1 && {
      val p = packets(0)
      p.isInProcess || p.tableMeta == null || p.tableMeta.bufferMeta() == null ||
        p.tableMeta.bufferMeta().codecBufferDescrsLength() == 0
    }) {
      Iterator.single(packets(0).toColumnarBatch(sparkTypes))
    } else {
      var sawZeroRow = false
      val spillables: Array[SpillableColumnarBatch] = withResource(packets) { _ =>
        var hostBytes = 0L
        var hostCnt = 0
        var i = 0
        while (i < packets.length) {
          val p = packets(i)
          if (!p.isInProcess && p.currentDevBuf == null &&
              p.currentHostBuf != null && p.dataSize > 0L) {
            hostBytes += RapidsStreamingChunkController.alignUp(p.dataSize)
            hostCnt += 1
          }
          i += 1
        }
        if (hostCnt > 1 && hostBytes <= (768L << 20)) {
          try {
            withResource(DeviceMemoryBuffer.allocate(hostBytes)) { superDev =>
              var off = 0L
              var k = 0
              try {
                while (k < packets.length) {
                  val p = packets(k)
                  if (!p.isInProcess && p.currentDevBuf == null &&
                      p.currentHostBuf != null && p.dataSize > 0L) {
                    val hb = p.currentHostBuf
                    superDev.copyFromHostBufferAsync(off, hb, 0L, p.dataSize, Cuda.DEFAULT_STREAM)
                    off += RapidsStreamingChunkController.alignUp(p.dataSize)
                  }
                  k += 1
                }
              } finally {
                Cuda.DEFAULT_STREAM.sync()
              }
              var off2 = 0L
              var m = 0
              while (m < packets.length) {
                val p = packets(m)
                if (!p.isInProcess && p.currentDevBuf == null &&
                    p.currentHostBuf != null && p.dataSize > 0L) {
                  val dSlice = superDev.slice(off2, p.dataSize)
                  off2 += RapidsStreamingChunkController.alignUp(p.dataSize)
                  p.promoteToDeviceSlice(dSlice)
                }
                m += 1
              }
            }
          } catch {
            case _: OutOfMemoryError | NonFatal(_) =>
          }
        }
        val out = new ArrayBuffer[SpillableColumnarBatch](packets.length)
        closeOnExcept(out) { _ =>
          var idx = 0
          while (idx < packets.length) {
            val cb = packets(idx).toColumnarBatch(sparkTypes)
            if (!GpuCompressedColumnVector.isBatchCompressed(cb) && cb.numRows() == 0) {
              cb.close()
              sawZeroRow = true
            } else {
              out += closeOnExcept(cb) { b =>
                SpillableColumnarBatch(b, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
              }
            }
            idx += 1
          }
        }
        out.toArray
      }
      if (spillables.isEmpty) {
        if (sawZeroRow) {
          Iterator.single(GpuColumnVector.emptyBatchFromTypes(sparkTypes))
        } else {
          Iterator.empty
        }
      } else if (sparkTypes.isEmpty) {
        withResource(spillables) { _ =>
          val rows = spillables.iterator.map(_.numRows().toLong).sum
          Iterator.single(new ColumnarBatch(Array.empty, Math.toIntExact(rows)))
        }
      } else {
        RmmRapidsRetryIterator.withRetry(BatchesToCoalesce(spillables), splitBatchesFn) { attempt =>
          val wip = closeOnExcept(attempt.batches.safeMap(_.getColumnarBatch())) { arr =>
            val compIndices = arr.zipWithIndex.collect {
              case (cb, idx) if GpuCompressedColumnVector.isBatchCompressed(cb) => idx
            }
            if (compIndices.nonEmpty) {
              val compVecs = compIndices.map(idx =>
                arr(idx).column(0).asInstanceOf[GpuCompressedColumnVector])
              val codecId = compVecs.head.getTableMeta.bufferMeta.codecBufferDescrs(0).codec
              val codec = TableCompressionCodec.getCodec(codecId, codecConfigs)
              withResource(codec.createBatchDecompressor(
                  maxDecompressBatchMemory, Cuda.DEFAULT_STREAM)) { decomp =>
                compVecs.foreach { cv =>
                  val buf = cv.getTableBuffer
                  buf.incRefCount()
                  decomp.addBufferToDecompress(buf, cv.getTableMeta.bufferMeta)
                }
                withResource(decomp.finishAsync()) { outBufs =>
                  outBufs.zipWithIndex.foreach { case (outBuf, outIdx) =>
                    val cv = compVecs(outIdx)
                    val bIdx = compIndices(outIdx)
                    withResource(arr(bIdx)) { _ =>
                      arr(bIdx) = MetaUtils.getBatchFromMeta(
                        outBuf, MetaUtils.dropCodecs(cv.getTableMeta), sparkTypes)
                    }
                  }
                }
              }
            }
            arr
          }
          val nonEmpty = if (wip.forall(_.numRows() > 0)) {
            wip
          } else {
            val kept = wip.filter { cb =>
              if (cb.numRows() > 0) {
                true
              } else {
                cb.close()
                false
              }
            }
            if (kept.nonEmpty) kept else Array(GpuColumnVector.emptyBatchFromTypes(sparkTypes))
          }
          ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(nonEmpty, sparkTypes)
        }
      }
    }
  }
}

final case class RapidsPacketBatch(frame: StreamingFrame[RapidsUcxPacket], nextCursor: Int) {
  val packets: Array[RapidsUcxPacket] = frame.chunks.map(_.payload)
  def atEnd: Boolean = frame.atEnd
  def closeAll(): Unit = frame.close()
}

object RapidsPacketBatch {
  def end(partition: Int, cursor: Int): RapidsPacketBatch =
    RapidsPacketBatch(StreamingFrame[RapidsUcxPacket](partition, Array.empty, Array.empty,
      0L, RapidsStreamingChunkController.FRAME_HEADER_BYTES, atEnd = true), cursor)
}

trait RapidsBatchCallback {
  def onBatch(batch: RapidsPacketBatch): Unit
}

/**
 * Per-destination queue inside `RapidsUcxOutputQueue`, mirroring Velox/Rapids `UcxDestinationQueue`
 * with work-conserving adaptive super-packet coalescing:
 * - When a consumer stream is ready (`requestBatch`), immediately dispatches all currently
 *   queued chunks (1 or more, up to `MAX_BATCH_BYTES = 16 MiB`, `MAX_BATCH_CHUNKS = 128`,
 *   `MAX_META_PAYLOAD_BYTES = 192 KiB`) with zero artificial latency barrier.
 * - While an in-flight UCX DMA is active, new map slices naturally accumulate in the queue and
 *   coalesce into multi-megabyte super-packets on the next `requestBatch`.
 */
final class RapidsUcxDestinationQueue(partition: Int) {
  import RapidsUcxDestinationQueue._

  private val singleUseQueue = new ArrayDeque[RapidsUcxPacket]()
  private var singleUseUnreadBytes: Long = 0L
  private var singleUseDataBytes: Long = 0L
  private val retainedHistory = new ArrayBuffer[RapidsUcxPacket]()
  private val retainedPrefixBytes = new ArrayBuffer[Long]()
  private var retainHistoryMode = false
  private var noMoreData = false
  private var oldestUnreadNs: Long = 0L
  private val waiters = new ArrayBuffer[(Boolean, Int, RapidsBatchCallback)]()

  private[shuffle] def residentBytes: Long =
    if (retainHistoryMode) retainedPrefixBytes.lastOption.getOrElse(0L) else singleUseUnreadBytes

  private[shuffle] def hasPendingPartialWaiter: Boolean =
    waiters.nonEmpty && !noMoreData &&
      (!singleUseQueue.isEmpty || waiters.exists(_._2 < retainedHistory.length))

  private def switchToRetainModeIfNeeded(): Unit = {
    if (!retainHistoryMode) {
      retainHistoryMode = true
      while (!singleUseQueue.isEmpty) {
        val p = singleUseQueue.removeFirst()
        val prev = if (retainedPrefixBytes.isEmpty) 0L else retainedPrefixBytes.last
        retainedHistory += p
        retainedPrefixBytes += (prev + p.dataSize)
      }
      singleUseUnreadBytes = 0L
      singleUseDataBytes = 0L
    }
  }

  def enqueue(
      pkt: RapidsUcxPacket,
      retainForReplay: Boolean,
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)],
      hostTee: RapidsUcxPacket = null,
      forceFlush: Boolean = false): (Long, Long) = {
    if (retainForReplay) {
      switchToRetainModeIfNeeded()
    }
    val addedDevBytes = pkt.deviceDataSize
    if (retainHistoryMode) {
      if (oldestUnreadNs == 0L) oldestUnreadNs = System.nanoTime()
      val prev = if (retainedPrefixBytes.isEmpty) 0L else retainedPrefixBytes.last
      retainedHistory += pkt
      retainedPrefixBytes += (prev + pkt.dataSize)
    } else {
      if (singleUseQueue.isEmpty) oldestUnreadNs = System.nanoTime()
      singleUseQueue.addLast(pkt)
      singleUseUnreadBytes += pkt.residentSize
      singleUseDataBytes += pkt.dataSize
    }
    val freedDevBytes = drainWaiters(toFire, forceFlush)
    if (hostTee != null) {
      // Pending live transfers took their own device refs. Never pin that allocation
      // in the producer's history for an executor that may not start until the next job.
      retainedHistory(retainedHistory.length - 1) = hostTee
      pkt.close()
      (0L, freedDevBytes)
    } else {
      (addedDevBytes, freedDevBytes)
    }
  }

  def markNoMoreData(
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]): Long = {
    noMoreData = true
    drainWaiters(toFire, forceFlush = true)
  }

  def flushReadyOrAgedWaiters(
      nowNs: Long,
      forceAll: Boolean,
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]): Long = {
    if (waiters.isEmpty) {
      0L
    } else if (forceAll ||
        (oldestUnreadNs != 0L && (nowNs - oldestUnreadNs) >= MAX_COALESCE_HOLD_NS)) {
      drainWaiters(toFire, forceFlush = true)
    } else {
      drainWaiters(toFire, forceFlush = false)
    }
  }

  def requestBatch(
      singleUse: Boolean,
      cursor: Int,
      cb: RapidsBatchCallback,
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)],
      forceFlush: Boolean = false): Long = {
    if (!singleUse) {
      switchToRetainModeIfNeeded()
    }
    tryBuildBatch(singleUse && !retainHistoryMode, cursor, forceFlush) match {
      case Some((batch, freedBytes)) =>
        toFire += ((cb, batch))
        freedBytes
      case None =>
        if (oldestUnreadNs == 0L &&
            (!singleUseQueue.isEmpty || cursor < retainedHistory.length)) {
          oldestUnreadNs = System.nanoTime()
        }
        waiters += ((singleUse && !retainHistoryMode, cursor, cb))
        0L
    }
  }

  private def tryBuildBatch(
      useDestructive: Boolean,
      cursor: Int,
      forceFlush: Boolean): Option[(RapidsPacketBatch, Long)] = {
    var cur = cursor
    def available: Boolean =
      if (useDestructive) !singleUseQueue.isEmpty else cur < retainedHistory.length
    def head: RapidsUcxPacket =
      if (useDestructive) singleUseQueue.peekFirst() else retainedHistory(cur)
    if (!available) {
      if (noMoreData) Some((RapidsPacketBatch.end(partition, cursor), 0L)) else None
    } else {
      val (unreadBytes, unreadCount) = if (useDestructive) {
        (singleUseDataBytes, singleUseQueue.size())
      } else {
        val prev = if (cursor > 0) retainedPrefixBytes(cursor - 1) else 0L
        (retainedPrefixBytes.last - prev, retainedHistory.length - cursor)
      }
      val holdExpired = oldestUnreadNs > 0L &&
        (System.nanoTime() - oldestUnreadNs) >= MAX_COALESCE_HOLD_NS
      if (!noMoreData && !forceFlush && !holdExpired &&
          unreadBytes < MIN_COALESCE_FRAME_BYTES && unreadCount < MAX_BATCH_CHUNKS) {
        None
      } else {
        // A packed table is indivisible at the record layer. An oversized first table gets
        // its own frame; the transport can still slice the transfer without splitting rows.
        val limit = math.max(MAX_BATCH_BYTES, RapidsStreamingChunkController.alignUp(head.dataSize))
        withResource(new StreamingPartitionFrameCoalescer[RapidsUcxPacket](
            partition, limit, limit, MAX_BATCH_CHUNKS, MAX_META_PAYLOAD_BYTES)) { builder =>
          var freed = 0L
          var full: Option[StreamingFrame[RapidsUcxPacket]] = None
          while (full.isEmpty && available &&
              (cur == cursor || builder.fits(head.dataSize, head.serializedMeta.length))) {
            val packet = if (useDestructive) {
              val p = singleUseQueue.removeFirst()
              freed += p.deviceDataSize
              singleUseUnreadBytes = math.max(0L, singleUseUnreadBytes - p.residentSize)
              singleUseDataBytes = math.max(0L, singleUseDataBytes - p.dataSize)
              p
            } else head.retainCopy()
            builder.offer(StreamingPayloadChunk(packet.dataSize, packet.serializedMeta, packet)) {
              frame => full = Some(frame)
            }
            cur += 1
          }
          if (useDestructive) {
            oldestUnreadNs = if (singleUseQueue.isEmpty) 0L else System.nanoTime()
          } else {
            oldestUnreadNs = if (cur >= retainedHistory.length) 0L else System.nanoTime()
          }
          val end = noMoreData && !available
          val frame = full.map(_.copy(atEnd = end)).orElse(builder.flush(end)).get
          Some((RapidsPacketBatch(frame, cur), freed))
        }
      }
    }
  }

  private def drainWaiters(
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)],
      forceFlush: Boolean): Long = {
    if (waiters.isEmpty) {
      0L
    } else {
      var totalFreed = 0L
      val remaining = new ArrayBuffer[(Boolean, Int, RapidsBatchCallback)]()
      var i = 0
      while (i < waiters.length) {
        val (wDestructive, wCursor, wCb) = waiters(i)
        tryBuildBatch(wDestructive && !retainHistoryMode, wCursor, forceFlush) match {
          case Some((batch, freed)) =>
            totalFreed += freed
            toFire += ((wCb, batch))
          case None =>
            remaining += waiters(i)
        }
        i += 1
      }
      waiters.clear()
      waiters ++= remaining
      totalFreed
    }
  }

  def clearAndClose(
      toFire: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]): Long = {
    var freed = 0L
    while (!singleUseQueue.isEmpty) {
      val p = singleUseQueue.removeFirst()
      freed += p.deviceDataSize
      p.close()
    }
    singleUseUnreadBytes = 0L
    singleUseDataBytes = 0L
    oldestUnreadNs = 0L
    var i = 0
    while (i < retainedHistory.length) {
      val p = retainedHistory(i)
      freed += p.deviceDataSize
      p.close()
      i += 1
    }
    retainedHistory.clear()
    retainedPrefixBytes.clear()
    var w = 0
    while (w < waiters.length) {
      toFire += ((waiters(w)._3, RapidsPacketBatch.end(partition, waiters(w)._2)))
      w += 1
    }
    waiters.clear()
    noMoreData = true
    freed
  }
}

object RapidsUcxDestinationQueue {
  val MAX_BATCH_BYTES: Long = RapidsStreamingChunkController.DEFAULT_MAX_CHUNK_BYTES
  val MIN_COALESCE_FRAME_BYTES: Long =
    if (GpuDeviceManager.getMemorySize >= (80L << 30)) {
      24L << 20
    } else {
      RapidsStreamingChunkController.DEFAULT_MIN_COALESCE_FRAME_BYTES
    }
  val MAX_COALESCE_HOLD_NS: Long = 15L * 1000000L
  val IDLE_FLUSH_MS: Long = 8L
  val MAX_BATCH_CHUNKS: Int = 256
  val MAX_META_PAYLOAD_BYTES: Int = 384 * 1024
}

/**
 * Bounded per-shuffle GPU output queue on an executor, mirroring Rapids `UcxOutputQueue`, with
 * automatic overflow spill to `HostMemoryBuffer` so GPU VRAM per shuffle never exceeds
 * `maxOutputBufferBytes` even while downstream consumer stages are still acquiring slots.
 */
final class RapidsUcxOutputQueue(
    val shuffleId: Int,
    initialPartitions: Int,
    val maxOutputBufferBytes: Long) {

  private val lock = new Object()
  private val backpressureBytes: Long = if (maxOutputBufferBytes >= (12288L << 20)) {
    4096L << 20
  } else if (maxOutputBufferBytes >= (2048L << 20)) {
    (maxOutputBufferBytes * 2L) / 5L
  } else {
    math.max(1L, (maxOutputBufferBytes * 3L) / 4L)
  }
  private val continueBytes: Long = if (maxOutputBufferBytes >= (12288L << 20)) {
    2048L << 20
  } else if (maxOutputBufferBytes >= (2048L << 20)) {
    maxOutputBufferBytes / 5L
  } else {
    math.max(0L, maxOutputBufferBytes / 2L)
  }
  // Adaptive pure-producer concurrency: 8 permits for single-hop pipelined shuffles (`q1`, `q14`,
  // `q19`) to saturate NVMe/Parquet decode, stepping down to 4 permits when >= 2 pipelined
  // shuffles are active concurrently (`q5` multi-join chains) so downstream consumer joins always
  // retain half of the 8 GPU semaphore slots without sawtooth oscillation.
  private val activePureProducers = new java.util.concurrent.atomic.AtomicInteger(0)
  private val producerGateLock = new Object()
  private var queues: Array[RapidsUcxDestinationQueue] =
    Array.tabulate(math.max(1, initialPartitions))(new RapidsUcxDestinationQueue(_))
  private var expectedPartitions: Int = math.max(1, initialPartitions)
  private val connectedPartitions = new java.util.BitSet(math.max(1, initialPartitions))
  @volatile private var queuedBytes: Long = 0L
  private var pendingDeviceBytes = 0L
  private var pendingHostBytes = 0L
  private var teeBytes = 0L
  private var retainForReplay: Boolean = false
  private var activeLocalWriters: Int = 0
  private var activeLocalReaders: Int = 0
  private var lastActivityChangeNs: Long = System.nanoTime()
  private var globalAllMappersDone: Boolean = false

  private def flushActivityWindowLocked(): Unit = {
    val now = System.nanoTime()
    val dt = math.max(0L, now - lastActivityChangeNs)
    lastActivityChangeNs = now
    if (dt > 0L && (activeLocalWriters > 0 || activeLocalReaders > 0)) {
      val bothNs = if (activeLocalWriters > 0 && activeLocalReaders > 0) dt else 0L
      RapidsUcxOutputQueueManager.recordStageOverlapWindow(dt, bothNs)
    }
  }

  def beginConsumerReader(): Unit = lock.synchronized {
    if (!closed) {
      flushActivityWindowLocked()
      activeLocalReaders += 1
    }
  }

  def endConsumerReader(): Unit = lock.synchronized {
    flushActivityWindowLocked()
    activeLocalReaders = math.max(0, activeLocalReaders - 1)
  }

  private[shuffle] def syncActivityWindow(): Unit = lock.synchronized {
    if (!closed) {
      flushActivityWindowLocked()
    }
  }
  private var publishedNoMoreData: Boolean = false
  private var drainSignaled: Boolean = false
  @volatile private var closed: Boolean = false
  @volatile private var awaitingConsumerLaunchFlag: Boolean = false
  private[shuffle] val flushTimerScheduled = new AtomicBoolean(false)

  @inline private def shouldForceFlushLocked: Boolean =
    publishedNoMoreData || activeLocalWriters == 0 || queuedBytes >= continueBytes ||
      (!RapidsUcxOutputQueueManager.hasRemotePeers && expectedPartitions > 1)

  @inline private def allPartitionsConnectedLocked: Boolean =
    connectedPartitions.cardinality() >= expectedPartitions

  @inline private def refreshAwaitingFlagLocked(): Unit = {
    awaitingConsumerLaunchFlag =
      !closed && !publishedNoMoreData && activeLocalWriters > 0 && !allPartitionsConnectedLocked
  }

  def isAwaitingConsumerLaunch: Boolean = awaitingConsumerLaunchFlag

  def hasBufferedOutput: Boolean = queuedBytes > 0L

  def isOverContinueThreshold: Boolean = queuedBytes > continueBytes

  private def ensurePartitionsLocked(minParts: Int): Unit = {
    if (minParts > expectedPartitions) {
      expectedPartitions = minParts
    }
    if (minParts > queues.length) {
      val grown = new Array[RapidsUcxDestinationQueue](minParts)
      System.arraycopy(queues, 0, grown, 0, queues.length)
      var i = queues.length
      while (i < minParts) {
        grown(i) = new RapidsUcxDestinationQueue(i)
        if (publishedNoMoreData) {
          val dummy = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
          grown(i).markNoMoreData(dummy)
        }
        i += 1
      }
      queues = grown
    }
    refreshAwaitingFlagLocked()
  }

  def isWideShuffle: Boolean =
    !closed && !publishedNoMoreData && expectedPartitions >= 16

  def isActivelyWritingWideShuffle: Boolean =
    !closed && !publishedNoMoreData && activeLocalWriters > 0 && expectedPartitions >= 16

  @inline private def currentPureProducerLimit: Int = {
    RapidsUcxOutputQueueManager.maxPureProducersPerExecutor(
      Option(SparkEnv.get).map(_.conf),
      RapidsUcxOutputQueueManager.activeWideShuffleCount)
  }

  private def tryAcquireAdaptiveProducer(): Boolean = producerGateLock.synchronized {
    val cur = activePureProducers.get()
    if (cur < currentPureProducerLimit) {
      activePureProducers.incrementAndGet()
      true
    } else {
      false
    }
  }

  def acquirePureProducerPermit(context: TaskContext, beforeWait: () => Unit): Boolean = {
    if (closed) {
      false
    } else {
      if (!tryAcquireAdaptiveProducer()) {
        beforeWait()
        producerGateLock.synchronized {
          while (!tryAcquireAdaptiveProducer()) {
            if (closed || (context != null && context.isInterrupted())) {
              throw new InterruptedException("Interrupted while waiting for Rapids producer gate")
            }
            TaskRegistryTracker.withRmmPoolWait { producerGateLock.wait(25L) }
          }
        }
      }
      true
    }
  }

  def releasePureProducerPermit(): Unit = producerGateLock.synchronized {
    activePureProducers.decrementAndGet()
    producerGateLock.notifyAll()
  }

  def beginLocalWriter(
      numPartitions: Int,
      isSingleUse: Boolean,
      context: TaskContext): Unit = lock.synchronized {
    if (context == null || !context.isInterrupted()) {
      ensurePartitionsLocked(numPartitions)
      if (!isSingleUse) {
        retainForReplay = true
      }
      flushActivityWindowLocked()
      activeLocalWriters += 1
      refreshAwaitingFlagLocked()
    } else {
      throw new InterruptedException("Interrupted before starting Rapids UCX writer")
    }
  }

  def endLocalWriter(): Unit = {
    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    lock.synchronized {
      flushActivityWindowLocked()
      activeLocalWriters = math.max(0, activeLocalWriters - 1)
      if (activeLocalWriters == 0 && !publishedNoMoreData) {
        var freed = 0L
        var i = 0
        if (globalAllMappersDone) {
          publishedNoMoreData = true
          while (i < queues.length) {
            freed += queues(i).markNoMoreData(toFire)
            i += 1
          }
        } else {
          val nowNs = System.nanoTime()
          while (i < queues.length) {
            freed += queues(i).flushReadyOrAgedWaiters(nowNs, forceAll = true, toFire)
            i += 1
          }
        }
        queuedBytes = math.max(0L, queuedBytes - freed)
      }
      refreshAwaitingFlagLocked()
      lock.notifyAll()
    }
    fireCallbacks(toFire)
  }

  private def computeEffectiveDevCap(
      tee: Boolean,
      isSingleUse: Boolean,
      spillLateReaders: Boolean,
      deviceBudget: Long): Long = {
    if (!tee && isSingleUse && RapidsUcxOutputQueueManager.hasRemotePeers) {
      val peerCap = if (spillLateReaders) 512L << 20 else 3584L << 20
      math.min(peerCap, math.min(deviceBudget, maxOutputBufferBytes))
    } else {
      math.min(deviceBudget, maxOutputBufferBytes)
    }
  }

  def enqueueBatch(
      partIds: Array[Int],
      packets: Array[RapidsUcxPacket],
      isSingleUse: Boolean,
      hostBudget: Long = Long.MaxValue,
      tee: Boolean = false,
      deviceBudget: Long = Long.MaxValue,
      fenceDeviceWrites: Boolean = false,
      spillLateReaders: Boolean = false,
      allowDiskOverflow: Boolean = false,
      preReservedDeviceBytes: Long = 0L): Unit = {
    val toSpill = new ArrayBuffer[RapidsUcxPacket]()
    require(!tee || (!isSingleUse && hostBudget != Long.MaxValue))
    var directToDisk = false
    var preferUncompressedHost = false
    var deviceReservation = 0L
    var hostReservation = 0L
    lock.synchronized {
      if (preReservedDeviceBytes > 0L) {
        pendingDeviceBytes = math.max(0L, pendingDeviceBytes - preReservedDeviceBytes)
      }
      if (closed && tee) {
        throw new PipelinedGroupLostException(shuffleId, "replay queue closed")
      }
      if (!closed) {
        if (!isSingleUse) {
          retainForReplay = true
        }
        var projected = queuedBytes + pendingDeviceBytes
        val effectiveDevCap =
          computeEffectiveDevCap(tee, isSingleUse, spillLateReaders, deviceBudget)
        var sIdx = 0
        while (sIdx < packets.length) {
          val pkt = packets(sIdx)
          // Strictly cap GPU RMM residency per shuffle; on multi-peer or wave-deferred shuffles,
          // spill early into contiguous host memory (uncompressed when host RAM fits, else LZ4).
          if (tee) {
            hostReservation += pkt.replayBytes
          } else if (!pkt.isInProcess && pkt.deviceDataSize > 0L &&
              projected + pkt.deviceDataSize > effectiveDevCap) {
            toSpill += pkt
            hostReservation += pkt.deviceDataSize
          } else {
            projected += pkt.deviceDataSize
            deviceReservation += pkt.deviceDataSize
          }
          sIdx += 1
        }
        if (hostReservation > 0) {
          val resident = if (tee) teeBytes else {
            queues.iterator.map(_.residentBytes).sum - queuedBytes
          }
          val remainingBudget = hostBudget - resident - pendingHostBytes
          if (hostReservation > remainingBudget) {
            if ((spillLateReaders || allowDiskOverflow) &&
                isSingleUse && !retainForReplay && !tee) {
              directToDisk = true
              hostReservation = 0L
            } else {
              throw new PipelinedGroupLostException(shuffleId, "host staging budget exhausted")
            }
          } else if (!tee && !RapidsUcxOutputQueueManager.hasRemotePeers) {
            val minHeadroom = RapidsUcxOutputQueueManager.uncompressedHostMinHeadroomBytes
            val neededHeadroom = math.max(hostReservation * 2L, minHeadroom)
            preferUncompressedHost = remainingBudget >= neededHeadroom &&
              HostAlloc.availableHostBytes() >= neededHeadroom
          }
        }
        pendingDeviceBytes += deviceReservation
        pendingHostBytes += hostReservation
      }
    }
    val history = if (tee) new ArrayBuffer[RapidsUcxPacket](packets.length) else null
    try {
      if (tee) {
        packets.foreach(p => history += p.retainCopy())
        RapidsUcxPacket.spillBatchToHost(history)
      }
      if (toSpill.nonEmpty) {
        // Batch D2H into contiguous host memory (uncompressed when host RAM fits, else LZ4);
        // only flush host slices to disk if resident bytes still exceed hostBudget.
        try {
          RapidsUcxPacket.spillBatchToHost(
            toSpill,
            if (isSingleUse && !directToDisk) Some(shuffleId) else None,
            preferUncompressedHost = preferUncompressedHost && !directToDisk)
          if (directToDisk) {
            val compressedBytes = toSpill.iterator.map(_.residentSize).sum
            val mustWriteDisk = lock.synchronized {
              val residentNow = queues.iterator.map(_.residentBytes).sum - queuedBytes
              compressedBytes > hostBudget - residentNow - pendingHostBytes
            }
            if (mustWriteDisk) {
              toSpill.foreach(_.stageOnDisk())
            }
          }
        } catch {
          case _: PipelinedGroupLostException
              if (spillLateReaders || allowDiskOverflow) &&
                isSingleUse && !retainForReplay && !tee =>
            toSpill.foreach(_.stageOnDisk())
            lock.synchronized {
              pendingHostBytes -= hostReservation
              hostReservation = 0L
            }
        }
      } else if (fenceDeviceWrites && !tee) {
        // A batched spill already fences all preceding writes on this stream.
        Cuda.DEFAULT_STREAM.sync()
      }
    } catch {
      case t: Throwable =>
        lock.synchronized {
          pendingDeviceBytes -= deviceReservation
          pendingHostBytes -= hostReservation
        }
        if (tee) history.foreach(_.close())
        throw t
    }

    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    var scheduleTimer = false
    var notifyDrainOpt: Option[Boolean] = None
    lock.synchronized {
      pendingDeviceBytes -= deviceReservation
      pendingHostBytes -= hostReservation
      if (closed) {
        packets.foreach(_.close())
        if (tee) history.foreach(_.close())
      } else {
        if (!isSingleUse) {
          retainForReplay = true
        }
        if (tee) teeBytes += hostReservation
        val forceNow = shouldForceFlushLocked
        var idx = 0
        while (idx < partIds.length) {
          val pid = partIds(idx)
          val pkt = packets(idx)
          ensurePartitionsLocked(pid + 1)
          val (added, freed) = queues(pid).enqueue(pkt, retainForReplay, toFire,
            if (tee) history(idx) else null,
            forceFlush = forceNow || (queuedBytes + pkt.deviceDataSize) >= continueBytes)
          queuedBytes = math.max(0L, queuedBytes + added - freed)
          if (queues(pid).hasPendingPartialWaiter) {
            scheduleTimer = true
          }
          idx += 1
        }
        if (!drainSignaled &&
            queuedBytes >= RapidsUcxOutputQueueManager.consumerDrainWatermarkBytes) {
          drainSignaled = true
          notifyDrainOpt = Some(true)
        }
        if (queuedBytes <= continueBytes) {
          lock.notifyAll()
        }
      }
    }
    notifyDrainOpt.foreach(n => RapidsUcxOutputQueueManager.notifyDrainState(shuffleId, n))
    if (scheduleTimer) {
      RapidsUcxOutputQueueManager.scheduleIdleFlush(this)
    }
    fireCallbacks(toFire)
  }

  def awaitCapacityIfOverloaded(
      context: TaskContext,
      beforeWait: () => Unit,
      liveConsumersExpected: Boolean = false,
      incomingDeviceBytes: Long = 0L,
      deviceBudget: Long = Long.MaxValue): Long = {
    lock.synchronized {
      var startupWaitMs = 0L
      val effectiveCap = computeEffectiveDevCap(
        tee = false,
        isSingleUse = true,
        spillLateReaders = !liveConsumersExpected,
        deviceBudget = deviceBudget)
      val effBackpressure = math.min(backpressureBytes, math.max(1L, effectiveCap / 2L))
      val effContinue = math.min(continueBytes, math.max(0L, effectiveCap / 4L))
      def canDrain: Boolean = !closed && !retainForReplay && (
        (allPartitionsConnectedLocked && RapidsUcxOutputQueueManager.allActiveOutputsConnected) ||
          (liveConsumersExpected && startupWaitMs < 15000L)
      )
      def needsThrottle: Boolean =
        (queuedBytes + pendingDeviceBytes) >= effBackpressure ||
          (liveConsumersExpected && (queuedBytes + pendingDeviceBytes) > 0L &&
            queuedBytes + pendingDeviceBytes + incomingDeviceBytes > effectiveCap)
      def stillOverloaded: Boolean =
        (queuedBytes + pendingDeviceBytes) > effContinue ||
          (liveConsumersExpected && (queuedBytes + pendingDeviceBytes) > 0L &&
            queuedBytes + pendingDeviceBytes + incomingDeviceBytes > effectiveCap)
      if (needsThrottle && canDrain) {
        beforeWait()
        while (stillOverloaded && canDrain) {
          if (context != null && context.isInterrupted()) {
            throw new InterruptedException("Interrupted while waiting on Rapids UCX output queue")
          }
          val t0 = System.currentTimeMillis()
          RmmSpark.currentThreadStartRetryBlock()
          try {
            lock.wait(25L)
          } finally {
            RmmSpark.currentThreadEndRetryBlock()
          }
          if (!allPartitionsConnectedLocked) {
            startupWaitMs += math.max(1L, System.currentTimeMillis() - t0)
          }
        }
      }
      if (!closed && incomingDeviceBytes > 0L &&
          queuedBytes + pendingDeviceBytes + incomingDeviceBytes <= effectiveCap) {
        pendingDeviceBytes += incomingDeviceBytes
        incomingDeviceBytes
      } else {
        0L
      }
    }
  }

  def requestBatch(reduceId: Int, singleUse: Boolean, cursor: Int,
      cb: RapidsBatchCallback): Unit = {
    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    var scheduleTimer = false
    var notifyDrainOpt: Option[Boolean] = None
    lock.synchronized {
      if (closed) {
        toFire += ((cb, RapidsPacketBatch.end(reduceId, cursor)))
      } else {
        ensurePartitionsLocked(reduceId + 1)
        connectedPartitions.set(reduceId)
        refreshAwaitingFlagLocked()
        if (!singleUse) {
          retainForReplay = true
        }
        val freed = queues(reduceId).requestBatch(
          singleUse && !retainForReplay, cursor, cb, toFire, forceFlush = shouldForceFlushLocked)
        if (freed > 0L) {
          queuedBytes = math.max(0L, queuedBytes - freed)
          if (drainSignaled &&
              queuedBytes < RapidsUcxOutputQueueManager.consumerDrainWatermarkBytes / 2) {
            drainSignaled = false
            notifyDrainOpt = Some(false)
          }
          if (queuedBytes <= continueBytes) {
            lock.notifyAll()
          }
        }
        if (queues(reduceId).hasPendingPartialWaiter) {
          scheduleTimer = true
        }
      }
    }
    notifyDrainOpt.foreach(n => RapidsUcxOutputQueueManager.notifyDrainState(shuffleId, n))
    if (scheduleTimer) {
      RapidsUcxOutputQueueManager.scheduleIdleFlush(this)
    }
    fireCallbacks(toFire)
  }

  private[shuffle] def flushIdleWaiters(): Boolean = {
    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    var hasRemaining = false
    lock.synchronized {
      if (!closed && !publishedNoMoreData) {
        val nowNs = System.nanoTime()
        val forceAll = shouldForceFlushLocked
        var freed = 0L
        var i = 0
        while (i < queues.length) {
          freed += queues(i).flushReadyOrAgedWaiters(nowNs, forceAll, toFire)
          if (queues(i).hasPendingPartialWaiter) {
            hasRemaining = true
          }
          i += 1
        }
        if (freed > 0L) {
          queuedBytes = math.max(0L, queuedBytes - freed)
          if (queuedBytes <= continueBytes) {
            lock.notifyAll()
          }
        }
      }
    }
    if (toFire.nonEmpty) fireCallbacks(toFire)
    hasRemaining
  }

  def markGlobalAllMappersDone(numPartitions: Int): Unit = {
    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    lock.synchronized {
      ensurePartitionsLocked(numPartitions)
      globalAllMappersDone = true
      if (activeLocalWriters == 0 && !publishedNoMoreData) {
        publishedNoMoreData = true
        var freed = 0L
        var i = 0
        while (i < queues.length) {
          freed += queues(i).markNoMoreData(toFire)
          i += 1
        }
        queuedBytes = math.max(0L, queuedBytes - freed)
      }
      refreshAwaitingFlagLocked()
      lock.notifyAll()
    }
    fireCallbacks(toFire)
  }

  def closeAndRelease(): Unit = {
    val toFire = new ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]()
    lock.synchronized {
      if (!closed) {
        flushActivityWindowLocked()
        activeLocalWriters = 0
        activeLocalReaders = 0
        closed = true
        awaitingConsumerLaunchFlag = false
        var i = 0
        while (i < queues.length) {
          queues(i).clearAndClose(toFire)
          i += 1
        }
        queuedBytes = 0L
        lock.notifyAll()
      }
    }
    fireCallbacks(toFire)
  }

  private def fireCallbacks(items: ArrayBuffer[(RapidsBatchCallback, RapidsPacketBatch)]): Unit = {
    var i = 0
    while (i < items.length) {
      val (cb, batch) = items(i)
      try {
        cb.onBatch(batch)
      } catch {
        case NonFatal(_) =>
          batch.closeAll()
      }
      i += 1
    }
  }
}

object RapidsUcxOutputQueueManager extends Logging {
  val DEFAULT_MAX_OUTPUT_BUFFER_BYTES: Long = 1536L * 1024L * 1024L

  @volatile private var _hasRemotePeers: Boolean = false

  def hasRemotePeers: Boolean = _hasRemotePeers

  def setHasRemotePeers(value: Boolean): Unit = {
    _hasRemotePeers = value
  }

  private val LocalMasterCoresRegex = """local\[(\d+)(?:,\s*\d+)?\]""".r

  def executorTaskSlotCapacity(conf: SparkConf): Int = {
    val taskCpus = math.max(1, conf.getInt("spark.task.cpus", 1))
    val cores = conf.getOption("spark.executor.cores")
      .flatMap(s => scala.util.Try(s.trim.toInt).toOption)
      .filter(_ > 0)
      .getOrElse {
        conf.get("spark.master", "") match {
          case LocalMasterCoresRegex(n) =>
            val parsed = scala.util.Try(n.toInt)
              .getOrElse(Runtime.getRuntime.availableProcessors())
            math.max(1, parsed)
          case _ =>
            math.max(1, Runtime.getRuntime.availableProcessors())
        }
      }
    math.max(1, cores / taskCpus)
  }

  def maxPureProducersPerExecutor(
      confOpt: Option[SparkConf],
      activeWideShuffles: Int): Int = {
    val configuredOpt = confOpt.flatMap { conf =>
      RapidsConf.getOption(conf, RapidsConf.PIPELINED_SHUFFLE_MAX_PURE_PRODUCERS_PER_EXECUTOR.key)
        .flatMap(s => scala.util.Try(s.trim.toInt).toOption)
        .filter(_ > 0)
    }
    configuredOpt match {
      case Some(explicitCap) =>
        if (activeWideShuffles >= 2) math.max(1, (explicitCap + 1) / 2) else explicitCap
      case None =>
        val slots = confOpt.map(executorTaskSlotCapacity).getOrElse(8)
        if (activeWideShuffles >= 2) {
          math.max(4, slots / 2)
        } else {
          slots
        }
    }
  }

  private def defaultRuntimeMaxOutputBytes: Long = {
    val devMem = GpuDeviceManager.getMemorySize
    if (devMem >= (80L << 30)) {
      28672L * 1024L * 1024L
    } else if (devMem >= (24L << 30)) {
      3584L * 1024L * 1024L
    } else {
      DEFAULT_MAX_OUTPUT_BUFFER_BYTES
    }
  }

  private val totalDeviceDirectBytesCounter = new java.util.concurrent.atomic.AtomicLong(0L)
  private val totalHostSpilledPacketBytesCounter = new java.util.concurrent.atomic.AtomicLong(0L)
  private val totalGroupActiveNsCounter = new java.util.concurrent.atomic.AtomicLong(0L)
  private val totalOverlapActiveNsCounter = new java.util.concurrent.atomic.AtomicLong(0L)

  def recordDeviceDirectBytes(bytes: Long): Unit = {
    if (bytes > 0L) totalDeviceDirectBytesCounter.addAndGet(bytes)
  }

  def recordHostSpilledPacketBytes(bytes: Long): Unit = {
    if (bytes > 0L) totalHostSpilledPacketBytesCounter.addAndGet(bytes)
  }

  def recordStageOverlapWindow(activeNs: Long, overlapNs: Long): Unit = {
    if (activeNs > 0L) totalGroupActiveNsCounter.addAndGet(activeNs)
    if (overlapNs > 0L) totalOverlapActiveNsCounter.addAndGet(overlapNs)
  }

  def resetAuditMetrics(): Unit = {
    totalDeviceDirectBytesCounter.set(0L)
    totalHostSpilledPacketBytesCounter.set(0L)
    totalGroupActiveNsCounter.set(0L)
    totalOverlapActiveNsCounter.set(0L)
  }

  def auditMetricsSnapshot(): (Long, Long, Long, Long) = {
    val it = queues.values().iterator()
    while (it.hasNext) {
      val q = it.next()
      q.syncActivityWindow()
    }
    (
      totalDeviceDirectBytesCounter.get(),
      totalHostSpilledPacketBytesCounter.get(),
      totalGroupActiveNsCounter.get(),
      totalOverlapActiveNsCounter.get()
    )
  }

  def beginConsumerReader(shuffleId: Int): Unit = {
    val q = queues.get(shuffleId)
    if (q != null) q.beginConsumerReader()
  }

  def endConsumerReader(shuffleId: Int): Unit = {
    val q = queues.get(shuffleId)
    if (q != null) q.endConsumerReader()
  }

  private val queues = new ConcurrentHashMap[Int, RapidsUcxOutputQueue]()
  private val completedShuffles = new ConcurrentHashMap[Int, Integer]()
  private val removedShuffles = ConcurrentHashMap.newKeySet[Int]()
  @volatile private var drainStateListener: (Int, Boolean) => Unit = (_, _) => ()

  def setDrainStateListener(fn: (Int, Boolean) => Unit): Unit = {
    drainStateListener = if (fn != null) fn else (_, _) => ()
  }

  private[shuffle] def notifyDrainState(shuffleId: Int, needed: Boolean): Unit = {
    try {
      drainStateListener(shuffleId, needed)
    } catch {
      case NonFatal(_) =>
    }
  }

  private[shuffle] def uncompressedHostMinHeadroomBytes: Long = {
    Option(org.apache.spark.SparkEnv.get)
      .flatMap(e => RapidsConf.getOption(
        e.conf, RapidsConf.PIPELINED_SHUFFLE_UNCOMPRESSED_HOST_MIN_HEADROOM_BYTES.key))
      .flatMap(s => scala.util.Try(
        org.apache.spark.network.util.JavaUtils.byteStringAsBytes(s.trim)).toOption)
      .getOrElse(2L << 30)
  }

  private[shuffle] def consumerDrainWatermarkBytes: Long = {
    Option(org.apache.spark.SparkEnv.get)
      .flatMap(e => RapidsConf.getOption(
        e.conf, RapidsConf.PIPELINED_SHUFFLE_CONSUMER_DRAIN_WATERMARK_BYTES.key))
      .flatMap(s => scala.util.Try(
        org.apache.spark.network.util.JavaUtils.byteStringAsBytes(s.trim)).toOption)
      .getOrElse(4L << 30)
  }
  private val idleFlusher = java.util.concurrent.Executors.newSingleThreadScheduledExecutor(
    new java.util.concurrent.ThreadFactory {
      override def newThread(r: Runnable): Thread = {
        val t = new Thread(r, "rapids-ucx-frame-coalesce-flusher")
        t.setDaemon(true)
        t
      }
    })

  private[shuffle] def scheduleIdleFlush(q: RapidsUcxOutputQueue): Unit = {
    if (q.flushTimerScheduled.compareAndSet(false, true)) {
      idleFlusher.schedule(new Runnable {
        override def run(): Unit = {
          q.flushTimerScheduled.set(false)
          try {
            if (q.flushIdleWaiters()) {
              scheduleIdleFlush(q)
            }
          } catch {
            case NonFatal(_) =>
          }
        }
      }, RapidsUcxDestinationQueue.IDLE_FLUSH_MS, java.util.concurrent.TimeUnit.MILLISECONDS)
    }
  }

  def activeWideShuffleCount: Int = {
    var cnt = 0
    val it = queues.values().iterator()
    while (it.hasNext) {
      if (it.next().isActivelyWritingWideShuffle) {
        cnt += 1
      }
    }
    cnt
  }

  def hasMultipleActiveWideShuffles: Boolean = activeWideShuffleCount >= 2

  def allActiveOutputsConnected: Boolean = {
    val it = queues.values().iterator()
    var allConnected = true
    while (it.hasNext && allConnected) {
      if (it.next().isAwaitingConsumerLaunch) {
        allConnected = false
      }
    }
    allConnected
  }

  def prepareShuffle(shuffleId: Int, numPartitions: Int): RapidsUcxOutputQueue = {
    removedShuffles.remove(shuffleId)
    getOrCreate(shuffleId, numPartitions)
  }

  def getOrCreate(
      shuffleId: Int,
      numPartitions: Int,
      maxOutputBytes: Long = defaultRuntimeMaxOutputBytes): RapidsUcxOutputQueue = {
    val q = queues.computeIfAbsent(shuffleId, _ => {
      new RapidsUcxOutputQueue(shuffleId, math.max(1, numPartitions), maxOutputBytes)
    })
    if (removedShuffles.contains(shuffleId)) {
      queues.remove(shuffleId, q)
      q.closeAndRelease()
    } else {
      val doneParts = completedShuffles.get(shuffleId)
      if (doneParts != null) {
        q.markGlobalAllMappersDone(math.max(numPartitions, doneParts.intValue()))
      }
    }
    q
  }

  def markAllMappersDone(shuffleId: Int, numPartitions: Int): Unit = {
    if (!removedShuffles.contains(shuffleId)) {
      completedShuffles.put(shuffleId, Integer.valueOf(numPartitions))
      val q = getOrCreate(shuffleId, numPartitions)
      q.markGlobalAllMappersDone(numPartitions)
    }
  }

  def unregisterShuffle(shuffleId: Int): Boolean = {
    removedShuffles.add(shuffleId)
    completedShuffles.remove(shuffleId)
    notifyDrainState(shuffleId, needed = false)
    val removed = queues.remove(shuffleId)
    if (removed != null) {
      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
      removed.closeAndRelease()
      true
    } else {
      false
    }
  }

  def clearAll(): Unit = {
    _hasRemotePeers = false
    val it = queues.entrySet().iterator()
    while (it.hasNext) {
      val entry = it.next()
      it.remove()
      try {
        entry.getValue.closeAndRelease()
      } catch {
        case NonFatal(_) =>
      }
    }
    completedShuffles.clear()
    removedShuffles.clear()
  }
}

trait RapidsExchangeSourceHandle extends AutoCloseable {
  def resumeFromBackpressure(): Unit
}

/**
 * Consumer-side bounded prefetch queue per reduce task. Register paused sources under
 * the queue lock so consumer wakeups cannot race with source backpressure.
 */
object RapidsUcxExchangeQueue {
  val DefaultCreditBytes: Long = 104L * 1024L * 1024L

  def runtimeCreditBytes: Long = {
    val devMem = GpuDeviceManager.getMemorySize
    if (devMem >= (80L << 30)) 384L * 1024L * 1024L else DefaultCreditBytes
  }
}

final class RapidsUcxExchangeQueue(
    val shuffleId: Int = -1,
    val highWaterMark: Int = 256,
    val lowWaterMark: Int = 128,
    val maxInFlightBytes: Long = RapidsUcxExchangeQueue.runtimeCreditBytes) extends AutoCloseable {

  private val resumeBytesThreshold: Long = (maxInFlightBytes * 3L) / 4L
  private val lock = new Object()
  private val queue = new ArrayDeque[RapidsUcxPacket]()
  private val sources = new ArrayBuffer[RapidsExchangeSourceHandle]()
  private val pausedSources = new java.util.LinkedHashSet[RapidsExchangeSourceHandle]()
  private var queuedBytes: Long = 0L
  private var pendingRecvBytes: Long = 0L
  private var expectedSources: Int = 0
  private var completedSources: Int = 0
  private var noMoreSources: Boolean = false
  private var closed: Boolean = false
  private var errorMsg: String = _
  @volatile private var onStateChangeListener: () => Unit = _

  def setOnStateChangeListener(fn: () => Unit): Unit = {
    onStateChangeListener = fn
  }

  private def notifyStateChange(): Unit = {
    val fn = onStateChangeListener
    if (fn != null) {
      fn()
    }
  }

  def registerSource(src: RapidsExchangeSourceHandle): Unit = lock.synchronized {
    sources += src
    expectedSources += 1
  }

  def markNoMoreSources(): Unit = {
    lock.synchronized {
      noMoreSources = true
      lock.notifyAll()
    }
    notifyStateChange()
  }

  private def popPausedSourcesLocked(): Array[RapidsExchangeSourceHandle] = {
    if (pausedSources.isEmpty) {
      null
    } else {
      val arr = pausedSources.toArray(new Array[RapidsExchangeSourceHandle](pausedSources.size()))
      pausedSources.clear()
      arr
    }
  }

  def acquireFetchPermit(src: RapidsExchangeSourceHandle): Boolean = lock.synchronized {
    if (closed) {
      false
    } else if (queue.isEmpty ||
        (queue.size() < highWaterMark && (queuedBytes + pendingRecvBytes) < maxInFlightBytes)) {
      true
    } else {
      pausedSources.add(src)
      false
    }
  }

  def tryReserveReceive(src: RapidsExchangeSourceHandle, bytes: Long): Boolean = lock.synchronized {
    if (closed) {
      false
    } else if ((queuedBytes + pendingRecvBytes) == 0L ||
        (queuedBytes + pendingRecvBytes + bytes) <= maxInFlightBytes) {
      pendingRecvBytes += bytes
      true
    } else {
      pausedSources.add(src)
      false
    }
  }

  def releaseReservedReceive(bytes: Long): Unit = lock.synchronized {
    if (bytes > 0L) {
      pendingRecvBytes = math.max(0L, pendingRecvBytes - bytes)
    }
  }

  def enqueueBatch(
      packets: Array[RapidsUcxPacket],
      atEnd: Boolean,
      reservedBytes: Long): Unit = {
    lock.synchronized {
      if (reservedBytes > 0L) {
        pendingRecvBytes = math.max(0L, pendingRecvBytes - reservedBytes)
      }
      if (closed) {
        var i = 0
        while (i < packets.length) {
          packets(i).close()
          i += 1
        }
      } else {
        var i = 0
        while (i < packets.length) {
          val pkt = packets(i)
          if (!pkt.atEnd) {
            queue.addLast(pkt)
            queuedBytes += pkt.dataSize
          }
          i += 1
        }
        if (atEnd) {
          completedSources += 1
        }
        lock.notifyAll()
      }
    }
    notifyStateChange()
  }

  def fail(msg: String): Unit = {
    lock.synchronized {
      if (errorMsg == null) {
        errorMsg = msg
      }
      lock.notifyAll()
    }
    notifyStateChange()
  }

  /**
   * Non-blocking drain of up to `maxPackets` currently queued packets, returning
   * `(drainedPackets, isExhausted)` and resuming any backpressured sources outside the lock.
   */
  def drainAvailableNonBlocking(maxPackets: Int): (Array[RapidsUcxPacket], Boolean) = {
    val out = new ArrayBuffer[RapidsUcxPacket](math.min(maxPackets, 16))
    var toResume: Array[RapidsExchangeSourceHandle] = null
    var exhausted = false
    lock.synchronized {
      if (errorMsg != null) {
        throw new PipelinedGroupLostException(shuffleId, errorMsg)
      } else if (closed) {
        exhausted = true
      } else {
        while (!queue.isEmpty && out.length < maxPackets) {
          val pkt = queue.removeFirst()
          queuedBytes = math.max(0L, queuedBytes - pkt.dataSize)
          out += pkt
        }
        if (queue.isEmpty ||
            (queue.size() <= lowWaterMark &&
              (queuedBytes + pendingRecvBytes) <= resumeBytesThreshold)) {
          toResume = popPausedSourcesLocked()
        }
        if (queue.isEmpty && noMoreSources && completedSources >= expectedSources) {
          exhausted = true
        }
      }
    }
    if (toResume != null) {
      var i = 0
      while (i < toResume.length) {
        toResume(i).resumeFromBackpressure()
        i += 1
      }
    }
    (if (out.isEmpty) RapidsUcxPacket.EMPTY_ARRAY else out.toArray, exhausted)
  }

  def pollNext(context: TaskContext, timeoutMs: Long,
      beforeWait: () => Unit = () => ()): (Option[RapidsUcxPacket], Long) = {
    var waitedMs = 0L
    var result: Option[RapidsUcxPacket] = None
    var toResume: Array[RapidsExchangeSourceHandle] = null
    var done = false

    while (!done) {
      var needWait = false
      lock.synchronized {
        if (errorMsg != null) {
          throw new PipelinedGroupLostException(shuffleId, errorMsg)
        } else if (closed) {
          result = None
          done = true
        } else if (!queue.isEmpty) {
          val pkt = queue.removeFirst()
          queuedBytes = math.max(0L, queuedBytes - pkt.dataSize)
          if (queue.isEmpty ||
              (queue.size() <= lowWaterMark &&
                (queuedBytes + pendingRecvBytes) <= resumeBytesThreshold)) {
            toResume = popPausedSourcesLocked()
          }
          result = Some(pkt)
          done = true
        } else if (noMoreSources && completedSources >= expectedSources) {
          result = None
          done = true
        } else {
          toResume = popPausedSourcesLocked()
          needWait = true
        }
      }

      if (toResume != null) {
        var i = 0
        while (i < toResume.length) {
          toResume(i).resumeFromBackpressure()
          i += 1
        }
        toResume = null
      }

      if (needWait) {
        beforeWait()
        val start = System.currentTimeMillis()
        def waitStep(): Unit = lock.synchronized {
          if (errorMsg == null && !closed && queue.isEmpty &&
              !(noMoreSources && completedSources >= expectedSources)) {
            lock.wait(5L)
          }
        }
        if (context != null) {
          RmmSpark.currentThreadStartRetryBlock()
          try {
            waitStep()
          } finally {
            RmmSpark.currentThreadEndRetryBlock()
          }
        } else {
          waitStep()
        }
        val elapsed = math.max(0L, System.currentTimeMillis() - start)
        waitedMs += elapsed
        if (context != null && context.isInterrupted()) {
          throw new InterruptedException("Task interrupted waiting on Rapids UCX exchange queue")
        }
        if (waitedMs > timeoutMs) {
          throw new PipelinedGroupLostException(shuffleId,
            s"Rapids UCX exchange timed out after ${waitedMs}ms " +
              s"(completedSources=$completedSources/$expectedSources)")
        }
      }
    }
    (result, waitedMs)
  }

  /**
   * Drain all currently queued packets (up to `maxPackets`) in a single lock acquisition without
   * artificial delay, notifying the reader only when waiting on an empty queue.
   */
  def pollAvailable(
      context: TaskContext,
      maxPackets: Int,
      timeoutMs: Long,
      beforeWait: () => Unit = () => ()): (Array[RapidsUcxPacket], Long) = {
    var waitedMs = 0L
    val out = new ArrayBuffer[RapidsUcxPacket](16)
    var done = false

    try {
      while (!done) {
        var toResume: Array[RapidsExchangeSourceHandle] = null
        var needEmptyWait = false

        lock.synchronized {
          if (errorMsg != null) {
          throw new PipelinedGroupLostException(shuffleId, errorMsg)
          } else if (closed) {
            done = true
          } else if (!queue.isEmpty) {
            while (!queue.isEmpty && out.length < maxPackets) {
              val pkt = queue.removeFirst()
              queuedBytes = math.max(0L, queuedBytes - pkt.dataSize)
              out += pkt
            }
            if (queue.isEmpty ||
                (queue.size() <= lowWaterMark &&
                  (queuedBytes + pendingRecvBytes) <= resumeBytesThreshold)) {
              toResume = popPausedSourcesLocked()
            }
            done = true
          } else if (noMoreSources && completedSources >= expectedSources) {
            done = true
          } else {
            toResume = popPausedSourcesLocked()
            needEmptyWait = true
          }
        }

        if (toResume != null) {
          var i = 0
          while (i < toResume.length) {
            toResume(i).resumeFromBackpressure()
            i += 1
          }
        }

        if (needEmptyWait) {
          beforeWait()
          val start = System.currentTimeMillis()
          def waitStep(): Unit = lock.synchronized {
            if (errorMsg == null && !closed && queue.isEmpty &&
                !(noMoreSources && completedSources >= expectedSources)) {
              lock.wait(5L)
            }
          }
          if (context != null) {
            RmmSpark.currentThreadStartRetryBlock()
            try {
              waitStep()
            } finally {
              RmmSpark.currentThreadEndRetryBlock()
            }
          } else {
            waitStep()
          }
          val elapsed = math.max(0L, System.currentTimeMillis() - start)
          waitedMs += elapsed
          if (context != null && context.isInterrupted()) {
            throw new InterruptedException("Task interrupted waiting on Rapids UCX exchange queue")
          }
          if (waitedMs > timeoutMs) {
            throw new PipelinedGroupLostException(shuffleId,
              s"Rapids UCX exchange timed out after ${waitedMs}ms " +
                s"(completedSources=$completedSources/$expectedSources)")
          }
        }
      }
      (out.toArray, waitedMs)
    } catch {
      case t: Throwable =>
        var k = 0
        while (k < out.length) {
          out(k).close()
          k += 1
        }
        throw t
    }
  }

  override def close(): Unit = {
    var srcs: Array[RapidsExchangeSourceHandle] = null
    lock.synchronized {
      if (!closed) {
        closed = true
        srcs = sources.toArray
        sources.clear()
        pausedSources.clear()
        while (!queue.isEmpty) {
          queue.removeFirst().close()
        }
        queuedBytes = 0L
        pendingRecvBytes = 0L
        lock.notifyAll()
      }
    }
    notifyStateChange()
    if (srcs != null) {
      var i = 0
      while (i < srcs.length) {
        try {
          srcs(i).close()
        } catch {
          case NonFatal(_) =>
        }
        i += 1
      }
    }
  }
}

/**
 * Zero-copy intra-executor source (`producerExecId == consumerExecId`), mirroring Rapids
 * `IntraNodeTransferRegistry`.
 */
final class RapidsLocalIntraSource(
    shuffleId: Int,
    numPartitions: Int,
    reduceId: Int,
    singleUse: Boolean,
    exchangeQueue: RapidsUcxExchangeQueue)
  extends RapidsExchangeSourceHandle with RapidsBatchCallback {

  private val stateLock = new Object()
  private val closed = new AtomicBoolean(false)
  private val endDelivered = new AtomicBoolean(false)
  private var inFlight = false
  private var curCursor = 0

  def start(): Unit = {
    maybeRequestNext()
  }

  private def maybeRequestNext(): Unit = {
    if (closed.get()) {
      deliverEndOnce()
    } else {
      var doRequest = false
      var reqCur = 0
      stateLock.synchronized {
        if (!closed.get() && !inFlight && exchangeQueue.acquireFetchPermit(this)) {
          inFlight = true
          reqCur = curCursor
          doRequest = true
        }
      }
      if (doRequest) {
        val outQ = RapidsUcxOutputQueueManager.getOrCreate(shuffleId, numPartitions)
        outQ.requestBatch(reduceId, singleUse, reqCur, this)
      }
    }
  }

  override def onBatch(batch: RapidsPacketBatch): Unit = {
    if (closed.get()) {
      batch.closeAll()
      deliverEndOnce()
    } else {
      stateLock.synchronized {
        curCursor = batch.nextCursor
        inFlight = false
      }
      val done = batch.atEnd && endDelivered.compareAndSet(false, true)
      val pkts = batch.packets
      var i = 0
      while (i < pkts.length) {
        pkts(i).markFromLocalExecutor()
        i += 1
      }
      exchangeQueue.enqueueBatch(pkts, done, 0L)
      if (!batch.atEnd) {
        maybeRequestNext()
      }
    }
  }

  override def resumeFromBackpressure(): Unit = {
    maybeRequestNext()
  }

  private def deliverEndOnce(): Unit = {
    if (endDelivered.compareAndSet(false, true)) {
      exchangeQueue.enqueueBatch(Array.empty, atEnd = true, 0L)
    }
  }

  override def close(): Unit = {
    if (closed.compareAndSet(false, true)) {
      deliverEndOnce()
    }
  }
}

trait RapidsUcxTransportBridge extends AutoCloseable {
  def startListener(bindHost: String): Int
  def extraListenerPorts: Array[Int] = Array.emptyIntArray
  def setLocalPeerIndex(peerIndex: Int): Unit
  def connectPeer(peer: RapidsUcxPeerInfo): Unit
  def openRemoteSource(
      peer: RapidsUcxPeerInfo,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      exchangeQueue: RapidsUcxExchangeQueue): RapidsExchangeSourceHandle
  def cleanupShuffle(shuffleId: Int): Unit = {}
}

object RapidsUcxTransportBridge {
  val IMPL_CLASS = "com.nvidia.spark.rapids.shuffle.ucx.RapidsUcxStreamingCommunicator"

  def create(rapidsConf: RapidsConf): RapidsUcxTransportBridge = {
    val clazz = ShimReflectionUtils.loadClass(IMPL_CLASS)
    clazz.getConstructor(classOf[RapidsConf])
      .newInstance(rapidsConf)
      .asInstanceOf[RapidsUcxTransportBridge]
  }
}
