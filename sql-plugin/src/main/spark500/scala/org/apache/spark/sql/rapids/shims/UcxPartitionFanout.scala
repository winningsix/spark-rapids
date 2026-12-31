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

/*** spark-rapids-shim-json-lines
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock

import scala.collection.mutable

import ai.rapids.cudf.DeviceMemoryBuffer
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.StreamingStageGroupAdmission
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsUcxExchangeQueue, RapidsUcxPacket}
import com.nvidia.spark.rapids.spill.SpillableDeviceBufferHandle

import org.apache.spark.TaskContext

private[shims] final class UcxFanoutCache {
  private val budgets = mutable.Map.empty[Int, AtomicLong]
  private val streams = mutable.Map.empty[Int, mutable.Map[Int, UcxPartitionFanout]]

  def get(dep: GpuPipelinedShuffleDependency[_, _, _], partition: Int)(
      open: => RapidsUcxExchangeQueue): UcxPartitionFanout = synchronized {
    val id = dep.shuffleId
    val budget = budgets.getOrElseUpdate(id, new AtomicLong(dep.queueBudget))
    streams.getOrElseUpdate(id, mutable.Map.empty).getOrElseUpdate(partition,
      new UcxPartitionFanout(id, dep.readerCount, budget, open, dep.localFanout))
  }

  def remove(id: Int): Unit = {
    val removed = synchronized {
      budgets.remove(id)
      streams.remove(id)
    }
    removed.foreach(_.values.foreach(_.close()))
  }

  def clear(): Unit = synchronized(streams.keys.toList).foreach(remove)
}

/** One pull stream per executor and reducer. A cursor can start after another has
 * reached EOF, even in a different job. Only the leading cursor spends UCX credits.
 */
private[shims] final class UcxPartitionFanout(
    shuffleId: Int,
    consumers: Int,
    available: AtomicLong,
    source: RapidsUcxExchangeQueue,
    localFanout: Boolean = false) extends AutoCloseable {
  private val lock = new ReentrantLock()
  private val history = mutable.ArrayDeque.empty[Entry]
  private var positions = new Array[Long](consumers)
  private var nextIndex = 0
  private var base = 0L
  private var done = false
  @volatile private var closed = false

  // Zipped readers have one task lifetime. Share the device allocation and let
  // RMM spill it only under pressure, rather than copying every packet to host.
  // The leading reader owns the original packet; its metadata survives close.
  private final class Entry(packet: RapidsUcxPacket,
      device: Option[SpillableDeviceBufferHandle]) extends AutoCloseable {
    def read(context: TaskContext): RapidsUcxPacket = device match {
      case Some(handle) =>
        if (context != null) StreamingStageGroupAdmission.acquireForReadyBatch(context)
        closeOnExcept(withRetryNoSplit[DeviceMemoryBuffer](handle.materialize())) { buffer =>
          new RapidsUcxPacket(packet.tableMeta, packet.serializedMeta, buffer, null,
            packet.dataSize, packet.atEnd,
            kudoRowCount = packet.kudoRowCount, _fromLocalExecutor = packet.isLocalRead,
            _kudoLz4RawSize = packet.kudoLz4RawSize)
        }
      case None => packet.retainCopy()
    }

    override def close(): Unit = {
      available.addAndGet(packet.replayBytes)
      device match {
        case Some(handle) => handle.close()
        case None => packet.close()
      }
    }
  }

  def attach(readerCount: Int = consumers): Int = synchronized {
    // RangePartitioner can reserve an extra replay after the broadcast job has
    // finished. Its sampling task carries the enlarged route count. Only extend
    // a cache that still contains the complete prefix; never replay a suffix.
    if (readerCount > positions.length) {
      lock.lockInterruptibly()
      try {
        if (base != 0L) {
          throw new PipelinedGroupLostException(shuffleId, "replay prefix already released")
        }
        positions = java.util.Arrays.copyOf(positions, readerCount)
      } finally {
        lock.unlock()
      }
    }
    if (closed || nextIndex >= positions.length) {
      throw new PipelinedGroupLostException(shuffleId, "unexpected multicast reader")
    }
    val consumerIndex = nextIndex
    nextIndex += 1
    consumerIndex
  }

  private def remember(packet: RapidsUcxPacket): Unit = {
    val bytes = packet.replayBytes
    if (available.addAndGet(-bytes) < 0) {
      available.addAndGet(bytes)
      throw new PipelinedGroupLostException(shuffleId, "receiver replay budget exhausted")
    }
    try {
      if (localFanout && packet.currentDevBuf != null) {
        val buffer = packet.currentDevBuf
        buffer.incRefCount()
        val handle = closeOnExcept(buffer)(b => SpillableDeviceBufferHandle(b))
        closeOnExcept(handle)(h => history.append(new Entry(packet, Some(h))))
      } else {
        closeOnExcept(packet.retainCopy()) { copy =>
          if (copy.currentDevBuf != null) {
            RapidsUcxPacket.spillBatchToHost(mutable.ArrayBuffer(copy))
          }
          history.append(new Entry(copy, None))
        }
      }
    } catch {
      case t: Throwable =>
        available.addAndGet(bytes)
        throw t
    }
  }

  def poll(consumerIndex: Int, context: TaskContext, timeoutMs: Long,
      beforeWait: () => Unit): (Option[RapidsUcxPacket], Long) = {
    if (!lock.tryLock()) {
      beforeWait()
      lock.lockInterruptibly()
    }
    try {
      if (closed) throw new PipelinedGroupLostException(shuffleId, "receiver closed")
      val offset = (positions(consumerIndex) - base).toInt
      if (offset < history.size) {
        val packet = history(offset).read(context)
        positions(consumerIndex) += 1
        // Unattached sites have position zero too.
        if (offset == 0 && positions.forall(_ > base)) {
          base += 1
          closeOnExcept(packet)(_ => history.removeHead().close())
        }
        (Some(packet), 0L)
      } else if (done) {
        (None, 0L)
      } else {
        val result = source.pollNext(context, timeoutMs, beforeWait)
        result._1 match {
          case Some(packet) =>
            try {
              closeOnExcept(packet)(remember)
            } catch {
              case t: Throwable =>
                closed = true
                throw t
            }
            positions(consumerIndex) += 1
          case None =>
            if (closed) throw new PipelinedGroupLostException(shuffleId, "receiver closed")
            done = true
            source.close()
        }
        result
      }
    } finally {
      lock.unlock()
    }
  }

  override def close(): Unit = {
    closed = true
    source.close() // Wake the leading poll before taking its lock.
    lock.lock()
    try {
      history.foreach(_.close())
      history.clear()
    } finally {
      lock.unlock()
    }
  }
}
