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

import java.nio.file.{Files, Paths}
import java.nio.file.attribute.{BasicFileAttributes, FileTime}

import scala.collection.mutable
import scala.util.control.NonFatal

import ai.rapids.cudf.{Cuda, HostMemoryBuffer}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.hadoop.fs.Path

import org.apache.spark.{SparkContext, SparkEnv}
import org.apache.spark.sql.connector.read.PartitionReader
import org.apache.spark.sql.execution.datasources.PartitionedFile
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Retain the consumer's reference under the eviction lock. Never do IO under it. */
class DimensionLru[K, V](maxEntries: Int, maxBytes: Long, release: V => Unit) {
  private val entries = mutable.LinkedHashMap.empty[K, (V, Long)]
  private var bytes = 0L

  def get[T](key: K)(retain: V => T): Option[T] = synchronized {
    entries.remove(key).map { entry =>
      entries.put(key, entry)
      retain(entry._1)
    }
  }

  def put(key: K, size: Long)(retain: => V): Unit = synchronized {
    if (size <= maxBytes && !entries.contains(key)) {
      val value = retain
      entries.put(key, (value, size))
      bytes += size
      while (entries.size > maxEntries || bytes > maxBytes) {
        val (old, (victim, weight)) = entries.head
        entries.remove(old)
        bytes -= weight
        release(victim)
      }
    }
  }

  def clear(): Unit = synchronized {
    val old = entries.values.toList
    entries.clear()
    bytes = 0L
    old.foreach(e => release(e._1))
  }
}

object DimensionCache {
  val Limit: Long = 32L << 20
  private val MaxFooterEntries: Int = 4096

  case class FileId(path: String, modified: FileTime, size: Long, inode: String)

  // Check the physical file even if Spark reused an old InMemoryFileIndex.
  def identify(path: Path): Option[FileId] = {
    if (path.toUri.getScheme != "file") None
    else try {
      val local = Paths.get(path.toUri)
      val stat = Files.readAttributes(local, classOf[BasicFileAttributes])
      if (stat.isRegularFile) {
        Some(FileId(path.toString, stat.lastModifiedTime, stat.size,
          String.valueOf(stat.fileKey)))
      } else None
    } catch {
      case NonFatal(_) => None
    }
  }

  private[parquet] def normalizeLoopbackHost(h: String): String = {
    if (h == null) ""
    else if (h == "localhost" || h == "127.0.0.1" || h == "::1" || h == "0:0:0:0:0:0:0:1") {
      "127.0.0.1"
    } else {
      h
    }
  }

  def isSingleHostCluster(sc: SparkContext): Boolean = {
    if (sc.isLocal) {
      true
    } else {
      Option(SparkEnv.get).exists { env =>
        val bm = env.blockManager
        if (bm == null || bm.master == null || bm.blockManagerId == null) {
          false
        } else {
          val driverHost = normalizeLoopbackHost(bm.blockManagerId.host)
          val ids = bm.master.getMemoryStatus.keysIterator.toList
          val execIds = ids.filterNot(_.executorId == "driver")
          execIds.nonEmpty &&
            execIds.forall(id => normalizeLoopbackHost(id.host) == driverHost)
        }
      }
    }
  }

  private val footers =
    new java.util.concurrent.ConcurrentHashMap[FileId, Array[Byte]](MaxFooterEntries)
  private val fullFooters =
    new java.util.concurrent.ConcurrentHashMap[
      FileId, org.apache.parquet.hadoop.metadata.ParquetMetadata](MaxFooterEntries)
  private val inFlightFullFooters =
    new java.util.concurrent.ConcurrentHashMap[
      FileId,
      java.util.concurrent.CompletableFuture[org.apache.parquet.hadoop.metadata.ParquetMetadata]]()
  private case class ProjectedFooterKey(
      id: FileId, schema: StructType, caseSensitive: Boolean)
  private val projectedFooters =
    new java.util.concurrent.ConcurrentHashMap[
      ProjectedFooterKey, org.apache.parquet.hadoop.metadata.ParquetMetadata](
      MaxFooterEntries * 4)
  private case class Key(files: List[FileId], schema: StructType, filters: List[Filter],
      settings: Map[String, String])
  private val batches = new DimensionLru[Key, ColumnarBatch](128, 4 * Limit, _.safeClose())

  private[parquet] def projectedFooter(
      path: Path,
      schema: StructType,
      caseSensitive: Boolean)(
      read: => org.apache.parquet.hadoop.metadata.ParquetMetadata)
      : org.apache.parquet.hadoop.metadata.ParquetMetadata = {
    identify(path) match {
      case None => read
      case Some(id) =>
        val key = ProjectedFooterKey(id, schema, caseSensitive)
        val hit = projectedFooters.get(key)
        if (hit != null) {
          hit
        } else {
          val parsed = read
          if (parsed != null && projectedFooters.size() < MaxFooterEntries * 4) {
            projectedFooters.putIfAbsent(key, parsed)
          }
          parsed
        }
    }
  }

  private[parquet] def projectedFooterFromFull(
      path: Path,
      schema: StructType,
      caseSensitive: Boolean,
      returnNullStructIfAllFieldsMissing: Boolean)(
      readFull: => org.apache.parquet.hadoop.metadata.ParquetMetadata)(
      readFallback: => org.apache.parquet.hadoop.metadata.ParquetMetadata)
      : (org.apache.parquet.hadoop.metadata.ParquetMetadata, Boolean) = {
    identify(path) match {
      case None =>
        (readFallback, false)
      case Some(id) =>
        val key = ProjectedFooterKey(id, schema, caseSensitive)
        val hit = projectedFooters.get(key)
        if (hit != null) {
          (hit, true)
        } else {
          var full = fullFooters.get(id)
          if (full == null) {
            var owner = false
            val fut = inFlightFullFooters.computeIfAbsent(
              id,
              new java.util.function.Function[
                FileId,
                java.util.concurrent.CompletableFuture[
                  org.apache.parquet.hadoop.metadata.ParquetMetadata]] {
                override def apply(k: FileId) = {
                  owner = true
                  new java.util.concurrent.CompletableFuture[
                    org.apache.parquet.hadoop.metadata.ParquetMetadata]()
                }
              })
            if (owner) {
              try {
                val parsedFull = readFull
                if (parsedFull != null && fullFooters.size() < MaxFooterEntries) {
                  val prev = fullFooters.putIfAbsent(id, parsedFull)
                  full = if (prev != null) prev else parsedFull
                } else {
                  full = parsedFull
                }
                fut.complete(full)
              } catch {
                case t: Throwable =>
                  fut.completeExceptionally(t)
                  throw t
              } finally {
                inFlightFullFooters.remove(id, fut)
              }
            } else {
              full = fut.join()
            }
          }
          if (full == null) {
            val fb = readFallback
            if (fb != null && projectedFooters.size() < MaxFooterEntries * 4) {
              projectedFooters.putIfAbsent(key, fb)
            }
            (fb, false)
          } else {
            val clippedSchema = ParquetSchemaUtils.clipParquetSchema(
              full.getFileMetaData.getSchema,
              schema,
              caseSensitive,
              useFieldId = false,
              returnNullStructIfAllFieldsMissing)
            if (clippedSchema.getFieldCount <= 0) {
              val fb = readFallback
              if (fb != null && projectedFooters.size() < MaxFooterEntries * 4) {
                projectedFooters.putIfAbsent(key, fb)
              }
              (fb, false)
            } else {
              val clippedBlocks = GpuParquetUtils.clipBlocksToSchema(
                clippedSchema, full.getBlocks)
              val fmd = full.getFileMetaData
              val projMeta = new org.apache.parquet.hadoop.metadata.ParquetMetadata(
                new org.apache.parquet.hadoop.metadata.FileMetaData(
                  clippedSchema, fmd.getKeyValueMetaData, fmd.getCreatedBy),
                java.util.Arrays.asList(clippedBlocks: _*))
              if (projectedFooters.size() < MaxFooterEntries * 4) {
                projectedFooters.putIfAbsent(key, projMeta)
              }
              (projMeta, true)
            }
          }
        }
    }
  }

  // Only the raw framed footer is shared across projections. Each split filters a private copy.
  private[parquet] def footer(path: Path)(read: => HostMemoryBuffer): HostMemoryBuffer = {
    identify(path) match {
      case None => read
      case Some(id) =>
        val cached = footers.get(id)
        if (cached != null) {
          closeOnExcept(HostAlloc.alloc(cached.length, preferPinned = false)) { buf =>
            buf.asByteBuffer(0, cached.length).put(cached)
            buf
          }
        } else {
          closeOnExcept(read) { buf =>
            if (buf.getLength <= (1 << 20) && footers.size() < MaxFooterEntries) {
              val bytes = new Array[Byte](buf.getLength.toInt)
              buf.asByteBuffer(0, bytes.length).get(bytes)
              footers.putIfAbsent(id, bytes)
            }
            buf
          }
        }
    }
  }

  private[parquet] def reader(files: Array[PartitionedFile], schema: StructType,
      filters: Array[Filter], settings: Map[String, String],
      outputBatches: GpuMetric)(
      read: => PartitionReader[ColumnarBatch]): PartitionReader[ColumnarBatch] = {
    val ids = files.toList.flatMap { f =>
      identify(new Path(new java.net.URI(f.filePath.toString)))
    }
    if (ids.size != files.length || ids.map(_.size).sum >= Limit ||
        !ids.zip(files).forall { case (id, f) => f.start == 0 && f.length == id.size }) {
      read
    } else {
      val key = Key(ids, schema, filters.toList, settings)
      batches.get(key)(cb => GpuColumnVector.combineColumns(cb)) match {
        case Some(hit) =>
          new PartitionReader[ColumnarBatch] {
            private var pending = Option(hit)
            override def next(): Boolean = pending.isDefined
            override def get(): ColumnarBatch = {
              Option(org.apache.spark.TaskContext.get()).foreach { tc =>
                GpuSemaphore.acquireIfNecessary(tc)
              }
              val batch = pending.get
              outputBatches += 1
              pending = None
              batch
            }
            override def close(): Unit = {
              pending.foreach(_.safeClose())
              pending = None
            }
          }
        case None => new PublishingReader(key, read)
      }
    }
  }

  // Publish only after end-of-input. Early termination, errors and multi-batch reads
  // can never turn a prefix into the result of a subsequent scan.
  private class PublishingReader(key: Key, source: PartitionReader[ColumnarBatch])
      extends PartitionReader[ColumnarBatch] {
    private var first = true
    private var candidate: Option[ColumnarBatch] = None
    override def get(): ColumnarBatch = closeOnExcept(source.get()) { cb =>
      if (first && GpuColumnVector.getTotalDeviceMemoryUsed(cb) <= Limit) {
        candidate = Some(GpuColumnVector.combineColumns(cb))
      }
      first = false
      cb
    }

    override def next(): Boolean = {
      val more = source.next()
      candidate.foreach { cb =>
        if (!more) {
          Cuda.DEFAULT_STREAM.sync()
          batches.put(key, GpuColumnVector.getTotalDeviceMemoryUsed(cb)) {
            GpuColumnVector.combineColumns(cb)
          }
        }
        candidate = None
        cb.safeClose()
      }
      more
    }

    override def close(): Unit = {
      try source.safeClose() finally {
        candidate.foreach(_.safeClose())
        candidate = None
      }
    }
  }

  def shutdown(): Unit = {
    batches.clear()
    footers.clear()
    fullFooters.clear()
    projectedFooters.clear()
  }
}
