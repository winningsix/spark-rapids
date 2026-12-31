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

package com.nvidia.spark.rapids.fileio.hadoop

import java.io.{EOFException, IOException}
import java.nio.ByteBuffer
import java.util.{Objects, OptionalLong}
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, ExecutionException}
import java.util.concurrent.atomic.AtomicBoolean
import java.util.function.LongConsumer

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.reactivestreams.{Subscriber, Subscription}
import software.amazon.awssdk.core.async.{AsyncResponseTransformer, SdkPublisher}
import software.amazon.awssdk.services.s3.S3AsyncClient
import software.amazon.awssdk.services.s3.model.{GetObjectRequest, GetObjectResponse, HeadObjectRequest, HeadObjectResponse}

import org.apache.spark.TaskContext
import org.apache.spark.sql.rapids.GpuTaskMetrics

/**
 * Zero-heap-copy `AsyncResponseTransformer` writing CRT `ByteBuffer` stream chunks directly
 * into a refcount-retained `HostMemoryBuffer` slice.
 *
 * Retaining an independent `output.slice(destOffset, maxLen)` guarantees native memory safety
 * even if the calling task cancels or unwinds `withResource(output)` while a CRT callback
 * thread is still draining cancellation.
 */
private[hadoop] final class DirectHostMemoryResponseTransformer(
    parentOutput: HostMemoryBuffer,
    destOffset: Long,
    maxLen: Long,
    requireExactLength: Boolean)
  extends AsyncResponseTransformer[GetObjectResponse, java.lang.Long] {

  private val sliceLock = new Object()
  private var retainedSlice: HostMemoryBuffer = parentOutput.slice(destOffset, maxLen)
  private val sliceReleased = new AtomicBoolean(false)

  @volatile private var attemptFuture: CompletableFuture[java.lang.Long] = _
  @volatile private var writtenInAttempt: Long = 0L
  @volatile private var activeSubscription: Subscription = _

  def releaseRetainedSlice(): Unit = {
    if (sliceReleased.compareAndSet(false, true)) {
      val sub = activeSubscription
      if (sub != null) {
        try {
          sub.cancel()
        } catch {
          case _: Throwable =>
        }
      }
      sliceLock.synchronized {
        if (retainedSlice != null) {
          retainedSlice.close()
          retainedSlice = null
        }
      }
    }
  }

  override def prepare(): CompletableFuture[java.lang.Long] = {
    writtenInAttempt = 0L
    val fut = new CompletableFuture[java.lang.Long]()
    attemptFuture = fut
    fut
  }

  override def onResponse(response: GetObjectResponse): Unit = {}

  override def onStream(publisher: SdkPublisher[ByteBuffer]): Unit = {
    val fut = attemptFuture
    publisher.subscribe(new Subscriber[ByteBuffer] {
      override def onSubscribe(s: Subscription): Unit = {
        activeSubscription = s
        if (sliceReleased.get()) {
          s.cancel()
          fut.completeExceptionally(new IOException("Destination HostMemoryBuffer released"))
        } else {
          s.request(Long.MaxValue)
        }
      }

      override def onNext(byteBuf: ByteBuffer): Unit = {
        val rem = byteBuf.remaining()
        if (rem <= 0) {
          return
        }
        sliceLock.synchronized {
          if (sliceReleased.get() || retainedSlice == null) {
            Option(activeSubscription).foreach(_.cancel())
            return
          }
          val nextPos = writtenInAttempt + rem
          if (nextPos > maxLen) {
            Option(activeSubscription).foreach(_.cancel())
            fut.completeExceptionally(new IOException(
              s"S3 range response exceeded expected length ($nextPos > $maxLen)"))
            return
          }
          retainedSlice.asByteBuffer(writtenInAttempt, rem).put(byteBuf)
          writtenInAttempt = nextPos
        }
      }

      override def onError(t: Throwable): Unit = {
        fut.completeExceptionally(t)
      }

      override def onComplete(): Unit = {
        val total = writtenInAttempt
        if (requireExactLength && total != maxLen) {
          fut.completeExceptionally(new EOFException(
            s"Short S3 range read: expected $maxLen bytes, received $total"))
        } else {
          fut.complete(java.lang.Long.valueOf(total))
        }
      }
    })
  }

  override def exceptionOccurred(error: Throwable): Unit = {
    val fut = attemptFuture
    if (fut != null) {
      fut.completeExceptionally(error)
    }
  }
}

/**
 * High-throughput `RapidsInputFile` backed by the `100 Gbps` per-executor `S3AsyncClient` CRT
 * client for vectored column reads, suffix tail reads, and async prefetched `open()` streams.
 */
final class S3CrtInputFile private (
    pathStr: String,
    location: S3Location,
    conf: Configuration,
    initialLength: Long,
    onBytesRead: LongConsumer) extends RapidsInputFile {

  @volatile private var cachedLength: Long = initialLength
  @volatile private var cachedLastModifiedMillis: Long = -1L

  private val maxRangeSplitBytes: Long = S3CrtAvailability.getBytesConf(
    RapidsConf.S3_CRT_READ_MAX_RANGE_SPLIT_BYTES.key, 16L * 1024L * 1024L, conf)

  private val prefetchBlockSizeBytes: Int = {
    val raw = S3CrtAvailability.getBytesConf(
      RapidsConf.S3_CRT_READ_PREFETCH_BLOCK_SIZE_BYTES.key, 8L * 1024L * 1024L, conf)
    math.min(raw, 256L * 1024L * 1024L).toInt
  }

  private val prefetchBlocks: Int = S3CrtAvailability.getIntConf(
    RapidsConf.S3_CRT_READ_PREFETCH_BLOCKS.key, 4, conf)

  private def recordBackendMetricIfInTask(): Unit = {
    if (TaskContext.get() != null) {
      GpuTaskMetrics.get.recordPerfioS3BackendOnce()
    }
  }

  private def fetchHeadMetadata(): HeadObjectResponse = {
    val client = S3CrtClientManager.getClient(location.bucket, conf)
    val req = HeadObjectRequest.builder()
      .bucket(location.bucket)
      .key(location.key)
      .build()
    try {
      val resp = client.headObject(req).get()
      if (resp.contentLength() != null) {
        cachedLength = resp.contentLength().longValue()
      }
      if (resp.lastModified() != null) {
        cachedLastModifiedMillis = resp.lastModified().toEpochMilli
      }
      resp
    } catch {
      case e: ExecutionException =>
        throw S3CrtClientManager.toIOException(
          s"Failed HeadObject for s3://${location.bucket}/${location.key}", e.getCause)
      case ie: InterruptedException =>
        Thread.currentThread().interrupt()
        throw new IOException(
          s"Interrupted HeadObject for s3://${location.bucket}/${location.key}", ie)
    }
  }

  override def path(): String = pathStr

  @throws[IOException]
  override def getLength(): Long = {
    val len = cachedLength
    if (len >= 0L) {
      len
    } else {
      fetchHeadMetadata()
      cachedLength
    }
  }

  @throws[IOException]
  override def getLastModificationTime(): OptionalLong = {
    if (cachedLastModifiedMillis < 0L) {
      fetchHeadMetadata()
    }
    if (cachedLastModifiedMillis >= 0L) {
      OptionalLong.of(cachedLastModifiedMillis)
    } else {
      OptionalLong.empty()
    }
  }

  @throws[IOException]
  override def open(): SeekableInputStream = {
    val fileLen = getLength()
    val client = S3CrtClientManager.getClient(location.bucket, conf)
    recordBackendMetricIfInTask()
    new S3CrtSeekableInputStream(
      location = location,
      s3Client = client,
      fileLength = fileLen,
      blockSize = prefetchBlockSizeBytes,
      maxPrefetchBlocks = prefetchBlocks,
      onBytesRead = onBytesRead)
  }

  @throws[IOException]
  override def readVectored(
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
    Objects.requireNonNull(output, "output can't be null")
    Objects.requireNonNull(copyRanges, "copyRanges can't be null")
    if (copyRanges.isEmpty) {
      return
    }
    val subRanges = S3CrtInputFile.splitCopyRanges(copyRanges, maxRangeSplitBytes)
    if (subRanges.isEmpty) {
      return
    }

    val client = S3CrtClientManager.getClient(location.bucket, conf)
    val transformers = new Array[DirectHostMemoryResponseTransformer](subRanges.size)
    val futures = new Array[CompletableFuture[java.lang.Long]](subRanges.size)
    var totalReadBytes = 0L

    try {
      var i = 0
      while (i < subRanges.size) {
        val r = subRanges(i)
        val inStart = r.getInputOffset
        val len = r.getLength
        val outStart = r.getOutputOffset
        if (outStart < 0L || outStart + len > output.getLength) {
          throw new IllegalArgumentException(
            s"CopyRange output [$outStart, ${outStart + len}) exceeds buffer ${output.getLength}")
        }
        val transformer = new DirectHostMemoryResponseTransformer(
          output, outStart, len, requireExactLength = true)
        transformers(i) = transformer
        val req = GetObjectRequest.builder()
          .bucket(location.bucket)
          .key(location.key)
          .range(s"bytes=$inStart-${inStart + len - 1L}")
          .build()
        futures(i) = client.getObject(req, transformer)
        totalReadBytes += len
        i += 1
      }

      CompletableFuture.allOf(futures.filter(_ != null): _*).get()
      if (onBytesRead != null && totalReadBytes > 0L) {
        onBytesRead.accept(totalReadBytes)
      }
      recordBackendMetricIfInTask()
    } catch {
      case e: ExecutionException =>
        futures.foreach(f => if (f != null) f.cancel(true))
        throw S3CrtClientManager.toIOException(
          s"Failed S3 CRT readVectored on s3://${location.bucket}/${location.key}", e.getCause)
      case ie: InterruptedException =>
        futures.foreach(f => if (f != null) f.cancel(true))
        Thread.currentThread().interrupt()
        throw new IOException(
          s"Interrupted S3 CRT readVectored on s3://${location.bucket}/${location.key}", ie)
    } finally {
      var i = 0
      while (i < transformers.length) {
        if (transformers(i) != null) {
          transformers(i).releaseRetainedSlice()
        }
        i += 1
      }
    }
  }

  @throws[IOException]
  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    Objects.requireNonNull(output, "output can't be null")
    if (length == 0L) {
      return
    }
    if (length < 0L) {
      throw new IllegalArgumentException(s"length must be non-negative: $length")
    }
    if (length > output.getLength) {
      throw new IllegalArgumentException(
        s"Requested tail length $length exceeds output buffer length ${output.getLength}")
    }

    val knownLen = cachedLength
    if (knownLen == 0L) {
      return
    }
    if (knownLen > 0L) {
      val actualLen = math.min(length, knownLen)
      val startOffset = knownLen - actualLen
      val singleRange = java.util.Collections.singletonList(
        new RapidsInputFile.CopyRange(startOffset, actualLen, 0L))
      readVectored(output, singleRange)
      return
    }

    // Unknown file length: issue a single suffix-range GetObject (Range: bytes=-N)
    val client = S3CrtClientManager.getClient(location.bucket, conf)
    val transformer = new DirectHostMemoryResponseTransformer(
      output, 0L, length, requireExactLength = false)
    val req = GetObjectRequest.builder()
      .bucket(location.bucket)
      .key(location.key)
      .range(s"bytes=-$length")
      .build()
    val fut = client.getObject(req, transformer)
    try {
      val actualBytes = fut.get().longValue()
      if (onBytesRead != null && actualBytes > 0L) {
        onBytesRead.accept(actualBytes)
      }
      recordBackendMetricIfInTask()
    } catch {
      case e: ExecutionException =>
        fut.cancel(true)
        throw S3CrtClientManager.toIOException(
          s"Failed S3 CRT readTail on s3://${location.bucket}/${location.key}", e.getCause)
      case ie: InterruptedException =>
        fut.cancel(true)
        Thread.currentThread().interrupt()
        throw new IOException(
          s"Interrupted S3 CRT readTail on s3://${location.bucket}/${location.key}", ie)
    } finally {
      transformer.releaseRetainedSlice()
    }
  }
}

object S3CrtInputFile {
  @throws[IOException]
  def create(filePath: Path, conf: Configuration): S3CrtInputFile = {
    createInternal(filePath, conf, -1L)
  }

  @throws[IOException]
  def create(filePath: Path, conf: Configuration, length: Long): S3CrtInputFile = {
    if (length < 0L) {
      throw new IllegalArgumentException(s"File length must be non-negative: $length")
    }
    createInternal(filePath, conf, length)
  }

  private def createInternal(
      filePath: Path,
      conf: Configuration,
      length: Long): S3CrtInputFile = {
    Objects.requireNonNull(filePath, "filePath can't be null")
    Objects.requireNonNull(conf, "conf can't be null")
    val loc = S3CrtClientManager.parseS3Uri(filePath.toUri)
    new S3CrtInputFile(filePath.toString, loc, conf, length, null)
  }

  @throws[IOException]
  def fromLocation(
      pathStr: String,
      bucket: String,
      key: String,
      conf: Configuration,
      initialLength: Long,
      onBytesRead: LongConsumer): S3CrtInputFile = {
    Objects.requireNonNull(pathStr, "pathStr can't be null")
    Objects.requireNonNull(bucket, "bucket can't be null")
    Objects.requireNonNull(key, "key can't be null")
    Objects.requireNonNull(conf, "conf can't be null")
    if (bucket.isEmpty || key.isEmpty) {
      throw new IllegalArgumentException(s"Invalid S3 bucket/key for location: $pathStr")
    }
    new S3CrtInputFile(pathStr, S3Location(bucket, key), conf, initialLength, onBytesRead)
  }

  /**
   * Splits large `CopyRange` spans into chunks of at most `maxSplitBytes` so single-file
   * coalesced scans fan out across concurrent CRT connections.
   */
  def splitCopyRanges(
      copyRanges: java.util.List[RapidsInputFile.CopyRange],
      maxSplitBytes: Long): Seq[RapidsInputFile.CopyRange] = {
    val cap = math.max(64L * 1024L, maxSplitBytes)
    val out = mutable.ArrayBuffer.empty[RapidsInputFile.CopyRange]
    val iter = copyRanges.iterator()
    while (iter.hasNext) {
      val r = iter.next()
      val len = r.getLength
      if (len < 0L) {
        throw new IllegalArgumentException(s"Negative CopyRange length: $len")
      }
      if (len > 0L) {
        if (len <= cap) {
          out += r
        } else {
          var inCur = r.getInputOffset
          var outCur = r.getOutputOffset
          var rem = len
          while (rem > 0L) {
            val step = math.min(rem, cap)
            out += new RapidsInputFile.CopyRange(inCur, step, outCur)
            inCur += step
            outCur += step
            rem -= step
          }
        }
      }
    }
    out.toSeq
  }
}

/**
 * `SeekableInputStream` backed by concurrent sliding-window S3 CRT ranged block prefetches.
 *
 * Accelerates `parquet-mr` fallback reads (such as nested structs) and stream-based metadata
 * readers without delegating to single-connection `S3AInputStream`.
 */
final class S3CrtSeekableInputStream(
    location: S3Location,
    s3Client: S3AsyncClient,
    val fileLength: Long,
    val blockSize: Int,
    val maxPrefetchBlocks: Int,
    onBytesRead: LongConsumer = null) extends SeekableInputStream {

  private var pos: Long = 0L
  private var closed: Boolean = false
  private val blockFutures = new ConcurrentHashMap[java.lang.Long, CompletableFuture[Array[Byte]]]()

  private def ensureOpen(): Unit = {
    if (closed) {
      throw new IOException(
        s"S3 CRT seekable stream closed for s3://${location.bucket}/${location.key}")
    }
  }

  override def getPos(): Long = {
    ensureOpen()
    pos
  }

  override def seek(newPos: Long): Unit = {
    ensureOpen()
    if (newPos < 0L) {
      throw new EOFException(s"Negative seek offset: $newPos")
    }
    pos = newPos
    evictOutsideWindow(pos / blockSize)
  }

  private def evictOutsideWindow(currentBlockIdx: Long): Unit = {
    val maxKeepIdx = currentBlockIdx + maxPrefetchBlocks - 1L
    val iter = blockFutures.entrySet().iterator()
    while (iter.hasNext) {
      val entry = iter.next()
      val idx = entry.getKey.longValue()
      if (idx < currentBlockIdx || idx > maxKeepIdx) {
        iter.remove()
        entry.getValue.cancel(true)
      }
    }
  }

  private def triggerPrefetchWindow(startBlockIdx: Long): Unit = {
    if (fileLength <= 0L) {
      return
    }
    val lastBlockIdx = (fileLength - 1L) / blockSize
    val endBlockIdx = math.min(lastBlockIdx, startBlockIdx + maxPrefetchBlocks - 1L)
    var idx = startBlockIdx
    while (idx <= endBlockIdx) {
      val boxedIdx = java.lang.Long.valueOf(idx)
      blockFutures.computeIfAbsent(boxedIdx, _ => startBlockFetch(idx))
      idx += 1L
    }
  }

  private def startBlockFetch(blockIdx: Long): CompletableFuture[Array[Byte]] = {
    val startByte = blockIdx * blockSize.toLong
    val expectedLen = math.min(blockSize.toLong, fileLength - startByte).toInt
    val req = GetObjectRequest.builder()
      .bucket(location.bucket)
      .key(location.key)
      .range(s"bytes=$startByte-${startByte + expectedLen - 1L}")
      .build()
    s3Client.getObject(req, AsyncResponseTransformer.toBytes[GetObjectResponse]())
      .thenApply[Array[Byte]] { respBytes =>
        val arr = respBytes.asByteArrayUnsafe()
        if (arr.length != expectedLen) {
          throw new EOFException(
            s"Short block read at offset $startByte: expected $expectedLen, got ${arr.length}")
        }
        if (onBytesRead != null && arr.length > 0) {
          onBytesRead.accept(arr.length.toLong)
        }
        arr
      }
  }

  private def getBlockBytes(blockIdx: Long): Array[Byte] = {
    evictOutsideWindow(blockIdx)
    triggerPrefetchWindow(blockIdx)
    val fut = blockFutures.get(java.lang.Long.valueOf(blockIdx))
    try {
      fut.get()
    } catch {
      case e: ExecutionException =>
        blockFutures.remove(java.lang.Long.valueOf(blockIdx), fut)
        throw S3CrtClientManager.toIOException(
          s"Failed reading S3 block $blockIdx on s3://${location.bucket}/${location.key}",
          e.getCause)
      case ie: InterruptedException =>
        Thread.currentThread().interrupt()
        throw new IOException(
          s"Interrupted reading S3 block $blockIdx on s3://${location.bucket}/${location.key}",
          ie)
    }
  }

  override def read(): Int = {
    ensureOpen()
    if (pos >= fileLength) {
      return -1
    }
    val blockIdx = pos / blockSize
    val offsetInBlock = (pos % blockSize).toInt
    val block = getBlockBytes(blockIdx)
    pos += 1L
    block(offsetInBlock) & 0xFF
  }

  override def read(b: Array[Byte], off: Int, len: Int): Int = {
    if (b == null) {
      throw new NullPointerException("b can't be null")
    }
    if (off < 0 || len < 0 || off > b.length - len) {
      throw new IndexOutOfBoundsException(s"off=$off, len=$len, arrayLen=${b.length}")
    }
    ensureOpen()
    if (len == 0) {
      return 0
    }
    if (pos >= fileLength) {
      return -1
    }
    val maxToRead = math.min(len.toLong, fileLength - pos).toInt
    var copied = 0
    while (copied < maxToRead) {
      val blockIdx = pos / blockSize
      val offsetInBlock = (pos % blockSize).toInt
      val block = getBlockBytes(blockIdx)
      val chunk = math.min(maxToRead - copied, block.length - offsetInBlock)
      System.arraycopy(block, offsetInBlock, b, off + copied, chunk)
      pos += chunk
      copied += chunk
    }
    copied
  }

  override def available(): Int = {
    ensureOpen()
    math.min(math.max(0L, fileLength - pos), Int.MaxValue.toLong).toInt
  }

  override def close(): Unit = {
    if (!closed) {
      closed = true
      blockFutures.values().asScala.foreach(_.cancel(true))
      blockFutures.clear()
    }
  }
}
