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

import java.io.IOException
import java.nio.ByteBuffer
import java.util.Objects
import java.util.concurrent.{CompletableFuture, CompletionException, ExecutionException}
import java.util.concurrent.atomic.AtomicReference
import java.util.function.LongConsumer

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuSemaphore, RapidsConf}
import com.nvidia.spark.rapids.fileio.{AbortableOutputStream, HostMemoryOutputStream}
import com.nvidia.spark.rapids.jni.fileio.{RapidsOutputFile, RapidsOutputStream}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import software.amazon.awssdk.core.async.AsyncRequestBody
import software.amazon.awssdk.services.s3.S3AsyncClient
import software.amazon.awssdk.services.s3.model.{AbortMultipartUploadRequest, CompletedMultipartUpload, CompletedPart, CompleteMultipartUploadRequest, CreateMultipartUploadRequest, PutObjectRequest, UploadPartRequest}

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging

/**
 * `RapidsOutputFile` writing directly to Amazon S3 via the per-executor `S3AsyncClient` CRT
 * transport with zero local disk staging and zero intermediate heap `byte[]` copies.
 */
final class S3CrtOutputFile private (
    pathStr: String,
    location: S3Location,
    conf: Configuration,
    onCloseBytes: LongConsumer) extends RapidsOutputFile {

  override def create(overwrite: Boolean): RapidsOutputStream = {
    val client = S3CrtClientManager.getClient(location.bucket, conf)
    val slabPool = S3CrtClientManager.getSlabPool(conf)
    val openNow = S3CrtOutputFile.activeOpenStreams.incrementAndGet()
    val maxSlabs = math.max(1L, slabPool.maxInFlightBytes / math.max(1, slabPool.slabSizeBytes))
    val configuredMp = S3CrtAvailability.getBytesConf(
      RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key,
      32L * 1024L * 1024L,
      conf)
    val mpThreshold = if (openNow.toLong > math.max(16L, maxSlabs / 4L)) {
      slabPool.slabSizeBytes.toLong
    } else {
      math.max(slabPool.slabSizeBytes.toLong, configuredMp)
    }
    val taskStateOpt = S3CrtClientManager.currentTaskAttemptState()
    taskStateOpt.foreach(_.recordCreatedObject(location, conf))
    val stream = new S3CrtOutputStream(
      location = location,
      s3Client = client,
      slabPool = slabPool,
      multipartThresholdBytes = mpThreshold,
      taskStateOpt = taskStateOpt,
      onCloseBytes = onCloseBytes)
    taskStateOpt.foreach(_.registerOpenStream(stream))
    if (taskStateOpt.isEmpty) {
      Option(TaskContext.get()).foreach { tc =>
        tc.addTaskCompletionListener[Unit] { _ =>
          stream.abortIfUnclosed()
        }
      }
    }
    stream
  }

  override def getPath: String = pathStr
}

object S3CrtOutputFile {
  private[hadoop] val activeOpenStreams = new java.util.concurrent.atomic.AtomicInteger(0)
  @throws[IOException]
  def fromPath(filePath: Path, conf: Configuration): S3CrtOutputFile = {
    Objects.requireNonNull(filePath, "filePath can't be null")
    Objects.requireNonNull(conf, "conf can't be null")
    val loc = S3CrtClientManager.parseS3Uri(filePath.toUri)
    new S3CrtOutputFile(filePath.toString, loc, conf, null)
  }

  @throws[IOException]
  def fromLocation(
      pathStr: String,
      bucket: String,
      key: String,
      conf: Configuration,
      onCloseBytes: LongConsumer): S3CrtOutputFile = {
    Objects.requireNonNull(pathStr, "pathStr can't be null")
    Objects.requireNonNull(bucket, "bucket can't be null")
    Objects.requireNonNull(key, "key can't be null")
    Objects.requireNonNull(conf, "conf can't be null")
    if (bucket.isEmpty || key.isEmpty) {
      throw new IllegalArgumentException(s"Invalid S3 bucket/key for location: $pathStr")
    }
    new S3CrtOutputFile(pathStr, S3Location(bucket, key), conf, onCloseBytes)
  }

  /**
   * Decides whether a file with `totalBytes` written should take the single-shot `PutObject`
   * fast path (`true`) or streaming multipart upload (`false`).
   */
  def shouldUseSinglePut(totalBytes: Long, multipartThresholdBytes: Long): Boolean = {
    totalBytes <= multipartThresholdBytes
  }
}

/**
 * Off-heap S3 CRT output stream supporting both single-shot `PutObject` for small/medium files
 * (`<= multipartThresholdBytes`) and pipelined concurrent `UploadPart` streaming for large files.
 *
 * Not thread-safe for concurrent `write` calls; designed for single-task writer consumption
 * while background CRT event-loop threads transmit parts concurrently.
 */
final class S3CrtOutputStream(
    val location: S3Location,
    s3Client: S3AsyncClient,
    slabPool: S3CrtSlabPool,
    val multipartThresholdBytes: Long,
    taskStateOpt: Option[S3TaskAttemptState],
    onCloseBytes: LongConsumer = null)
  extends RapidsOutputStream
  with HostMemoryOutputStream
  with AbortableOutputStream
  with Logging {

  private val owningThread: Thread = Thread.currentThread()
  private val singleByteScratch = new Array[Byte](1)

  private var currentSlab: ByteBuffer = _
  private val stagedFullSlabs = mutable.ArrayBuffer.empty[ByteBuffer]
  private val partFutures = mutable.ArrayBuffer.empty[CompletableFuture[CompletedPart]]
  private var uploadIdFuture: CompletableFuture[String] = _
  private var nextPartNumber: Int = 1
  private var totalBytesWritten: Long = 0L
  private var multipartInitiated: Boolean = false
  private var closed: Boolean = false
  private var aborted: Boolean = false

  private val firstAsyncError = new AtomicReference[Throwable](null)

  def getTotalBytesWritten: Long = totalBytesWritten

  def isMultipartInitiated: Boolean = multipartInitiated

  @throws[IOException]
  private def checkOpenAndHealthy(): Unit = {
    if (aborted) {
      throw new IOException(
        s"S3 CRT stream for s3://${location.bucket}/${location.key} was aborted")
    }
    if (closed) {
      throw new IOException(
        s"S3 CRT stream for s3://${location.bucket}/${location.key} is closed")
    }
    val err = firstAsyncError.get()
    if (err != null) {
      throw S3CrtClientManager.toIOException(
        s"Async S3 upload failed for s3://${location.bucket}/${location.key}", err)
    }
  }

  private def ensureCurrentSlab(): ByteBuffer = {
    if (currentSlab == null) {
      currentSlab = slabPool.acquireSlab(owningThread)
    }
    currentSlab
  }

  private def unwrapError(t: Throwable): Throwable = t match {
    case ce: CompletionException if ce.getCause != null => unwrapError(ce.getCause)
    case ee: ExecutionException if ee.getCause != null => unwrapError(ee.getCause)
    case other => other
  }

  private def startMultipartIfNeeded(): Unit = {
    if (!multipartInitiated) {
      multipartInitiated = true
      val createReq = CreateMultipartUploadRequest.builder()
        .bucket(location.bucket)
        .key(location.key)
        .build()
      uploadIdFuture = s3Client.createMultipartUpload(createReq)
        .thenApply[String](resp => resp.uploadId())
      uploadIdFuture.whenComplete { (_, err) =>
        if (err != null) {
          firstAsyncError.compareAndSet(null, unwrapError(err))
        }
      }
      var idx = 0
      while (idx < stagedFullSlabs.size) {
        val fullSlab = stagedFullSlabs(idx)
        stagedFullSlabs(idx) = null
        submitPartUpload(fullSlab)
        idx += 1
      }
      stagedFullSlabs.clear()
    }
  }

  private def submitPartUpload(slab: ByteBuffer): Unit = {
    slab.flip()
    val byteLen = slab.remaining()
    val partNum = nextPartNumber
    nextPartNumber += 1
    val payloadView = slab.slice()

    val partFut = uploadIdFuture.thenCompose[CompletedPart] { uploadId =>
      if (aborted || firstAsyncError.get() != null) {
        val cancelled = new CompletableFuture[CompletedPart]()
        cancelled.completeExceptionally(new IOException("Multipart upload aborted"))
        cancelled
      } else {
        val req = UploadPartRequest.builder()
          .bucket(location.bucket)
          .key(location.key)
          .uploadId(uploadId)
          .partNumber(partNum)
          .contentLength(byteLen.toLong)
          .build()
        s3Client.uploadPart(req, AsyncRequestBody.fromRemainingByteBufferUnsafe(payloadView))
          .thenApply[CompletedPart] { resp =>
            CompletedPart.builder()
              .partNumber(partNum)
              .eTag(resp.eTag())
              .build()
          }
      }
    }.whenComplete { (_, err) =>
      slabPool.releaseSlab(slab)
      if (err != null) {
        firstAsyncError.compareAndSet(null, unwrapError(err))
      }
    }
    partFutures += partFut
  }

  private def onCurrentSlabFilled(): Unit = {
    val filled = currentSlab
    currentSlab = null
    if (multipartInitiated) {
      submitPartUpload(filled)
    } else {
      stagedFullSlabs += filled
    }
  }

  @throws[IOException]
  override def write(b: Int): Unit = {
    singleByteScratch(0) = b.toByte
    write(singleByteScratch, 0, 1)
  }

  @throws[IOException]
  override def write(b: Array[Byte], off: Int, len: Int): Unit = {
    if (b == null) {
      throw new NullPointerException("b can't be null")
    }
    if (off < 0 || len < 0 || off > b.length - len) {
      throw new IndexOutOfBoundsException(s"off=$off, len=$len, arrayLen=${b.length}")
    }
    checkOpenAndHealthy()
    if (len == 0) {
      return
    }
    try {
      var cursor = off
      var remaining = len
      while (remaining > 0) {
        checkOpenAndHealthy()
        if (!multipartInitiated &&
            !S3CrtOutputFile.shouldUseSinglePut(totalBytesWritten + remaining,
              multipartThresholdBytes) &&
            stagedFullSlabs.nonEmpty) {
          startMultipartIfNeeded()
        }
        val slab = ensureCurrentSlab()
        val toPut = math.min(remaining, slab.remaining())
        slab.put(b, cursor, toPut)
        cursor += toPut
        remaining -= toPut
        totalBytesWritten += toPut
        if (!slab.hasRemaining) {
          onCurrentSlabFilled()
          if (!multipartInitiated &&
              !S3CrtOutputFile.shouldUseSinglePut(totalBytesWritten, multipartThresholdBytes)) {
            startMultipartIfNeeded()
          }
        }
      }
    } catch {
      case t: Throwable =>
        abortInternalQuietly()
        throw S3CrtClientManager.toIOException("Failed writing bytes to S3 CRT stream", t)
    }
  }

  @throws[IOException]
  override def writeFromHostBuffer(
      buffer: HostMemoryBuffer,
      offset: Long,
      length: Long): Unit = {
    Objects.requireNonNull(buffer, "buffer can't be null")
    if (offset < 0L || length < 0L || offset + length > buffer.getLength) {
      throw new IndexOutOfBoundsException(
        s"offset=$offset, length=$length, bufferLength=${buffer.getLength}")
    }
    checkOpenAndHealthy()
    if (length == 0L) {
      return
    }
    try {
      var curOffset = offset
      var remaining = length
      while (remaining > 0L) {
        checkOpenAndHealthy()
        if (!multipartInitiated &&
            !S3CrtOutputFile.shouldUseSinglePut(totalBytesWritten + remaining,
              multipartThresholdBytes) &&
            stagedFullSlabs.nonEmpty) {
          startMultipartIfNeeded()
        }
        val slab = ensureCurrentSlab()
        val toCopy = math.min(remaining, slab.remaining().toLong).toInt
        val srcView = buffer.asByteBuffer(curOffset, toCopy)
        slab.put(srcView)
        curOffset += toCopy
        remaining -= toCopy
        totalBytesWritten += toCopy
        if (!slab.hasRemaining) {
          onCurrentSlabFilled()
          if (!multipartInitiated &&
              !S3CrtOutputFile.shouldUseSinglePut(totalBytesWritten, multipartThresholdBytes)) {
            startMultipartIfNeeded()
          }
        }
      }
    } catch {
      case t: Throwable =>
        abortInternalQuietly()
        throw S3CrtClientManager.toIOException(
          "Failed writing HostMemoryBuffer to S3 CRT stream", t)
    }
  }

  @throws[IOException]
  override def flush(): Unit = {
    checkOpenAndHealthy()
  }

  private def releaseUncommittedSlabs(): Unit = {
    if (currentSlab != null) {
      val s = currentSlab
      currentSlab = null
      slabPool.releaseSlab(s)
    }
    var i = 0
    while (i < stagedFullSlabs.size) {
      val s = stagedFullSlabs(i)
      if (s != null) {
        stagedFullSlabs(i) = null
        slabPool.releaseSlab(s)
      }
      i += 1
    }
    stagedFullSlabs.clear()
  }

  private def abortMultipartBestEffort(): Unit = {
    val uidFut = uploadIdFuture
    if (uidFut != null) {
      uidFut.whenComplete { (uploadId, err) =>
        if (err == null && uploadId != null) {
          val abortReq = AbortMultipartUploadRequest.builder()
            .bucket(location.bucket)
            .key(location.key)
            .uploadId(uploadId)
            .build()
          s3Client.abortMultipartUpload(abortReq).whenComplete { (_, abortErr) =>
            if (abortErr != null) {
              logDebug(s"Best-effort AbortMultipartUpload failed for " +
                s"s3://${location.bucket}/${location.key} uploadId=$uploadId", abortErr)
            }
          }
        }
      }
    }
  }

  private val releasedOpenCount = new java.util.concurrent.atomic.AtomicBoolean(false)

  private def decrementOpenCountOnce(): Unit = {
    if (releasedOpenCount.compareAndSet(false, true)) {
      S3CrtOutputFile.activeOpenStreams.decrementAndGet()
    }
  }

  private def abortInternalQuietly(): Unit = {
    if (!aborted) {
      aborted = true
      closed = true
      decrementOpenCountOnce()
      taskStateOpt.foreach(_.unregisterOpenStream(this))
      releaseUncommittedSlabs()
      partFutures.foreach(_.cancel(true))
      partFutures.clear()
      abortMultipartBestEffort()
    }
  }

  @throws[IOException]
  override def abortStream(): Unit = {
    abortInternalQuietly()
  }

  private[hadoop] def abortIfUnclosed(): Unit = {
    if (!closed && !aborted) {
      abortInternalQuietly()
    }
  }

  private def buildCloseCompletionFuture(): CompletableFuture[Void] = {
    if (!multipartInitiated &&
        S3CrtOutputFile.shouldUseSinglePut(totalBytesWritten, multipartThresholdBytes)) {
      // Single-shot PutObject fast path: zero CreateMultipartUpload / CompleteMultipartUpload!
      val ownedSlabs = mutable.ArrayBuffer.empty[ByteBuffer]
      stagedFullSlabs.foreach { s =>
        if (s != null) ownedSlabs += s
      }
      stagedFullSlabs.clear()
      if (currentSlab != null) {
        if (currentSlab.position() > 0) {
          ownedSlabs += currentSlab
        } else {
          slabPool.releaseSlab(currentSlab)
        }
        currentSlab = null
      }

      val putReq = PutObjectRequest.builder()
        .bucket(location.bucket)
        .key(location.key)
        .contentLength(totalBytesWritten)
        .build()

      val body = if (ownedSlabs.isEmpty) {
        AsyncRequestBody.empty()
      } else {
        val views = ownedSlabs.map { s =>
          s.flip()
          s.slice()
        }.toArray
        AsyncRequestBody.fromRemainingByteBuffersUnsafe(views: _*)
      }

      s3Client.putObject(putReq, body)
        .thenAccept(_ => ())
        .whenComplete { (_, _) =>
          ownedSlabs.foreach(slabPool.releaseSlab)
        }
    } else {
      // Streaming multipart upload completion path
      startMultipartIfNeeded()
      if (currentSlab != null) {
        if (currentSlab.position() > 0) {
          val tail = currentSlab
          currentSlab = null
          submitPartUpload(tail)
        } else {
          val emptyTail = currentSlab
          currentSlab = null
          slabPool.releaseSlab(emptyTail)
        }
      }

      val partsSnapshot = partFutures.toArray
      CompletableFuture.allOf(partsSnapshot: _*).thenCompose[Void] { _ =>
        val completedParts = partsSnapshot
          .map(_.join())
          .sortBy(_.partNumber().intValue())
          .toSeq
          .asJava
        uploadIdFuture.thenCompose[Void] { uploadId =>
          val completeReq = CompleteMultipartUploadRequest.builder()
            .bucket(location.bucket)
            .key(location.key)
            .uploadId(uploadId)
            .multipartUpload(CompletedMultipartUpload.builder().parts(completedParts).build())
            .build()
          s3Client.completeMultipartUpload(completeReq).thenAccept(_ => ())
        }
      }.whenComplete { (_, err) =>
        if (err != null) {
          abortMultipartBestEffort()
        }
      }
    }
  }

  @throws[IOException]
  override def close(): Unit = {
    if (aborted || closed) {
      return
    }
    val asyncErr = firstAsyncError.get()
    if (asyncErr != null) {
      abortInternalQuietly()
      throw S3CrtClientManager.toIOException(
        s"Async S3 upload failed before close for s3://${location.bucket}/${location.key}",
        asyncErr)
    }

    closed = true
    decrementOpenCountOnce()
    taskStateOpt.foreach(_.unregisterOpenStream(this))

    val closeFut = try {
      buildCloseCompletionFuture()
    } catch {
      case t: Throwable =>
        abortInternalQuietly()
        throw S3CrtClientManager.toIOException(
          s"Failed initiating S3 close for s3://${location.bucket}/${location.key}", t)
    }

    taskStateOpt match {
      case Some(taskState) if !taskState.isAborted =>
        // Overlap multiple per-task file closes and await them together in commitTask().
        val trackedFut: CompletableFuture[Void] = if (onCloseBytes != null) {
          val written = totalBytesWritten
          closeFut.thenAccept(_ => onCloseBytes.accept(written))
        } else {
          closeFut
        }
        taskState.registerPendingClose(trackedFut)
      case _ =>
        if (Thread.currentThread() eq owningThread) {
          Option(TaskContext.get()).foreach(GpuSemaphore.releaseIfNecessary)
        }
        try {
          closeFut.get()
          if (onCloseBytes != null) {
            onCloseBytes.accept(totalBytesWritten)
          }
        } catch {
          case e: ExecutionException =>
            throw S3CrtClientManager.toIOException(
              s"Failed completing S3 upload for s3://${location.bucket}/${location.key}",
              unwrapError(e))
          case ie: InterruptedException =>
            closeFut.cancel(true)
            abortMultipartBestEffort()
            Thread.currentThread().interrupt()
            throw new IOException(
              s"Interrupted closing S3 stream for s3://${location.bucket}/${location.key}", ie)
        }
    }
  }
}
