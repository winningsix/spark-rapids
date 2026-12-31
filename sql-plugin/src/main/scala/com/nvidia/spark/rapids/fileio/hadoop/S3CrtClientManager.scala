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
import java.net.URI
import java.nio.ByteBuffer
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, ConcurrentLinkedQueue, ExecutionException}
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.ReentrantLock

import scala.collection.JavaConverters._
import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuSemaphore, RapidsConf, TaskRegistryTracker}
import com.nvidia.spark.rapids.fileio.AbortableOutputStream
import org.apache.hadoop.conf.Configuration
import software.amazon.awssdk.auth.credentials.{AwsBasicCredentials, AwsCredentialsProvider, AwsSessionCredentials, DefaultCredentialsProvider, StaticCredentialsProvider}
import software.amazon.awssdk.regions.Region
import software.amazon.awssdk.services.s3.{S3AsyncClient, S3CrtAsyncClientBuilder}
import software.amazon.awssdk.services.s3.model.{Delete, DeleteObjectsRequest, ObjectIdentifier}

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging

/** Parsed S3 `(bucket, key)` location. */
final case class S3Location(bucket: String, key: String)

/** Per-executor S3 CRT client configuration key. */
private[hadoop] final case class S3ClientKey(
    region: String,
    endpointOverride: Option[URI],
    pathStyle: Boolean,
    accessKeyIdOpt: Option[String],
    sessionTokenHashOpt: Option[Int],
    targetThroughputGbps: Double,
    minimumPartSizeBytes: Long,
    thresholdBytes: Long,
    maxConcurrency: Int,
    checksumValidation: Boolean)

/**
 * Bounded off-heap `DirectByteBuffer` slab pool with deadlock-free memory throttling.
 *
 * Recycles direct buffers across S3 CRT multipart uploads and small-file `PutObject` writes so
 * high-volume stages do not churn `ByteBuffer.allocateDirect` or exhaust `-XX:MaxDirectMemorySize`.
 */
final class S3CrtSlabPool(
    val slabSizeBytes: Int,
    val maxInFlightBytes: Long,
    maxPooledSlabs: Int = 64) {

  private val freeQueue = new ConcurrentLinkedQueue[ByteBuffer]()
  private val pooledCount = new AtomicInteger(0)
  private val lock = new ReentrantLock()
  private val availableCond = lock.newCondition()
  private var inFlightBytes: Long = 0L
  private var activeSlabs: Int = 0

  def acquireSlab(owningThread: Thread): ByteBuffer = {
    lock.lockInterruptibly()
    try {
      while (activeSlabs > 0 && inFlightBytes + slabSizeBytes > maxInFlightBytes) {
        if (Thread.currentThread() eq owningThread) {
          Option(TaskContext.get()).foreach(GpuSemaphore.releaseIfNecessary)
        }
        TaskRegistryTracker.withRmmPoolWait {
          availableCond.await()
        }
      }
      inFlightBytes += slabSizeBytes
      activeSlabs += 1
    } finally {
      lock.unlock()
    }

    var succeeded = false
    try {
      val cached = freeQueue.poll()
      val buf = if (cached != null) {
        pooledCount.decrementAndGet()
        cached.clear()
        cached
      } else {
        ByteBuffer.allocateDirect(slabSizeBytes)
      }
      succeeded = true
      buf
    } finally {
      if (!succeeded) {
        releaseBudgetOnly()
      }
    }
  }

  def releaseSlab(slab: ByteBuffer): Unit = {
    if (slab != null) {
      slab.clear()
      if (slab.capacity() == slabSizeBytes && pooledCount.incrementAndGet() <= maxPooledSlabs) {
        freeQueue.offer(slab)
      } else if (slab.capacity() == slabSizeBytes) {
        pooledCount.decrementAndGet()
      }
    }
    releaseBudgetOnly()
  }

  private def releaseBudgetOnly(): Unit = {
    lock.lock()
    try {
      inFlightBytes = math.max(0L, inFlightBytes - slabSizeBytes)
      activeSlabs = math.max(0, activeSlabs - 1)
      availableCond.signalAll()
    } finally {
      lock.unlock()
    }
  }

  def currentInFlightBytes: Long = {
    lock.lock()
    try {
      inFlightBytes
    } finally {
      lock.unlock()
    }
  }

  def clear(): Unit = {
    freeQueue.clear()
    pooledCount.set(0)
  }
}

/**
 * Tracks open streams, deferred close futures, and created S3 keys for an active Spark task
 * attempt under `S3DirectWriteCommitProtocol`.
 */
final class S3TaskAttemptState(val taskAttemptId: Long) {
  private val lock = new Object()
  private val openStreams = mutable.HashSet.empty[AbortableOutputStream]
  private val pendingCloseFutures = mutable.ArrayBuffer.empty[CompletableFuture[Void]]
  private val createdLocations = mutable.ArrayBuffer.empty[(S3Location, Configuration)]
  @volatile private var aborted = false

  def isAborted: Boolean = aborted

  def recordCreatedObject(loc: S3Location, conf: Configuration): Unit = lock.synchronized {
    if (aborted) {
      throw new IOException(s"Task attempt $taskAttemptId has already been aborted")
    }
    createdLocations += ((loc, conf))
  }

  def registerOpenStream(stream: AbortableOutputStream): Unit = lock.synchronized {
    if (aborted) {
      throw new IOException(s"Task attempt $taskAttemptId has already been aborted")
    }
    openStreams += stream
  }

  def unregisterOpenStream(stream: AbortableOutputStream): Unit = lock.synchronized {
    openStreams -= stream
  }

  def registerPendingClose(future: CompletableFuture[Void]): Unit = lock.synchronized {
    if (aborted) {
      future.cancel(true)
      throw new IOException(s"Task attempt $taskAttemptId has already been aborted")
    }
    pendingCloseFutures += future
  }

  def awaitAllPendingCloses(): Seq[S3Location] = {
    val futures = lock.synchronized {
      pendingCloseFutures.toArray
    }
    if (futures.nonEmpty) {
      Option(TaskContext.get()).foreach(GpuSemaphore.releaseIfNecessary)
      try {
        CompletableFuture.allOf(futures: _*).get()
      } catch {
        case e: ExecutionException =>
          throw S3CrtClientManager.toIOException("Failed to commit S3 CRT output file", e.getCause)
        case ie: InterruptedException =>
          Thread.currentThread().interrupt()
          throw new IOException("Interrupted while awaiting S3 CRT output commit", ie)
      }
    }
    lock.synchronized {
      createdLocations.map(_._1).toSeq
    }
  }

  def abortAndCleanup(): Unit = {
    val (streams, futures, locations) = lock.synchronized {
      aborted = true
      val s = openStreams.toSeq
      openStreams.clear()
      val f = pendingCloseFutures.toSeq
      pendingCloseFutures.clear()
      val l = createdLocations.toSeq
      createdLocations.clear()
      (s, f, l)
    }
    futures.foreach(_.cancel(true))
    streams.foreach { s =>
      try {
        s.abortStream()
      } catch {
        case _: Throwable =>
      }
    }
    if (locations.nonEmpty) {
      val byBucket = locations.groupBy { case (loc, _) => loc.bucket }
      byBucket.foreach { case (bucket, entries) =>
        val sampleConf = entries.head._2
        val keys = entries.map(_._1.key).distinct
        S3CrtClientManager.deleteKeysBestEffort(bucket, keys, sampleConf)
      }
    }
  }
}

/**
 * Shared per-executor manager for high-throughput `S3AsyncClient` CRT instances and pooled
 * off-heap write slabs.
 */
object S3CrtClientManager extends Logging {
  S3CrtAvailability.managerLoaded.set(true)

  private val AWS_STANDARD_ENDPOINT_RE =
    """^https?://s3[.-]([a-z0-9-]+)\.amazonaws\.com/?$""".r
  private val AWS_BARE_ENDPOINT_RE =
    """^s3[.-]([a-z0-9-]+)\.amazonaws\.com$""".r

  private val clients = new ConcurrentHashMap[S3ClientKey, S3AsyncClient]()
  private val slabPools = new ConcurrentHashMap[(Int, Long), S3CrtSlabPool]()
  private val taskStates = new ConcurrentHashMap[Long, S3TaskAttemptState]()
  private val threadTaskState = new ThreadLocal[S3TaskAttemptState]()

  @volatile private var clientOverrideForTests: Option[S3AsyncClient] = None

  def setClientOverrideForTests(overrideOpt: Option[S3AsyncClient]): Unit = {
    clientOverrideForTests = overrideOpt
    S3CrtAvailability.hasTestClientOverride = overrideOpt.isDefined
  }

  def beginTaskAttempt(taskAttemptId: Long): S3TaskAttemptState = {
    val state = new S3TaskAttemptState(taskAttemptId)
    val prev = taskStates.put(taskAttemptId, state)
    if (prev != null) {
      prev.abortAndCleanup()
    }
    threadTaskState.set(state)
    state
  }

  def currentTaskAttemptState(): Option[S3TaskAttemptState] = {
    Option(TaskContext.get())
      .flatMap(tc => Option(taskStates.get(tc.taskAttemptId())))
      .orElse(Option(threadTaskState.get()).filter(!_.isAborted))
  }

  def finishTaskAttempt(taskAttemptId: Long): Option[S3TaskAttemptState] = {
    val curTl = threadTaskState.get()
    if (curTl != null && curTl.taskAttemptId == taskAttemptId) {
      threadTaskState.remove()
    }
    Option(taskStates.remove(taskAttemptId))
  }

  def parseS3Uri(uri: URI): S3Location = {
    if (uri == null || !S3CrtAvailability.isS3Scheme(uri.getScheme)) {
      throw new IllegalArgumentException(s"Invalid S3 URI: $uri")
    }
    val bucket = Option(uri.getHost)
      .filter(_.nonEmpty)
      .orElse(Option(uri.getAuthority).filter(_.nonEmpty))
      .getOrElse(throw new IllegalArgumentException(s"Missing S3 bucket in URI: $uri"))
    val rawPath = Option(uri.getPath).getOrElse("")
    val key = rawPath.stripPrefix("/")
    if (key.isEmpty) {
      throw new IllegalArgumentException(s"Missing S3 object key in URI: $uri")
    }
    S3Location(bucket, key)
  }

  private def getS3aProp(conf: Configuration, bucket: String, suffix: String): Option[String] = {
    if (conf == null) {
      None
    } else {
      Option(conf.get(s"fs.s3a.bucket.$bucket.$suffix"))
        .map(_.trim)
        .filter(_.nonEmpty)
        .orElse(Option(conf.get(s"fs.s3a.$suffix")).map(_.trim).filter(_.nonEmpty))
    }
  }

  private[hadoop] def resolveRegionAndEndpoint(
      bucket: String,
      conf: Configuration): (String, Option[URI], Boolean) = {
    val explicitPathStyle = getS3aProp(conf, bucket, "path.style.access")
      .exists(_.equalsIgnoreCase("true"))
    val sslEnabled = getS3aProp(conf, bucket, "connection.ssl.enabled")
      .forall(!_.equalsIgnoreCase("false"))
    val rawEndpointOpt = getS3aProp(conf, bucket, "endpoint")

    val endpointRegionOpt = rawEndpointOpt.flatMap {
      case AWS_STANDARD_ENDPOINT_RE(r) => Some(r)
      case AWS_BARE_ENDPOINT_RE(r) => Some(r)
      case _ => None
    }

    val region = getS3aProp(conf, bucket, "endpoint.region")
      .orElse(endpointRegionOpt)
      .orElse(Option(System.getProperty("aws.region")).map(_.trim).filter(_.nonEmpty))
      .orElse(Option(System.getenv("AWS_REGION")).map(_.trim).filter(_.nonEmpty))
      .getOrElse("us-east-1")

    // Keep native virtual-hosted DNS resolution for standard AWS regional endpoints unless
    // path-style access is explicitly requested, allowing CRT to spread traffic across S3 VIPs.
    val endpointOverrideOpt = rawEndpointOpt.flatMap { raw =>
      val isStandardAws = endpointRegionOpt.isDefined && sslEnabled && !explicitPathStyle
      if (isStandardAws) {
        None
      } else if (raw.startsWith("http://") || raw.startsWith("https://")) {
        Some(URI.create(raw))
      } else {
        val scheme = if (sslEnabled) "https://" else "http://"
        Some(URI.create(scheme + raw))
      }
    }

    val usePathStyle = explicitPathStyle ||
      endpointOverrideOpt.exists(u => u.getHost == "127.0.0.1" || u.getHost == "localhost")

    (region, endpointOverrideOpt, usePathStyle)
  }

  private def resolveCredentials(
      bucket: String,
      conf: Configuration): (AwsCredentialsProvider, Option[String], Option[Int]) = {
    val accessKeyOpt = getS3aProp(conf, bucket, "access.key")
    val secretKeyOpt = getS3aProp(conf, bucket, "secret.key")
    (accessKeyOpt, secretKeyOpt) match {
      case (Some(ak), Some(sk)) =>
        getS3aProp(conf, bucket, "session.token") match {
          case Some(token) =>
            val provider = StaticCredentialsProvider.create(
              AwsSessionCredentials.create(ak, sk, token))
            (provider, Some(ak), Some(token.hashCode))
          case None =>
            val provider = StaticCredentialsProvider.create(
              AwsBasicCredentials.create(ak, sk))
            (provider, Some(ak), None)
        }
      case _ =>
        (DefaultCredentialsProvider.create(), None, None)
    }
  }

  def getClient(bucket: String, conf: Configuration): S3AsyncClient = {
    clientOverrideForTests match {
      case Some(testClient) => testClient
      case None =>
        val (region, endpointOpt, pathStyle) = resolveRegionAndEndpoint(bucket, conf)
        val (credsProvider, akOpt, tokenHashOpt) = resolveCredentials(bucket, conf)
        val partSize = S3CrtAvailability.getBytesConf(
          RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, 16L * 1024L * 1024L, conf)
        val mpThreshold = S3CrtAvailability.getBytesConf(
          RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key, 32L * 1024L * 1024L, conf)
        val targetGbps = S3CrtAvailability.getDoubleConf(
          RapidsConf.S3_CRT_TARGET_THROUGHPUT_GBPS.key, 100.0, conf)
        val maxConcurrency = S3CrtAvailability.getIntConf(
          RapidsConf.S3_CRT_MAX_CONCURRENCY.key, 512, conf)
        val checksumValidation = S3CrtAvailability.getBooleanConf(
          RapidsConf.S3_CRT_CHECKSUM_VALIDATION_ENABLED.key, defaultVal = false, conf)

        val minPartForCrt = math.max(5L * 1024L * 1024L, partSize)
        val thresholdForCrt = math.max(minPartForCrt, math.max(64L * 1024L * 1024L, mpThreshold))

        val key = S3ClientKey(
          region = region,
          endpointOverride = endpointOpt,
          pathStyle = pathStyle,
          accessKeyIdOpt = akOpt,
          sessionTokenHashOpt = tokenHashOpt,
          targetThroughputGbps = targetGbps,
          minimumPartSizeBytes = minPartForCrt,
          thresholdBytes = thresholdForCrt,
          maxConcurrency = maxConcurrency,
          checksumValidation = checksumValidation)

        clients.computeIfAbsent(key, _ => buildCrtClient(key, credsProvider))
    }
  }

  private def buildCrtClient(
      key: S3ClientKey,
      credsProvider: AwsCredentialsProvider): S3AsyncClient = {
    val builder: S3CrtAsyncClientBuilder = S3AsyncClient.crtBuilder()
      .region(Region.of(key.region))
      .credentialsProvider(credsProvider)
      .targetThroughputInGbps(key.targetThroughputGbps)
      .minimumPartSizeInBytes(key.minimumPartSizeBytes)
      .thresholdInBytes(key.thresholdBytes)
      .maxConcurrency(key.maxConcurrency)
      .initialReadBufferSizeInBytes(32L * 1024L * 1024L)
      .forcePathStyle(key.pathStyle)

    key.endpointOverride.foreach(builder.endpointOverride)
    if (!key.checksumValidation) {
      if (!configureWhenRequiredChecksumsIfPresent(builder)) {
        builder.checksumValidationEnabled(false)
      }
    } else {
      builder.checksumValidationEnabled(true)
    }
    logInfo(s"Initialized S3 CRT async client (region=${key.region}, " +
      s"endpoint=${key.endpointOverride.getOrElse("aws-default")}, " +
      s"targetGbps=${key.targetThroughputGbps}, partSize=${key.minimumPartSizeBytes}, " +
      s"maxConcurrency=${key.maxConcurrency})")
    builder.build()
  }

  /**
   * AWS SDK 2.30+ defaults request/response checksum calculation to `WHEN_SUPPORTED`, adding
   * software CRC passes across every uploaded/downloaded part, and forbids combining the new
   * methods with deprecated `checksumValidationEnabled`. Returns `true` when SDK 2.30+ methods
   * were configured reflectively.
   */
  private def configureWhenRequiredChecksumsIfPresent(
      builder: S3CrtAsyncClientBuilder): Boolean = {
    try {
      val loader = builder.getClass.getClassLoader
      val reqEnumCls = Class.forName(
        "software.amazon.awssdk.core.checksums.RequestChecksumCalculation", false, loader)
      val reqWhenRequired = reqEnumCls.getMethod("valueOf", classOf[String])
        .invoke(null, "WHEN_REQUIRED")
      classOf[S3CrtAsyncClientBuilder]
        .getMethod("requestChecksumCalculation", reqEnumCls)
        .invoke(builder, reqWhenRequired)

      val respEnumCls = Class.forName(
        "software.amazon.awssdk.core.checksums.ResponseChecksumValidation", false, loader)
      val respWhenRequired = respEnumCls.getMethod("valueOf", classOf[String])
        .invoke(null, "WHEN_REQUIRED")
      classOf[S3CrtAsyncClientBuilder]
        .getMethod("responseChecksumValidation", respEnumCls)
        .invoke(builder, respWhenRequired)
      true
    } catch {
      case _: ReflectiveOperationException | _: LinkageError => false
    }
  }

  def getSlabPool(conf: Configuration): S3CrtSlabPool = {
    val partSizeLong = S3CrtAvailability.getBytesConf(
      RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, 16L * 1024L * 1024L, conf)
    require(partSizeLong > 0L && partSizeLong <= Int.MaxValue,
      s"Invalid S3 CRT part size: $partSizeLong")
    val partSize = partSizeLong.toInt
    val maxInFlight = S3CrtAvailability.getBytesConf(
      RapidsConf.S3_CRT_WRITE_MAX_IN_FLIGHT_BYTES.key, 4L * 1024L * 1024L * 1024L, conf)
    slabPools.computeIfAbsent((partSize, maxInFlight),
      key => new S3CrtSlabPool(key._1, key._2))
  }

  def deleteKeysBestEffort(bucket: String, keys: Seq[String], conf: Configuration): Unit = {
    if (keys.isEmpty) {
      return
    }
    try {
      val client = getClient(bucket, conf)
      val futures = keys.grouped(1000).map { batch =>
        val ids = batch.map(k => ObjectIdentifier.builder().key(k).build()).asJava
        val req = DeleteObjectsRequest.builder()
          .bucket(bucket)
          .delete(Delete.builder().objects(ids).quiet(true).build())
          .build()
        client.deleteObjects(req)
      }.toArray
      CompletableFuture.allOf(futures: _*).get()
    } catch {
      case t: Throwable =>
        logWarning(s"Best-effort S3 batch delete failed for bucket=$bucket " +
          s"(${keys.size} keys)", t)
    }
  }

  def toIOException(msg: String, cause: Throwable): IOException = cause match {
    case ioe: IOException => ioe
    case other if other != null => new IOException(s"$msg: ${other.getMessage}", other)
    case _ => new IOException(msg)
  }

  def shutdown(): Unit = {
    taskStates.values().asScala.foreach(_.abortAndCleanup())
    taskStates.clear()
    slabPools.values().asScala.foreach(_.clear())
    slabPools.clear()
    val iter = clients.values().iterator()
    while (iter.hasNext) {
      val c = iter.next()
      try {
        c.close()
      } catch {
        case _: Throwable =>
      }
    }
    clients.clear()
  }
}
