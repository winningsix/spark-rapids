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

import java.io.{ByteArrayOutputStream, EOFException, FileNotFoundException, IOException}
import java.lang.reflect.{InvocationHandler, Method, Proxy}
import java.net.{InetSocketAddress, URI}
import java.nio.ByteBuffer
import java.time.Instant
import java.util.{Arrays, Collections}
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, Executors}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{RapidsConf, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.sun.net.httpserver.{HttpExchange, HttpServer}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileStatus, FileSystem, FSDataInputStream, FSDataOutputStream, Path}
import org.apache.hadoop.fs.permission.FsPermission
import org.apache.hadoop.mapreduce.{JobID, TaskAttemptID, TaskID, TaskType}
import org.apache.hadoop.mapreduce.task.{JobContextImpl, TaskAttemptContextImpl}
import org.apache.hadoop.util.Progressable
import org.reactivestreams.{Subscriber, Subscription}
import org.scalatest.BeforeAndAfterEach
import software.amazon.awssdk.core.async.{AsyncRequestBody, AsyncResponseTransformer, SdkPublisher}
import software.amazon.awssdk.services.s3.S3AsyncClient
import software.amazon.awssdk.services.s3.model._

import org.apache.spark.sql.rapids.{GpuFileSourceScanExec, S3DirectWriteCommitProtocol}

/**
 * In-memory `S3AsyncClient` proxy recording request counts and supporting fault injection for
 * deterministic unit and mutation testing of `S3CrtOutputFile`, `S3CrtInputFile`, and
 * `S3DirectWriteCommitProtocol`.
 */
class InMemoryS3Store {
  val objects = new ConcurrentHashMap[(String, String), Array[Byte]]()
  val activeUploads =
    new ConcurrentHashMap[String, (String, String, ConcurrentHashMap[Int, Array[Byte]])]()
  val abortedUploadIds = ConcurrentHashMap.newKeySet[String]()

  val putObjectCount = new AtomicInteger(0)
  val createMultipartCount = new AtomicInteger(0)
  val uploadPartCount = new AtomicInteger(0)
  val completeMultipartCount = new AtomicInteger(0)
  val abortMultipartCount = new AtomicInteger(0)
  val getObjectCount = new AtomicInteger(0)
  val headObjectCount = new AtomicInteger(0)
  val deleteObjectsCount = new AtomicInteger(0)
  private val uploadSeq = new AtomicInteger(1)

  @volatile var failUploadPartNumber: Int = -1

  def resetCounters(): Unit = {
    putObjectCount.set(0)
    createMultipartCount.set(0)
    uploadPartCount.set(0)
    completeMultipartCount.set(0)
    abortMultipartCount.set(0)
    getObjectCount.set(0)
    headObjectCount.set(0)
    deleteObjectsCount.set(0)
    failUploadPartNumber = -1
  }

  private def drainAsyncBody(body: AsyncRequestBody): CompletableFuture[Array[Byte]] = {
    val fut = new CompletableFuture[Array[Byte]]()
    val out = new ByteArrayOutputStream()
    body.subscribe(new Subscriber[ByteBuffer] {
      override def onSubscribe(s: Subscription): Unit = s.request(Long.MaxValue)
      override def onNext(bb: ByteBuffer): Unit = {
        val copy = new Array[Byte](bb.remaining())
        bb.duplicate().get(copy)
        out.write(copy)
      }
      override def onError(t: Throwable): Unit = fut.completeExceptionally(t)
      override def onComplete(): Unit = fut.complete(out.toByteArray)
    })
    fut
  }

  private def sliceForRange(data: Array[Byte], rangeHeader: String): Array[Byte] = {
    if (rangeHeader == null || rangeHeader.isEmpty) {
      data
    } else if (rangeHeader.startsWith("bytes=-")) {
      val suffix = rangeHeader.stripPrefix("bytes=-").toInt
      val take = math.min(suffix, data.length)
      Arrays.copyOfRange(data, data.length - take, data.length)
    } else if (rangeHeader.startsWith("bytes=")) {
      val parts = rangeHeader.stripPrefix("bytes=").split("-")
      val start = parts(0).toInt
      val endInclusive = if (parts.length > 1 && parts(1).nonEmpty) {
        math.min(parts(1).toInt, data.length - 1)
      } else {
        data.length - 1
      }
      if (start >= data.length || endInclusive < start) {
        Array.emptyByteArray
      } else {
        Arrays.copyOfRange(data, start, endInclusive + 1)
      }
    } else {
      throw new IllegalArgumentException(s"Unsupported Range header: $rangeHeader")
    }
  }

  def newClient(): S3AsyncClient = {
    val handler = new InvocationHandler {
      override def invoke(proxy: Any, method: Method, args: Array[AnyRef]): AnyRef = {
        method.getName match {
          case "putObject" if args != null && args.length == 2 &&
              args(0).isInstanceOf[PutObjectRequest] &&
              args(1).isInstanceOf[AsyncRequestBody] =>
            val req = args(0).asInstanceOf[PutObjectRequest]
            val body = args(1).asInstanceOf[AsyncRequestBody]
            putObjectCount.incrementAndGet()
            drainAsyncBody(body).thenApply[PutObjectResponse] { bytes =>
              objects.put((req.bucket(), req.key()), bytes)
              PutObjectResponse.builder().eTag("\"etag-put\"").build()
            }

          case "createMultipartUpload" if args != null && args.length == 1 &&
              args(0).isInstanceOf[CreateMultipartUploadRequest] =>
            val req = args(0).asInstanceOf[CreateMultipartUploadRequest]
            createMultipartCount.incrementAndGet()
            val uid = s"upload-${uploadSeq.getAndIncrement()}"
            activeUploads.put(uid,
              (req.bucket(), req.key(), new ConcurrentHashMap[Int, Array[Byte]]()))
            CompletableFuture.completedFuture(
              CreateMultipartUploadResponse.builder().uploadId(uid).build())

          case "uploadPart" if args != null && args.length == 2 &&
              args(0).isInstanceOf[UploadPartRequest] &&
              args(1).isInstanceOf[AsyncRequestBody] =>
            val req = args(0).asInstanceOf[UploadPartRequest]
            val body = args(1).asInstanceOf[AsyncRequestBody]
            uploadPartCount.incrementAndGet()
            if (req.partNumber().intValue() == failUploadPartNumber) {
              val failed = new CompletableFuture[UploadPartResponse]()
              failed.completeExceptionally(
                new IOException(s"injected failure on part ${req.partNumber()}"))
              failed
            } else {
              drainAsyncBody(body).thenApply[UploadPartResponse] { bytes =>
                val entry = activeUploads.get(req.uploadId())
                if (entry == null) {
                  throw new IOException(s"Unknown uploadId ${req.uploadId()}")
                }
                entry._3.put(req.partNumber().intValue(), bytes)
                UploadPartResponse.builder().eTag(s"etag-${req.partNumber()}").build()
              }
            }

          case "completeMultipartUpload" if args != null && args.length == 1 &&
              args(0).isInstanceOf[CompleteMultipartUploadRequest] =>
            val req = args(0).asInstanceOf[CompleteMultipartUploadRequest]
            completeMultipartCount.incrementAndGet()
            val entry = activeUploads.remove(req.uploadId())
            if (entry == null) {
              val failed = new CompletableFuture[CompleteMultipartUploadResponse]()
              failed.completeExceptionally(new IOException(s"Unknown uploadId ${req.uploadId()}"))
              failed
            } else {
              val combined = new ByteArrayOutputStream()
              val parts = req.multipartUpload().parts().asScala
              var prevPart = 0
              parts.foreach { cp =>
                val pNum = cp.partNumber().intValue()
                assert(pNum > prevPart, s"Parts out of order: $prevPart then $pNum")
                prevPart = pNum
                val partBytes = entry._3.get(pNum)
                assert(partBytes != null, s"Missing uploaded bytes for part $pNum")
                combined.write(partBytes)
              }
              objects.put((entry._1, entry._2), combined.toByteArray)
              CompletableFuture.completedFuture(
                CompleteMultipartUploadResponse.builder().eTag("\"etag-mp\"").build())
            }

          case "abortMultipartUpload" if args != null && args.length == 1 &&
              args(0).isInstanceOf[AbortMultipartUploadRequest] =>
            val req = args(0).asInstanceOf[AbortMultipartUploadRequest]
            abortMultipartCount.incrementAndGet()
            activeUploads.remove(req.uploadId())
            abortedUploadIds.add(req.uploadId())
            CompletableFuture.completedFuture(AbortMultipartUploadResponse.builder().build())

          case "headObject" if args != null && args.length == 1 &&
              args(0).isInstanceOf[HeadObjectRequest] =>
            val req = args(0).asInstanceOf[HeadObjectRequest]
            headObjectCount.incrementAndGet()
            val bytes = objects.get((req.bucket(), req.key()))
            if (bytes == null) {
              val failed = new CompletableFuture[HeadObjectResponse]()
              failed.completeExceptionally(
                NoSuchKeyException.builder().message("Not found").build())
              failed
            } else {
              CompletableFuture.completedFuture(
                HeadObjectResponse.builder()
                  .contentLength(bytes.length.toLong)
                  .lastModified(Instant.ofEpochMilli(1700000000000L))
                  .build())
            }

          case "getObject" if args != null && args.length == 2 &&
              args(0).isInstanceOf[GetObjectRequest] &&
              args(1).isInstanceOf[AsyncResponseTransformer[_, _]] =>
            val req = args(0).asInstanceOf[GetObjectRequest]
            val transformer = args(1)
              .asInstanceOf[AsyncResponseTransformer[GetObjectResponse, AnyRef]]
            getObjectCount.incrementAndGet()
            val fut = transformer.prepare()
            val bytes = objects.get((req.bucket(), req.key()))
            if (bytes == null) {
              val err = NoSuchKeyException.builder().message(s"Missing ${req.key()}").build()
              transformer.exceptionOccurred(err)
            } else {
              val sliced = sliceForRange(bytes, req.range())
              val resp = GetObjectResponse.builder().contentLength(sliced.length.toLong).build()
              transformer.onResponse(resp)
              val pub = new SdkPublisher[ByteBuffer] {
                override def subscribe(s: Subscriber[_ >: ByteBuffer]): Unit = {
                  var completed = false
                  s.onSubscribe(new Subscription {
                    override def request(n: Long): Unit = {
                      if (!completed && n > 0) {
                        completed = true
                        // Deliver in 2 chunks to exercise multi-chunk ByteBuffer streaming
                        val mid = sliced.length / 2
                        if (mid > 0) {
                          s.onNext(ByteBuffer.wrap(sliced, 0, mid))
                        }
                        if (sliced.length - mid > 0) {
                          s.onNext(ByteBuffer.wrap(sliced, mid, sliced.length - mid))
                        }
                        s.onComplete()
                      }
                    }
                    override def cancel(): Unit = {
                      completed = true
                    }
                  })
                }
              }
              transformer.onStream(pub)
            }
            fut

          case "deleteObjects" if args != null && args.length == 1 &&
              args(0).isInstanceOf[DeleteObjectsRequest] =>
            val req = args(0).asInstanceOf[DeleteObjectsRequest]
            deleteObjectsCount.incrementAndGet()
            req.delete().objects().asScala.foreach { oid =>
              objects.remove((req.bucket(), oid.key()))
            }
            CompletableFuture.completedFuture(DeleteObjectsResponse.builder().build())

          case "close" =>
            null

          case "toString" =>
            "InMemoryS3AsyncClient"

          case "hashCode" =>
            Int.box(System.identityHashCode(proxy))

          case "equals" =>
            Boolean.box(proxy.asInstanceOf[AnyRef] eq args(0))

          case other =>
            throw new UnsupportedOperationException(s"Unexpected S3AsyncClient call: $other")
        }
      }
    }
    Proxy.newProxyInstance(
      classOf[S3AsyncClient].getClassLoader,
      Array(classOf[S3AsyncClient]),
      handler).asInstanceOf[S3AsyncClient]
  }
}

/**
 * Metadata-only Hadoop `FileSystem` backed by `S3CrtFileIOSuite.sharedStore` so Spark SQL
 * `df.write.parquet("s3a://...")` and `spark.read.parquet("s3a://...")` can list/check paths
 * while asserting that ZERO data reads or data writes touch Hadoop `FileSystem` streams!
 */
class MetadataOnlyInMemoryS3Fs extends FileSystem {
  private var uri: URI = _
  private var workingDir: Path = new Path("/")

  override def initialize(name: URI, conf: Configuration): Unit = {
    super.initialize(name, conf)
    this.uri = URI.create(s"${name.getScheme}://${name.getHost}")
  }

  override def getUri: URI = uri

  override def open(f: Path, bufferSize: Int): FSDataInputStream =
    throw new AssertionError(s"Hadoop FileSystem.open must not be called on S3 CRT path: $f")

  override def create(
      f: Path,
      permission: FsPermission,
      overwrite: Boolean,
      bufferSize: Int,
      replication: Short,
      blockSize: Long,
      progress: Progressable): FSDataOutputStream =
    throw new AssertionError(s"Hadoop FileSystem.create must not be called on S3 CRT path: $f")

  override def append(f: Path, bufferSize: Int, progress: Progressable): FSDataOutputStream =
    throw new UnsupportedOperationException()

  override def rename(src: Path, dst: Path): Boolean =
    throw new AssertionError(
      s"Hadoop FileSystem.rename must not be called under direct commit: $src -> $dst")

  override def delete(f: Path, recursive: Boolean): Boolean = {
    val bucket = f.toUri.getHost
    val prefix = Option(f.toUri.getPath).getOrElse("").stripPrefix("/")
    val store = S3CrtFileIOSuite.sharedStore
    var removed = false
    store.objects.keys().asScala.toSeq.foreach { case (b, k) =>
      val pfxDir = prefix.stripSuffix("/") + "/"
      if (b == bucket && (k == prefix || (recursive && k.startsWith(pfxDir)))) {
        store.objects.remove((b, k))
        removed = true
      }
    }
    removed
  }

  override def listStatus(f: Path): Array[FileStatus] = {
    val bucket = f.toUri.getHost
    val prefix = Option(f.toUri.getPath).getOrElse("").stripPrefix("/").stripSuffix("/")
    val store = S3CrtFileIOSuite.sharedStore
    val matching = store.objects.asScala.collect {
      case ((b, k), bytes)
          if b == bucket && (prefix.isEmpty || k == prefix || k.startsWith(prefix + "/")) =>
        (k, bytes.length.toLong)
    }.toSeq

    if (matching.isEmpty) {
      throw new FileNotFoundException(s"No such S3 prefix: $f")
    }
    if (matching.size == 1 && matching.head._1 == prefix) {
      return Array(
        new FileStatus(matching.head._2, false, 1, 64L * 1024 * 1024, 1700000000000L, f))
    }

    val childDirs = mutable.HashSet.empty[String]
    val results = mutable.ArrayBuffer.empty[FileStatus]
    val pfxWithSlash = if (prefix.isEmpty) "" else prefix + "/"
    matching.foreach { case (k, len) =>
      val rel = k.stripPrefix(pfxWithSlash)
      val slashIdx = rel.indexOf('/')
      if (slashIdx < 0) {
        val childPath = new Path(s"${uri.toString}/$k")
        results += new FileStatus(len, false, 1, 64L * 1024 * 1024, 1700000000000L, childPath)
      } else {
        val dirName = rel.substring(0, slashIdx)
        if (childDirs.add(dirName)) {
          val dirPath = new Path(s"${uri.toString}/$pfxWithSlash$dirName")
          results += new FileStatus(0L, true, 0, 0L, 1700000000000L, dirPath)
        }
      }
    }
    results.toArray
  }

  override def setWorkingDirectory(new_dir: Path): Unit = {
    workingDir = new_dir
  }

  override def getWorkingDirectory: Path = workingDir

  override def mkdirs(f: Path, permission: FsPermission): Boolean = true

  override def getFileStatus(f: Path): FileStatus = {
    val bucket = f.toUri.getHost
    val key = Option(f.toUri.getPath).getOrElse("").stripPrefix("/").stripSuffix("/")
    val store = S3CrtFileIOSuite.sharedStore
    val exact = store.objects.get((bucket, key))
    if (exact != null) {
      new FileStatus(exact.length.toLong, false, 1, 64L * 1024 * 1024, 1700000000000L, f)
    } else {
      val prefix = if (key.isEmpty) "" else key + "/"
      val hasChildren = store.objects.keys().asScala.exists { case (b, k) =>
        b == bucket && k.startsWith(prefix)
      }
      if (hasChildren) {
        new FileStatus(0L, true, 0, 0L, 1700000000000L, f)
      } else {
        throw new FileNotFoundException(s"Not found: $f")
      }
    }
  }
}

object S3CrtFileIOSuite {
  val sharedStore = new InMemoryS3Store()
}

class S3CrtFileIOSuite extends SparkQueryCompareTestSuite with BeforeAndAfterEach {

  private def store: InMemoryS3Store = S3CrtFileIOSuite.sharedStore

  override def beforeEach(): Unit = {
    super.beforeEach()
    store.objects.clear()
    store.activeUploads.clear()
    store.abortedUploadIds.clear()
    store.resetCounters()
    S3CrtClientManager.setClientOverrideForTests(Some(store.newClient()))
  }

  override def afterEach(): Unit = {
    try {
      S3CrtClientManager.setClientOverrideForTests(None)
      S3CrtClientManager.shutdown()
    } finally {
      super.afterEach()
    }
  }

  test("routing predicates distinguish S3 schemes, custom FileSystems, flags, and __magic paths") {
    val conf = new Configuration(false)
    val io = new HadoopFileIO(conf)

    // Positive S3 schemes route to S3CrtInputFile and S3CrtOutputFile
    for (scheme <- Seq("s3", "s3a", "s3n", "S3A")) {
      assert(io.newInputFile(s"$scheme://test-bucket/obj.parquet", 128L)
        .isInstanceOf[S3CrtInputFile])
      assert(io.newOutputFile(s"$scheme://test-bucket/obj.parquet")
        .isInstanceOf[S3CrtOutputFile])
    }

    // Non-S3 schemes stay on HadoopInputFile / HadoopOutputFile
    val tmpLocal = java.nio.file.Files.createTempFile("s3crt-local-route", ".bin")
    try {
      val localUri = tmpLocal.toUri.toString
      assert(io.newInputFile(localUri, 0L).isInstanceOf[HadoopInputFile])
      assert(io.newOutputFile(localUri).isInstanceOf[HadoopOutputFile])
    } finally {
      java.nio.file.Files.deleteIfExists(tmpLocal)
    }

    // Disabling crtWrite / crtRead routes back to non-CRT implementations
    val disabledConf = new Configuration(false)
    disabledConf.setBoolean(RapidsConf.S3_CRT_WRITE_ENABLED.key, false)
    disabledConf.setBoolean(RapidsConf.S3_CRT_READ_ENABLED.key, false)
    disabledConf.set("fs.s3a.impl", classOf[org.apache.hadoop.fs.RawLocalFileSystem].getName)
    assert(!S3CrtAvailability.isWriteEnabled("s3a", disabledConf))
    assert(!S3CrtAvailability.isReadEnabled("s3a", disabledConf))

    // Custom non-S3A fs.<scheme>.impl disables S3 CRT unless testAllowCustomFsImpl=true
    val customFsConf = new Configuration(false)
    customFsConf.set("fs.s3a.impl", "com.example.CustomS3FileSystem")
    assert(!S3CrtAvailability.usesStandardS3FileSystem("s3a", customFsConf))
    assert(!S3CrtAvailability.isWriteEnabled("s3a", customFsConf))

    // Magic committer staging paths (__magic) must not be intercepted by S3CrtOutputFile
    assert(S3CrtAvailability.usesMagicCommitterStagingPath(
      new Path("s3a://test-bucket/table/__magic_job-123/tasks/part-00000.parquet")))
    assert(!S3CrtAvailability.usesMagicCommitterStagingPath(
      new Path("s3a://test-bucket/table/part-00000.parquet")))
  }

  test("single-shot PutObject vs streaming multipart upload exact threshold boundary") {
    val conf = new Configuration(false)
    conf.set(RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, "64k")
    conf.set(RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key, "128k")
    val io = new HadoopFileIO(conf)
    val pool = S3CrtClientManager.getSlabPool(conf)

    // Case 1: 0-byte empty file -> single PutObject
    withResource(io.newOutputFile("s3a://bkt/empty.bin").create(true)) { _ => }
    assertResult(1)(store.putObjectCount.get())
    assertResult(0)(store.createMultipartCount.get())
    assertResult(0)(store.objects.get(("bkt", "empty.bin")).length)
    assertResult(0L)(pool.currentInFlightBytes)

    // Case 2: Exact boundary (128 KiB == multipartThresholdBytes) -> single PutObject!
    store.resetCounters()
    val exact128k = Array.tabulate[Byte](128 * 1024)(i => (i * 7 + 3).toByte)
    withResource(io.newOutputFile("s3a://bkt/exact128k.bin").create(true)) { out =>
      val crtOut = out.asInstanceOf[S3CrtOutputStream]
      withResource(HostMemoryBuffer.allocate(exact128k.length, false)) { hmb =>
        hmb.setBytes(0L, exact128k, 0L, exact128k.length)
        crtOut.writeFromHostBuffer(hmb, 0L, exact128k.length)
      }
      assert(!crtOut.isMultipartInitiated)
    }
    assertResult(1)(store.putObjectCount.get())
    assertResult(0)(store.createMultipartCount.get())
    assertResult(0)(store.uploadPartCount.get())
    assertResult(0)(store.completeMultipartCount.get())
    assert(Arrays.equals(exact128k, store.objects.get(("bkt", "exact128k.bin"))))
    assertResult(0L)(pool.currentInFlightBytes)

    // Case 3: Boundary + 1 byte (128 KiB + 1 B > multipartThresholdBytes) -> Multipart Upload!
    store.resetCounters()
    val over128k = Array.tabulate[Byte](128 * 1024 + 1)(i => (i * 19 + 11).toByte)
    withResource(io.newOutputFile("s3a://bkt/over128k.bin").create(true)) { out =>
      val crtOut = out.asInstanceOf[S3CrtOutputStream]
      withResource(HostMemoryBuffer.allocate(over128k.length, false)) { hmb =>
        hmb.setBytes(0L, over128k, 0L, over128k.length)
        crtOut.writeFromHostBuffer(hmb, 0L, over128k.length)
      }
      assert(crtOut.isMultipartInitiated)
    }
    assertResult(0)(store.putObjectCount.get())
    assertResult(1)(store.createMultipartCount.get())
    assertResult(3)(store.uploadPartCount.get())
    assertResult(1)(store.completeMultipartCount.get())
    assert(Arrays.equals(over128k, store.objects.get(("bkt", "over128k.bin"))))
    assertResult(0L)(pool.currentInFlightBytes)
  }

  test("UploadPart failure aborts multipart upload, leaves no object, and leaks zero slabs") {
    val conf = new Configuration(false)
    conf.set(RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, "64k")
    conf.set(RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key, "64k")
    val io = new HadoopFileIO(conf)
    val pool = S3CrtClientManager.getSlabPool(conf)

    store.failUploadPartNumber = 2
    val payload = Array.tabulate[Byte](160 * 1024)(i => i.toByte)

    intercept[IOException] {
      val out = io.newOutputFile("s3a://bkt/fail-mp.bin").create(true)
      try {
        out.write(payload)
        out.close()
      } finally {
        out.close()
      }
    }
    assertResult(1)(store.createMultipartCount.get())
    assert(store.abortMultipartCount.get() >= 1)
    assertResult(0)(store.completeMultipartCount.get())
    assert(store.objects.get(("bkt", "fail-mp.bin")) == null)
    assert(store.activeUploads.isEmpty)
    assertResult(0L)(pool.currentInFlightBytes)
  }

  test("S3DirectWriteCommitProtocol coalesces multi-file task commit and cleans up on abortTask") {
    val conf = new Configuration(false)
    conf.set(RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, "64k")
    conf.set(RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key, "64k")
    val io = new HadoopFileIO(conf)

    val jobId = new JobID("202612290000", 1)
    val jobCtx = new JobContextImpl(conf, jobId)
    val protocol = new S3DirectWriteCommitProtocol("job-uuid-1", "s3a://bkt/direct-out", false)
    protocol.setupJob(jobCtx)

    // Attempt 0 fails after closing file 0 and starting multipart on file 1
    val attempt0Ctx = new TaskAttemptContextImpl(
      conf, new TaskAttemptID(new TaskID(jobId, TaskType.MAP, 0), 0))
    protocol.setupTask(attempt0Ctx)
    val f0Path = protocol.newTaskTempFile(attempt0Ctx, Some("p=1"), "-c000.parquet")
    withResource(io.newOutputFile(f0Path).create(false)) { s0 =>
      s0.write(Array.fill[Byte](1024)(7.toByte))
    }
    val f1Path = protocol.newTaskTempFile(attempt0Ctx, Some("p=1"), "-c001.parquet")
    val s1 = io.newOutputFile(f1Path).create(false)
    s1.write(Array.fill[Byte](96 * 1024)(9.toByte)) // triggers multipart upload

    protocol.abortTask(attempt0Ctx)
    assert(store.abortMultipartCount.get() >= 1)
    assert(store.deleteObjectsCount.get() >= 1)
    assert(store.objects.isEmpty,
      s"Expected 0 orphan objects after abortTask, got ${store.objects.keys().asScala.toSeq}")

    // Attempt 1 succeeds writing 2 files and commits atomically with _SUCCESS
    val attempt1Ctx = new TaskAttemptContextImpl(
      conf, new TaskAttemptID(new TaskID(jobId, TaskType.MAP, 0), 1))
    protocol.setupTask(attempt1Ctx)
    for (c <- 0 until 2) {
      val p = protocol.newTaskTempFile(attempt1Ctx, Some("p=1"), f"-c$c%03d.parquet")
      assert(!p.contains("_temporary") && !p.contains("__magic"))
      assert(p.contains("-a1-"))
      withResource(io.newOutputFile(p).create(false)) { s =>
        s.write(Array.tabulate[Byte](2048)(i => (i + c).toByte))
      }
    }
    val commitMsg = protocol.commitTask(attempt1Ctx)
    protocol.onTaskCommit(commitMsg)
    protocol.commitJob(jobCtx, Seq(commitMsg))

    assert(store.objects.containsKey(("bkt", "direct-out/_SUCCESS")))
    assertResult(3)(store.objects.size())
  }

  test("S3CrtInputFile readVectored splitting, readTail, and open() prefetch seekable stream") {
    val fileData = Array.tabulate[Byte](260 * 1024)(i => (i * 29 + 5).toByte)
    store.objects.put(("bkt", "scan/data.bin"), fileData)

    val conf = new Configuration(false)
    conf.set(RapidsConf.S3_CRT_READ_MAX_RANGE_SPLIT_BYTES.key, "64k")
    conf.set(RapidsConf.S3_CRT_READ_PREFETCH_BLOCK_SIZE_BYTES.key, "64k")
    conf.setInt(RapidsConf.S3_CRT_READ_PREFETCH_BLOCKS.key, 3)
    val io = new HadoopFileIO(conf)

    // 1. readVectored splits a 150 KiB range into 3 64K/64K/22K GETs + 1 separate 10K GET
    val inKnown = io.newInputFile("s3a://bkt/scan/data.bin", fileData.length.toLong)
    assertResult(fileData.length.toLong)(inKnown.getLength())
    assertResult(0)(store.headObjectCount.get())

    val r1Len = 150 * 1024
    val r2Off = 200 * 1024
    val r2Len = 10 * 1024
    withResource(HostMemoryBuffer.allocate(r1Len + r2Len + 64, false)) { outHmb =>
      inKnown.readVectored(
        outHmb,
        Arrays.asList(
          new CopyRange(1024L, r1Len.toLong, 16L),
          new CopyRange(r2Off.toLong, r2Len.toLong, 16L + r1Len)))
      assertResult(4)(store.getObjectCount.get())
      val got1 = new Array[Byte](r1Len)
      outHmb.getBytes(got1, 0, 16L, r1Len)
      assert(Arrays.equals(Arrays.copyOfRange(fileData, 1024, 1024 + r1Len), got1))
      val got2 = new Array[Byte](r2Len)
      outHmb.getBytes(got2, 0, 16L + r1Len, r2Len)
      assert(Arrays.equals(Arrays.copyOfRange(fileData, r2Off, r2Off + r2Len), got2))
    }

    // 2. readTail with unknown initial length (-1) uses single suffix-range GET without HeadObject
    store.resetCounters()
    val inUnknown = io.newInputFile("s3a://bkt/scan/data.bin")
    val tailLen = 12345
    withResource(HostMemoryBuffer.allocate(tailLen, false)) { tailHmb =>
      inUnknown.readTail(tailLen, tailHmb)
      assertResult(0)(store.headObjectCount.get())
      assertResult(1)(store.getObjectCount.get())
      val gotTail = new Array[Byte](tailLen)
      tailHmb.getBytes(gotTail, 0, 0L, tailLen)
      assert(Arrays.equals(
        Arrays.copyOfRange(fileData, fileData.length - tailLen, fileData.length),
        gotTail))
    }

    // 3. open() SeekableInputStream prefetches 3 x 64 KiB blocks and reuses them on forward seek
    store.resetCounters()
    withResource(inKnown.open()) { s =>
      assertResult(0L)(s.getPos())
      val headBuf = new Array[Byte](100)
      assertResult(100)(s.read(headBuf, 0, 100))
      assert(Arrays.equals(Arrays.copyOfRange(fileData, 0, 100), headBuf))
      // Blocks 0, 1, 2 (0..192 KiB) were prefetched; seeking to 130 KiB must hit block 2!
      val getsAfterFirstRead = store.getObjectCount.get()
      assertResult(3)(getsAfterFirstRead)
      s.seek(130 * 1024L)
      val midBuf = new Array[Byte](500)
      assertResult(500)(s.read(midBuf, 0, 500))
      assert(Arrays.equals(Arrays.copyOfRange(fileData, 130 * 1024, 130 * 1024 + 500), midBuf))

      // Seek backward to offset 10 and seek to EOF
      s.seek(10L)
      assertResult(fileData(10) & 0xFF)(s.read())
      s.seek(fileData.length.toLong)
      assertResult(-1)(s.read())
      intercept[EOFException] {
        s.seek(-1L)
      }
    }
  }

  test("live native C++ S3AsyncClient.crtBuilder round-trip against embedded HTTP S3 server") {
    S3CrtClientManager.setClientOverrideForTests(None)
    val serverObjects = new ConcurrentHashMap[String, Array[Byte]]()
    val httpServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0)
    httpServer.setExecutor(Executors.newFixedThreadPool(8))
    httpServer.createContext("/", (ex: HttpExchange) => {
      val path = ex.getRequestURI.getPath.stripPrefix("/")
      ex.getRequestMethod match {
        case "PUT" =>
          val body = ex.getRequestBody.readAllBytes()
          serverObjects.put(path, body)
          ex.getResponseHeaders.add("ETag", "\"crt-live-etag\"")
          ex.sendResponseHeaders(200, -1)
          ex.close()
        case "HEAD" =>
          val bytes = serverObjects.get(path)
          if (bytes == null) {
            ex.sendResponseHeaders(404, -1)
          } else {
            ex.getResponseHeaders.add("Content-Length", bytes.length.toString)
            ex.sendResponseHeaders(200, -1)
          }
          ex.close()
        case "GET" =>
          val bytes = serverObjects.get(path)
          if (bytes == null) {
            ex.sendResponseHeaders(404, -1)
          } else {
            val rangeHdr = ex.getRequestHeaders.getFirst("Range")
            val (slice, contentRangeOpt) =
              if (rangeHdr != null && rangeHdr.startsWith("bytes=")) {
                val spec = rangeHdr.stripPrefix("bytes=")
                val (sOff, eEnd) = if (spec.startsWith("-")) {
                  val n = spec.stripPrefix("-").toInt
                  (math.max(0, bytes.length - n), bytes.length - 1)
                } else {
                  val Array(st, en) = spec.split("-")
                  (st.toInt, math.min(en.toInt, bytes.length - 1))
                }
                val sub = Arrays.copyOfRange(bytes, sOff, eEnd + 1)
                (sub, Some(s"bytes $sOff-$eEnd/${bytes.length}"))
              } else {
                (bytes, None)
              }
            val code = if (contentRangeOpt.isDefined) 206 else 200
            contentRangeOpt.foreach(cr => ex.getResponseHeaders.add("Content-Range", cr))
            ex.getResponseHeaders.add("ETag", "\"crt-live-etag\"")
            ex.sendResponseHeaders(code, slice.length.toLong)
            ex.getResponseBody.write(slice)
          }
          ex.close()
        case _ =>
          ex.sendResponseHeaders(405, -1)
          ex.close()
      }
    })
    httpServer.start()
    try {
      val port = httpServer.getAddress.getPort
      val conf = new Configuration(false)
      conf.set("fs.s3a.endpoint", s"http://127.0.0.1:$port")
      conf.setBoolean("fs.s3a.path.style.access", true)
      conf.setBoolean("fs.s3a.connection.ssl.enabled", false)
      conf.set("fs.s3a.access.key", "test-ak")
      conf.set("fs.s3a.secret.key", "test-sk")
      conf.set("fs.s3a.endpoint.region", "us-east-2")

      val io = new HadoopFileIO(conf)
      val payload = Array.tabulate[Byte](512 * 1024)(i => (i * 41 + 9).toByte)
      val uri = "s3a://livecrt/folder/test.bin"

      withResource(io.newOutputFile(uri).create(true)) { out =>
        withResource(HostMemoryBuffer.allocate(payload.length, false)) { hmb =>
          hmb.setBytes(0L, payload, 0L, payload.length)
          out.asInstanceOf[S3CrtOutputStream].writeFromHostBuffer(hmb, 0L, payload.length)
        }
      }

      val inFile = io.newInputFile(uri)
      assertResult(payload.length.toLong)(inFile.getLength())
      withResource(HostMemoryBuffer.allocate(payload.length, false)) { dst =>
        inFile.readVectored(
          dst, Collections.singletonList(new CopyRange(0L, payload.length.toLong, 0L)))
        val actual = new Array[Byte](payload.length)
        dst.getBytes(actual, 0, 0L, payload.length)
        assert(Arrays.equals(payload, actual))
      }
    } finally {
      S3CrtClientManager.shutdown()
      httpServer.stop(0)
    }
  }

  test("end-to-end GPU Spark Parquet & ORC partitioned write and scan via S3 CRT Direct I/O") {
    withGpuSparkSession(spark => {
      val sc = spark.sparkContext
      sc.hadoopConfiguration.set("fs.s3a.impl", classOf[MetadataOnlyInMemoryS3Fs].getName)
      sc.hadoopConfiguration.setBoolean("fs.s3a.impl.disable.cache", true)
      sc.hadoopConfiguration.setBoolean("spark.cudf.io.s3.testAllowCustomFsImpl", true)

      for (fmt <- Seq("parquet", "orc")) {
        val outUri = s"s3a://e2ebkt/tables/$fmt-tbl"
        val df = spark.range(0, 5000, 1, 4)
          .selectExpr("id", "concat('val_', cast(id as string)) as s", "cast(id % 3 as int) as p")

        df.write.mode("overwrite").partitionBy("p").format(fmt).save(outUri)

        // Verify direct commit wrote final partition files + _SUCCESS with zero _temporary/__magic
        val keys = store.objects.keys().asScala.filter(_._1 == "e2ebkt").map(_._2).toSeq
        assert(keys.contains(s"tables/$fmt-tbl/_SUCCESS"))
        assert(keys.exists(_.contains(s"tables/$fmt-tbl/p=0/part-")))
        assert(!keys.exists(k => k.contains("_temporary") || k.contains("__magic")))

        // Read back on GPU via S3CrtInputFile (0 Hadoop FileSystem.open calls!)
        val readDf = spark.read.schema(df.schema).format(fmt).load(outUri)
        val scanPlan = readDf.queryExecution.executedPlan
        assert(scanPlan.find(_.isInstanceOf[GpuFileSourceScanExec]).isDefined,
          s"Expected GpuFileSourceScanExec in plan:\n$scanPlan")

        val rows = readDf.orderBy("id").collect()
        assertResult(5000)(rows.length)
        assertResult(0L)(rows.head.getLong(0))
        assertResult("val_4999")(rows.last.getString(1))
      }
    })
  }

  test("cross-file S3 CRT batch prefetcher coalesces small-file scans to 1 GetObject per file") {
    withGpuSparkSession(spark => {
      val sc = spark.sparkContext
      sc.hadoopConfiguration.set("fs.s3a.impl", classOf[MetadataOnlyInMemoryS3Fs].getName)
      sc.hadoopConfiguration.setBoolean("fs.s3a.impl.disable.cache", true)
      sc.hadoopConfiguration.setBoolean("spark.cudf.io.s3.testAllowCustomFsImpl", true)

      val outUri = "s3a://prefbkt/smallfiles"
      // Write 24 small Parquet files into a single Spark scan partition (maxPartitionBytes = 64m)
      val df = spark.range(0, 2400, 1, 24)
        .selectExpr("id", "concat('payload_', cast(id as string)) as txt")
      df.write.mode("overwrite").parquet(outUri)

      val dataFiles = store.objects.keys().asScala.count {
        case (b, k) => b == "prefbkt" && k.startsWith("smallfiles/part-")
      }
      assert(dataFiles == 24, s"Expected 24 small Parquet files, found $dataFiles")

      store.getObjectCount.set(0)
      store.headObjectCount.set(0)
      spark.conf.set("spark.sql.files.maxPartitionBytes", "64m")
      spark.conf.set("spark.sql.files.openCostInBytes", "4096")
      spark.conf.set("spark.cudf.sql.format.parquet.reader.type", "MULTITHREADED")

      val readBack = spark.read.schema(df.schema).parquet(outUri).collect().sortBy(_.getLong(0))
      assertResult(2400)(readBack.length)
      assertResult(0L)(readBack.head.getLong(0))
      assertResult("payload_2399")(readBack.last.getString(1))
      // Without cross-file whole-object prefetching, 24 files require 48 GetObject calls
      // (24 footer tail reads + 24 column-chunk reads); with batch prefetching, <= 24 GetObjects!
      assert(store.getObjectCount.get() == 24,
        s"Expected 1 GetObject per small file (24 total), got ${store.getObjectCount.get()}")
      assertResult(0L)(S3CrtBatchPrefetcher.currentInFlightBytes)

      // Early GpuTopN limit close must release all prefetched buffers with 0 leaks.
      val limited = spark.read.schema(df.schema).parquet(outUri).orderBy("id").limit(5).collect()
      assertResult(5)(limited.length)
      assertResult(0L)(S3CrtBatchPrefetcher.currentInFlightBytes)
    })
  }
}
