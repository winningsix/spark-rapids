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
{"spark":["350"],"carryForward":"all"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.fileio.iceberg

import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util.{Arrays, Collections, OptionalLong}

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.fileio.{AbortableOutputStream, HostMemoryOutputStream}
import com.nvidia.spark.rapids.fileio.hadoop.{InMemoryS3Store, S3CrtClientManager,
  S3CrtOutputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.iceberg.aws.s3.{IcebergS3InputFileAccess, S3FileIO}
import org.apache.iceberg.hadoop.{HadoopFileIO => IcebergHadoopFileIO}
import org.apache.iceberg.io.{FileIO, InputFile}
import org.mockito.Mockito.{mock, verifyNoInteractions}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers
import software.amazon.awssdk.services.s3.S3Client

import org.apache.spark.SparkConf
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil

class IcebergInputFileSuite extends AnyFunSuite with Matchers with BeforeAndAfterEach {

  override protected def afterEach(): Unit = {
    S3CrtClientManager.setClientOverrideForTests(None)
    S3CrtClientManager.shutdown()
    super.afterEach()
  }

  private def newS3FileIO(extraProps: Map[String, String] = Map.empty): S3FileIO = {
    val s3io = new S3FileIO(() => mock(classOf[S3Client]))
    val baseProps = Map("client.region" -> "us-west-2") ++ extraProps
    s3io.initialize(baseProps.asJava)
    s3io
  }
  test("zero and negative known lengths are rejected by the input file wrapper") {
    val delegate = mock(classOf[InputFile])
    for (length <- Seq(0L, -1L, Long.MinValue)) {
      intercept[IllegalArgumentException] {
        new IcebergInputFile(delegate, OptionalLong.of(length))
      }.getMessage shouldBe "length must be positive"
    }
    verifyNoInteractions(delegate)
  }

  test("both known-length FileIO overloads reject non-positive lengths before delegate access") {
    val delegate = mock(classOf[FileIO])
    val io: RapidsFileIO = new IcebergFileIO(delegate)
    val path = new Path("s3://bucket/file.parquet")
    for (length <- Seq(0L, -1L, Long.MinValue)) {
      intercept[IllegalArgumentException] {
        io.newInputFile(path.toString, length)
      }.getMessage shouldBe "length must be positive"
      intercept[IllegalArgumentException] {
        io.newInputFile(path, length)
      }.getMessage shouldBe "length must be positive"
    }
    verifyNoInteractions(delegate)
  }

  test("positive known lengths avoid delegate length lookups") {
    val delegate = mock(classOf[InputFile])
    for (length <- Seq(1L, 17L, Long.MaxValue)) {
      new IcebergInputFile(delegate, OptionalLong.of(length)).getLength shouldBe length
    }
    verifyNoInteractions(delegate)
  }

  test("unknown lengths fall back to the actual file size") {
    val path = Files.createTempFile("iceberg-input-file", ".bin")
    try {
      Files.write(path, Array[Byte](1, 2, 3))
      val delegate = org.apache.iceberg.Files.localInput(path.toFile)
      new IcebergInputFile(delegate).getLength shouldBe 3L
      new IcebergInputFile(delegate, OptionalLong.empty()).getLength shouldBe 3L
    } finally {
      Files.deleteIfExists(path)
    }
  }

  test("S3FileIO routes small and multipart off-heap writes and ranged reads via S3 CRT") {
    val store = new InMemoryS3Store()
    S3CrtClientManager.setClientOverrideForTests(Some(store.newClient()))
    val sqlConf = new SQLConf()
    sqlConf.setConfString(RapidsConf.S3_CRT_WRITE_PART_SIZE_BYTES.key, "65536")
    sqlConf.setConfString(RapidsConf.S3_CRT_WRITE_MULTIPART_THRESHOLD_BYTES.key, "131072")
    sqlConf.setConfString(RapidsConf.S3_CRT_READ_MAX_RANGE_SPLIT_BYTES.key, "65536")
    sqlConf.setConfString(RapidsConf.S3_CRT_READ_PREFETCH_BLOCK_SIZE_BYTES.key, "65536")

    SQLConf.withExistingConf(sqlConf) {
      val s3io = newS3FileIO(Map("metrics-context.scheme" -> "s3"))
      try {
        val io = new IcebergFileIO(s3io)

        // 1. Small single-PUT write via DirectHostMemoryOutputStream + reserved characters in key
        val smallUri = "s3://test-bucket/warehouse/db/tbl/dt=20260101/part+1%3A0.parquet"
        val smallPayload = "iceberg-crt-direct-small-payload".getBytes(StandardCharsets.UTF_8)
        val outSmall = io.newOutputFile(smallUri)
        val streamSmall = outSmall.create(false)
        streamSmall shouldBe a[S3CrtOutputStream]
        streamSmall shouldBe a[HostMemoryOutputStream]
        streamSmall shouldBe a[AbortableOutputStream]
        withResource(HostMemoryBuffer.allocate(smallPayload.length)) { hmb =>
          hmb.setBytes(0L, smallPayload, 0, smallPayload.length)
          streamSmall.asInstanceOf[HostMemoryOutputStream]
            .writeFromHostBuffer(hmb, 0L, smallPayload.length)
        }
        streamSmall.close()
        store.putObjectCount.get() shouldBe 1
        store.createMultipartCount.get() shouldBe 0
        val storedSmall = store.objects.get(("test-bucket",
          "warehouse/db/tbl/dt=20260101/part+1%3A0.parquet"))
        storedSmall should not be null
        Arrays.equals(storedSmall, smallPayload) shouldBe true

        // 2. Large (> 128 KiB) streaming multipart upload + readVectored, readTail & open()
        store.resetCounters()
        val largeLen = 200 * 1024
        val largePayload = Array.tabulate[Byte](largeLen)(i => ((i * 31 + 7) & 0xff).toByte)
        val largeUri = "s3://test-bucket/warehouse/db/tbl/data-large.parquet"
        val outLarge = io.newOutputFile(largeUri)
        val writeBytesCounter = IcebergS3InputFileAccess.writeBytesCounter(outLarge.getDelegate)
        val writeOpsCounter =
          IcebergS3InputFileAccess.writeOperationsCounter(outLarge.getDelegate)
        val beforeWritten = writeBytesCounter.value()
        val beforeWriteOps = writeOpsCounter.value()
        val streamLarge = outLarge.create(true)
        withResource(HostMemoryBuffer.allocate(largeLen)) { hmb =>
          hmb.setBytes(0L, largePayload, 0, largeLen)
          streamLarge.asInstanceOf[HostMemoryOutputStream]
            .writeFromHostBuffer(hmb, 0L, largeLen)
        }
        streamLarge.close()
        store.putObjectCount.get() shouldBe 0
        store.createMultipartCount.get() shouldBe 1
        store.uploadPartCount.get() should be >= 3
        store.completeMultipartCount.get() shouldBe 1
        (writeBytesCounter.value() - beforeWritten) shouldBe largeLen.toLong
        (writeOpsCounter.value() - beforeWriteOps) shouldBe 1L

        val sparkBytesRead = TrampolineUtil.getFSBytesReadOnThreadCallback()
        val beforeRead = sparkBytesRead()
        val inLarge = io.newInputFile(largeUri, largeLen)
        inLarge.getLength shouldBe largeLen.toLong
        store.headObjectCount.get() shouldBe 0

        withResource(HostMemoryBuffer.allocate(150 * 1024)) { readBuf =>
          val ranges = Collections.singletonList(new CopyRange(1024L, 140 * 1024L, 0L))
          inLarge.readVectored(readBuf, ranges)
          val dst = new Array[Byte](140 * 1024)
          readBuf.getBytes(dst, 0, 0L, dst.length)
          Arrays.equals(dst, Arrays.copyOfRange(largePayload, 1024, 1024 + 140 * 1024)) shouldBe
            true
        }
        store.getObjectCount.get() should be >= 3

        val inUnknownLen = io.newInputFile(largeUri)
        withResource(HostMemoryBuffer.allocate(4096)) { tailBuf =>
          inUnknownLen.readTail(4096L, tailBuf)
          val dstTail = new Array[Byte](4096)
          tailBuf.getBytes(dstTail, 0, 0L, 4096)
          Arrays.equals(dstTail,
            Arrays.copyOfRange(largePayload, largeLen - 4096, largeLen)) shouldBe true
        }

        withResource(inLarge.open()) { seekStream =>
          seekStream.seek(70000L)
          val seqDst = new Array[Byte](8192)
          var off = 0
          while (off < seqDst.length) {
            val n = seekStream.read(seqDst, off, seqDst.length - off)
            n should be > 0
            off += n
          }
          Arrays.equals(seqDst, Arrays.copyOfRange(largePayload, 70000, 70000 + 8192)) shouldBe
            true
        }
        (sparkBytesRead() - beforeRead) should be >= (140L * 1024L + 4096L)
      } finally {
        s3io.close()
      }
    }
  }

  test("S3 CRT Iceberg FileIO falls back cleanly on SSE, write tags/ACLs, or disabled flags") {
    val store = new InMemoryS3Store()
    S3CrtClientManager.setClientOverrideForTests(Some(store.newClient()))

    for (extraProp <- Seq(
        Map("s3.sse.type" -> "kms"),
        Map("s3.remote-signing-enabled" -> "true"),
        Map("s3.access-grants.enabled" -> "true"),
        Map("s3.dualstack-enabled" -> "true"),
        Map("s3.access-points.test-bucket" ->
          "arn:aws:s3:us-west-2:123456789012:accesspoint/ap"))) {
      val s3io = newS3FileIO(extraProp)
      try {
        val io = new IcebergFileIO(s3io)
        io.newOutputFile("s3://test-bucket/f.parquet").getClass shouldBe classOf[IcebergOutputFile]
        io.newInputFile("s3://test-bucket/f.parquet", 16L)
          .getClass.getSimpleName should not be "IcebergS3CrtInputFile"
      } finally {
        s3io.close()
      }
    }

    for (writeOnlyProp <- Seq(
        Map("s3.acl" -> "bucket-owner-full-control"),
        Map("s3.write.table-tag-enabled" -> "true"),
        Map("s3.write.tags.team" -> "analytics"))) {
      val s3io = newS3FileIO(writeOnlyProp)
      try {
        val io = new IcebergFileIO(s3io)
        io.newOutputFile("s3://test-bucket/f.parquet").getClass shouldBe classOf[IcebergOutputFile]
        io.newInputFile("s3://test-bucket/f.parquet", 16L)
          .getClass.getSimpleName shouldBe "IcebergS3CrtInputFile"
      } finally {
        s3io.close()
      }
    }

    val disabledConf = new SQLConf()
    disabledConf.setConfString(RapidsConf.S3_CRT_READ_ENABLED.key, "false")
    disabledConf.setConfString(RapidsConf.S3_CRT_WRITE_ENABLED.key, "false")
    SQLConf.withExistingConf(disabledConf) {
      val s3io = newS3FileIO()
      try {
        val io = new IcebergFileIO(s3io)
        io.newOutputFile("s3://test-bucket/f.parquet").getClass shouldBe classOf[IcebergOutputFile]
        io.newInputFile("s3://test-bucket/f.parquet", 16L)
          .getClass.getSimpleName should not be "IcebergS3CrtInputFile"
      } finally {
        s3io.close()
      }
    }

    // Iceberg HadoopFileIO with s3a:// also routes through S3 CRT when enabled
    val hConf = new Configuration(false)
    hConf.setBoolean("spark.cudf.io.s3.testAllowCustomFsImpl", true)
    hConf.set("fs.s3a.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
    val hadoopIo = new IcebergHadoopFileIO(hConf)
    val wrappedHadoopIo = new IcebergFileIO(hadoopIo)
    val hOut = wrappedHadoopIo.newOutputFile("s3a://test-bucket/hadoop-iceberg.parquet")
    withResource(hOut.create(false)) { s =>
      s shouldBe a[S3CrtOutputStream]
      s.write(Array[Byte](9, 8, 7, 6))
    }
    val hIn = wrappedHadoopIo.newInputFile("s3a://test-bucket/hadoop-iceberg.parquet", 4L)
    withResource(HostMemoryBuffer.allocate(4)) { buf =>
      hIn.readTail(4L, buf)
      val got = new Array[Byte](4)
      buf.getBytes(got, 0, 0L, 4)
      got.toSeq shouldBe Seq[Byte](9, 8, 7, 6)
    }
    new SparkConf() should not be null
  }
}
