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

import java.nio.file.Files

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.shuffle.{RapidsBatchCallback, RapidsPacketBatch, RapidsUcxExchangeQueue, RapidsUcxOutputQueue, RapidsUcxOutputQueueManager, RapidsUcxPacket, RapidsUcxTransportBridge}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.execution.exchange.StreamingStageGroupPlanning
import org.apache.spark.sql.rapids.RapidsUcxPeerInfo
import org.apache.spark.util.Utils

class AqeHighPartitionPipeliningSuite extends AnyFunSuite with AdaptiveSparkPlanHelper {
  test("shuffle pools and off-heap ceiling are independent of Parquet read limits") {
    val conf = new SparkConf(false)
      .set("spark.cudf.memory.pageablePool.size", "12g")
      .set("spark.cudf.memory.pinnedPool.size", "4g")
      .set("spark.cudf.sql.multiThreadedRead.memoryLimit.size", "2g")
    def budget: Long = RapidsPipelinedShuffleInternalManager.shuffleHostBytes(
      new RapidsConf(conf), 1L << 30)
    assert(budget == (16L << 30))
    conf.set("spark.cudf.memory.host.offHeapLimit.size", "10g")
    assert(budget == (10L << 30))
  }

  // A single packed table can cross two ring boundaries. Reuse the connection for
  // another frame after returning credit, with both host and device sources.
  private def checkRing(conf: RapidsConf): Unit = {
    val id = 990104
    val out = RapidsUcxOutputQueueManager.getOrCreate(id, 1)
    val rows = (4 << 20) + 17
    try {
      withResource(RapidsUcxTransportBridge.create(conf)) { sender =>
        withResource(RapidsUcxTransportBridge.create(conf)) { receiver =>
          def peer(bridge: RapidsUcxTransportBridge, index: Int): RapidsUcxPeerInfo = {
            bridge.setLocalPeerIndex(index)
            RapidsUcxPeerInfo(index.toString, index, "127.0.0.1", bridge.startListener("127.0.0.1"))
          }
          val src = peer(sender, 1)
          val dst = peer(receiver, 2)
          sender.connectPeer(dst)
          receiver.connectPeer(src)
          out.beginLocalWriter(1, isSingleUse = true, context = null)
          for (i <- 0 until 2) {
            withResource(ai.rapids.cudf.Scalar.fromLong(i.toLong)) { start =>
              withResource(ai.rapids.cudf.ColumnVector.sequence(start, rows)) { col =>
                withResource(new ai.rapids.cudf.Table(col)) { table =>
                  withResource(table.contiguousSplit()) { splits =>
                    val packet = RapidsUcxPacket.fromContiguousTable(splits.head)
                    assert(packet.dataSize > (32L << 20))
                    out.enqueueBatch(Array(0), Array(packet), isSingleUse = true,
                      deviceBudget = if (i == 0) 0L else Long.MaxValue)
                    assert((packet.currentHostBuf != null) == (i == 0))
                  }
                }
              }
            }
          }
          out.endLocalWriter()
          out.markGlobalAllMappersDone(1)
          withResource(new RapidsUcxExchangeQueue(id, 1, 0, 1024L)) { in =>
            in.registerSource(receiver.openRemoteSource(src, id, 1, 0, singleUse = true, in))
            in.markNoMoreSources()
            for (i <- 0 until 2) {
              val packet = in.pollNext(null, 30000L)._1.get
              withResource(packet.toColumnarBatch(Array(org.apache.spark.sql.types.LongType))) {
                batch =>
                  assert(batch.numRows() == rows)
                  val col = batch.column(0).asInstanceOf[com.nvidia.spark.rapids.GpuColumnVector]
                  withResource(col.getBase.copyToHost()) { host =>
                    Seq(0, (2 << 20) - 1, 2 << 20, 4 << 20, rows - 1).foreach { pos =>
                      assert(host.getLong(pos) == pos.toLong + i)
                    }
                  }
              }
            }
            assert(in.pollNext(null, 30000L)._1.isEmpty)
          }
          info("UCX loopback passed for two three-slice frames with one outstanding credit")
        }
      }
    } finally {
      RapidsUcxOutputQueueManager.unregisterShuffle(id)
    }
  }

  private val partitions = sys.props.getOrElse("waves.partitions", "64").toInt

  test(s"AQE drains $partitions hash partitions in reader waves with exact CPU parity") {
    val root = Files.createTempDirectory("aqe-waves")
    val master = sys.props.getOrElse("waves.master", "local[8]")
    val conf = new SparkConf().setMaster(master).setAppName(getClass.getSimpleName)
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.ui.enabled", "false")
      .set("spark.sql.warehouse.dir", root.toUri.toString)
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.cudf.shuffle.mode", "UCX")
      .set("spark.cudf.shuffle.ucx.useWakeup", "false")
      .set("spark.cudf.shuffle.compression.codec", "zstd")
      .set("spark.sql.shuffle.orderIndependentChecksum.enabled", "false")
      .set("spark.sql.shuffle.orderIndependentChecksum.enableFullRetryOnMismatch", "false")
      .set("spark.shuffle.checksum.enabled", "false")
      .set("spark.cudf.sql.enabled", "false")
      .set("spark.cudf.sql.streamingStageGroup.enabled", "true")
      .set("spark.cudf.sql.streamingStageGroup.maxConcurrentStreamingGroups", "1")
      .set("spark.cudf.sql.concurrentGpuTasks", "2")
      .set("spark.cudf.sql.batchSizeBytes", "64m")
      .set("spark.cudf.memory.pinnedPool.size", "1g")
      .set("spark.cudf.memory.pageablePool.size", "3g")
      .set("spark.cudf.memory.gpu.allocFraction", "0.31")
      .set("spark.cudf.memory.gpu.maxAllocFraction", "0.41")
      .set("spark.sql.shuffle.partitions", partitions.toString)
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.shuffle.pipelined.nestedProbe.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "false")
    val spark = SparkSession.builder().config(conf).getOrCreate()
    try {
      val sc = spark.sparkContext
      if (!sc.isLocal) {
        val deadline = System.nanoTime() + 90000000000L
        while (sc.getExecutorMemoryStatus.size < 3 && System.nanoTime() < deadline) {
          Thread.sleep(250)
        }
        assert(sc.getExecutorMemoryStatus.size == 3)
      }
      val slots = sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      assert(slots == (if (sc.isLocal) 8 else 16))
      def table(name: String, query: String): Unit = {
        val path = root.resolve(name).toUri.toString
        spark.sql(query).write.option("compression", "uncompressed")
          .option("parquet.enable.dictionary", "false").parquet(path)
        spark.read.parquet(path).createOrReplaceTempView(name)
      }
      if (sc.isLocal) {
        checkRing(new RapidsConf(conf))
        // No consumer is attached when the writer exceeds its entire staging budget.
        val queue = new RapidsUcxOutputQueue(990103, 64, 1L)
        try {
          withResource(ai.rapids.cudf.ColumnVector.fromLongs(7L, 29L)) { col =>
            withResource(new ai.rapids.cudf.Table(col)) { table =>
              withResource(table.contiguousSplit()) { splits =>
                val packet = RapidsUcxPacket.fromContiguousTable(splits.head)
                queue.enqueueBatch(Array(49), Array(packet), isSingleUse = true,
                  hostBudget = 0L, spillLateReaders = true)
                assert(packet.currentDevBuf == null)
              }
            }
          }
          queue.markGlobalAllMappersDone(64)
          var received = false
          queue.requestBatch(49, singleUse = true, 0, new RapidsBatchCallback {
            override def onBatch(batch: RapidsPacketBatch): Unit = {
              try {
                withResource(batch.packets.head.toColumnarBatch(
                    Array(org.apache.spark.sql.types.LongType))) { cb =>
                  val col = cb.column(0).asInstanceOf[com.nvidia.spark.rapids.GpuColumnVector]
                  withResource(col.getBase.copyToHost()) { host =>
                    received = host.getLong(0) == 7L && host.getLong(1) == 29L
                  }
                }
              } finally {
                batch.closeAll()
              }
            }
          })
          assert(received)
        } finally {
          queue.closeAndRelease()
        }
      }
      val n = if (sc.isLocal) 150000 else 12000000
      table("facts", s"""SELECT pmod(xxhash64(id), 4096) k, pmod(xxhash64(id+1), 2048) j,
        pmod(xxhash64(id+2), 99999) v FROM range(0, $n, 1, 24)""")
      table("d", "SELECT id k, id % 13 w FROM range(4096)")
      table("e", "SELECT id j, id % 17 z FROM range(2048)")
      val cases = Seq(
        ("GpuShuffledSymmetricHashJoin", """SELECT /*+ SHUFFLE_HASH(d,e) */ f.k,
          sum(f.v + d.w + e.z) FROM facts f JOIN d ON f.k=d.k JOIN e ON f.j=e.j GROUP BY f.k"""),
        ("GpuShuffledHashJoin", """SELECT /*+ BROADCAST(e) SHUFFLE_HASH(d) */ f.k,
          sum(f.v + d.w + e.z) FROM facts f JOIN e ON f.j=e.j JOIN d ON f.k=d.k GROUP BY f.k"""),
        ("GpuHashAggregate", "SELECT k, sum(v) FROM facts GROUP BY k HAVING sum(v)>100"))
      cases.foreach { case (op, sql) =>
        def enable(gpu: Boolean): Unit = {
          spark.conf.set("spark.cudf.sql.enabled", gpu)
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", gpu)
        }
        enable(false)
        val expected = spark.sql(sql).collect().map(_.toString).sorted
        enable(true)
        spark.conf.set("spark.cudf.sql.join.useShuffledSymmetricHashJoin",
          op.contains("Symmetric"))
        val df = spark.sql(sql)
        val actual = df.collect().map(_.toString).sorted
        assert(actual.sameElements(expected), op)
        val plan = df.queryExecution.executedPlan
        val wide = collect(plan) {
          case g: GpuShuffleExchangeExec if g.pipelined &&
              g.outputPartitioning.numPartitions == partitions => g.initializedShuffleId
        }.flatten.distinct
        info(s"$op slots=$slots wide=$wide rows=${actual.length}")
        assert(StreamingStageGroupPlanning.readerWaves(plan))
        val minimum = if (op.contains("Symmetric")) 2 else 1
        assert(wide.size >= minimum, plan.toString)
        assert(plan.toString.contains(op), plan.toString)
        if (op == "GpuShuffledHashJoin") assert(plan.toString.contains("GpuBroadcastHashJoin"))
      }
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(root.toFile)
    }
  }

  test("dual-side streamed GpuShuffledSymmetricHashJoin has 0 blocking_bytes at 10x probe ratio") {
    val root = Files.createTempDirectory("aqe-dual-stream")
    val master = sys.props.getOrElse("waves.master", "local[8]")
    val conf = new SparkConf().setMaster(master).setAppName(getClass.getSimpleName + "-dual")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.sql.extensions", classOf[RapidsSparkSqlExtensionPolicies].getName)
      .set("spark.ui.enabled", "false")
      .set("spark.sql.warehouse.dir", root.toUri.toString)
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.cudf.shuffle.mode", "UCX")
      .set("spark.cudf.shuffle.ucx.useWakeup", "false")
      .set("spark.cudf.shuffle.compression.codec", "zstd")
      .set("spark.sql.shuffle.orderIndependentChecksum.enabled", "false")
      .set("spark.sql.shuffle.orderIndependentChecksum.enableFullRetryOnMismatch", "false")
      .set("spark.shuffle.checksum.enabled", "false")
      .set("spark.cudf.sql.enabled", "false")
      .set("spark.cudf.sql.streamingStageGroup.enabled", "true")
      .set("spark.cudf.sql.streamingStageGroup.maxConcurrentStreamingGroups", "1")
      .set("spark.cudf.sql.concurrentGpuTasks", "2")
      .set("spark.cudf.sql.batchSizeBytes", "64m")
      .set("spark.cudf.memory.pinnedPool.size", "1g")
      .set("spark.cudf.memory.pageablePool.size", "3g")
      .set("spark.cudf.memory.gpu.allocFraction", "0.31")
      .set("spark.cudf.memory.gpu.maxAllocFraction", "0.41")
      .set("spark.sql.files.maxPartitionBytes", "64k")
      .set("spark.sql.files.openCostInBytes", "65536")
      .set("spark.sql.shuffle.partitions", partitions.toString)
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.shuffle.pipelined.nestedProbe.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "false")
    val spark = SparkSession.builder().config(conf).getOrCreate()
    try {
      val sc = spark.sparkContext
      if (!sc.isLocal) {
        val deadline = System.nanoTime() + 90000000000L
        while (sc.getExecutorMemoryStatus.size < 3 && System.nanoTime() < deadline) {
          Thread.sleep(250)
        }
        assert(sc.getExecutorMemoryStatus.size == 3)
      }
      val buildPath = root.resolve("build_side").toUri.toString
      val probePath = root.resolve("probe_side").toUri.toString
      spark.sql("SELECT id AS k, (id * 13 + 7) % 1009 AS bw FROM range(0, 4096, 1, 4)")
        .write.option("compression", "uncompressed")
        .option("parquet.enable.dictionary", "false").parquet(buildPath)
      val probeRows = if (sc.isLocal) 240000 else 1200000
      spark.sql(s"""SELECT pmod(xxhash64(id), 4096) AS k,
        pmod(xxhash64(id + 5), 99991) AS pv FROM range(0, $probeRows, 1, 48)""")
        .write.option("compression", "uncompressed")
        .option("parquet.enable.dictionary", "false").parquet(probePath)
      spark.read.parquet(buildPath).createOrReplaceTempView("build_tbl")
      spark.read.parquet(probePath).createOrReplaceTempView("probe_tbl")

      val pipelinedStageIds = java.util.concurrent.ConcurrentHashMap.newKeySet[Int]()
      val blockingShuffleBytes = new java.util.concurrent.atomic.AtomicLong(0L)
      val listener = new org.apache.spark.scheduler.SparkListener {
        override def onStageSubmitted(
            ev: org.apache.spark.scheduler.SparkListenerStageSubmitted): Unit = {
          if (ev.stageInfo.name.contains("Pipelined") ||
              ev.properties != null &&
                ev.properties.getProperty("spark.pipelined.runEpoch") != null) {
            pipelinedStageIds.add(ev.stageInfo.stageId)
          }
        }
        override def onTaskEnd(ev: org.apache.spark.scheduler.SparkListenerTaskEnd): Unit = {
          val m = ev.taskMetrics
          if (m != null && m.shuffleWriteMetrics != null &&
              m.shuffleWriteMetrics.bytesWritten > 0L &&
              !pipelinedStageIds.contains(ev.stageId)) {
            blockingShuffleBytes.addAndGet(m.shuffleWriteMetrics.bytesWritten)
          }
        }
      }
      sc.addSparkListener(listener)
      try {
        val queries = Seq(
          """SELECT p.k % 128 AS bucket, sum(p.pv + b.bw) AS s, count(*) AS c
             FROM probe_tbl p JOIN build_tbl b ON p.k = b.k GROUP BY p.k % 128""",
          """SELECT b.k % 128 AS bucket, sum(p.pv + b.bw) AS s, count(*) AS c
             FROM build_tbl b JOIN probe_tbl p ON b.k = p.k GROUP BY b.k % 128""")
        queries.foreach { sql =>
          spark.conf.set("spark.cudf.sql.enabled", false)
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", false)
          val expected = spark.sql(sql).collect().map(_.toString).sorted

          pipelinedStageIds.clear()
          blockingShuffleBytes.set(0L)
          spark.conf.set("spark.cudf.sql.enabled", true)
          spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", true)
          spark.conf.set("spark.cudf.sql.join.useShuffledSymmetricHashJoin", true)
          val df = spark.sql(sql)
          val actual = df.collect().map(_.toString).sorted
          sc.listenerBus.waitUntilEmpty(10000L)
          assert(actual.sameElements(expected), s"CPU parity failed for $sql")

          val plan = df.queryExecution.executedPlan
          val symJoins = collect(plan) {
            case j: com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoinExec => j
          }
          assert(symJoins.size == 1, plan.toString)
          val join = symJoins.head
          val leftPipe = collect(join.left) {
            case g: GpuShuffleExchangeExec if g.pipelined => g
          }
          val rightPipe = collect(join.right) {
            case g: GpuShuffleExchangeExec if g.pipelined => g
          }
          assert(leftPipe.nonEmpty && rightPipe.nonEmpty,
            s"Expected BOTH build and probe GpuShuffleExchangeExec pipelined:\n$plan")
          val nonPipeExchanges = collect(plan) {
            case g: GpuShuffleExchangeExec if !g.pipelined => g
          }
          assert(nonPipeExchanges.isEmpty, s"Expected 0 non-pipelined exchanges:\n$plan")
          val nonPipeBytes = nonPipeExchanges.flatMap(_.metrics.get("dataSize")).map(_.value).sum
          assert(nonPipeBytes == 0L && blockingShuffleBytes.get() == 0L,
            s"Expected blocking_bytes == 0, got plan=$nonPipeBytes " +
              s"listener=${blockingShuffleBytes.get()}")

          val scans = collect(plan) {
            case s: org.apache.spark.sql.rapids.GpuFileSourceScanExec =>
              s.inputRDD.getNumPartitions
          }
          assert(scans.size == 2 && scans.max >= 10 * scans.min,
            s"Expected >=10x probe-to-build partition ratio, got scan partition counts $scans")
          info(s"Dual-side GpuShuffledSymmetricHashJoin passed: scans=$scans blocking_bytes=0")
        }
      } finally {
        sc.removeSparkListener(listener)
      }
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(root.toFile)
    }
  }

  test("RapidsUcxDestinationQueue holds sub-threshold fragments until threshold or writer flush") {
    val shuffleId = 990205
    val out = RapidsUcxOutputQueueManager.getOrCreate(shuffleId, 1)
    try {
      val received = scala.collection.mutable.ArrayBuffer[RapidsPacketBatch]()
      val cb = new RapidsBatchCallback {
        override def onBatch(batch: RapidsPacketBatch): Unit = received += batch
      }
      out.beginLocalWriter(1, isSingleUse = true, context = null)
      withResource(ai.rapids.cudf.Scalar.fromLong(10L)) { s =>
        withResource(ai.rapids.cudf.ColumnVector.sequence(s, 1024)) { col =>
          withResource(new ai.rapids.cudf.Table(col)) { tbl =>
            for (_ <- 0 until 3) {
              withResource(tbl.contiguousSplit()) { splits =>
                val pkt = RapidsUcxPacket.fromContiguousTable(splits.head)
                assert(pkt.dataSize < (1L << 20))
                out.enqueueBatch(Array(0), Array(pkt), isSingleUse = true)
              }
            }
          }
        }
      }
      // Requesting while active writer is still open and unreadBytes < 16 MiB holds the waiter
      out.requestBatch(0, singleUse = true, cursor = 0, cb)
      assert(received.isEmpty, "Expected sub-threshold packets to coalesce before writer ends")
      // Ending the local writer flushes all 3 fragments in a single coalesced frame
      out.endLocalWriter()
      assert(received.length == 1)
      withResource(received.head.frame) { frame =>
        assert(frame.chunks.length == 3 && !frame.atEnd)
      }
    } finally {
      RapidsUcxOutputQueueManager.unregisterShuffle(shuffleId)
    }
  }

  test("RapidsUcxPacket.coalescePacketsToBatches concatenates host and device packets cleanly") {
    val conf = new RapidsConf(new SparkConf())
    com.nvidia.spark.rapids.spill.SpillFramework.initialize(conf)
    try {
      val codecCfg = com.nvidia.spark.rapids.TableCompressionCodec.makeCodecConfig(conf)
      val packets = scala.collection.mutable.ArrayBuffer[RapidsUcxPacket]()
      for (i <- 0 until 3) {
        withResource(ai.rapids.cudf.Scalar.fromLong(i * 100L)) { start =>
          withResource(ai.rapids.cudf.ColumnVector.sequence(start, 256)) { col =>
            withResource(new ai.rapids.cudf.Table(col)) { tbl =>
              withResource(tbl.contiguousSplit()) { splits =>
                packets += RapidsUcxPacket.fromContiguousTable(splits.head)
              }
            }
          }
        }
      }
      // Spill first two packets to host so coalescePacketsToBatches exercises contiguous H2D + dev
      val hostSubset = scala.collection.mutable.ArrayBuffer(packets(0), packets(1))
      RapidsUcxPacket.spillBatchToHost(hostSubset)
      assert(packets(0).currentHostBuf != null && packets(1).currentHostBuf != null)
      assert(packets(2).currentDevBuf != null)

      val iter = RapidsUcxPacket.coalescePacketsToBatches(
        packets.toArray,
        Array(org.apache.spark.sql.types.LongType),
        codecCfg,
        conf.shuffleCompressionMaxBatchMemory)
      assert(iter.hasNext)
      withResource(iter.next()) { cb =>
        assert(!iter.hasNext)
        assert(cb.numRows() == 768)
        val col = cb.column(0).asInstanceOf[com.nvidia.spark.rapids.GpuColumnVector]
        withResource(col.getBase.copyToHost()) { hv =>
          assert(hv.getLong(0) == 0L && hv.getLong(255) == 255L)
          assert(hv.getLong(256) == 100L && hv.getLong(512) == 200L && hv.getLong(767) == 455L)
        }
      }
    } finally {
      com.nvidia.spark.rapids.spill.SpillFramework.shutdown()
    }
  }

  test("ParquetColumnarInputFile fetches 64KiB remote suffix in one readTail call") {
    val footerLen = 24576
    val fileBytes = new Array[Byte](131072)
    System.arraycopy(Array[Byte]('P', 'A', 'R', '1'), 0, fileBytes, 0, 4)
    for (i <- 0 until footerLen) {
      fileBytes(fileBytes.length - 8 - footerLen + i) = ((i * 31 + 7) & 0xff).toByte
    }
    java.nio.ByteBuffer.wrap(fileBytes, fileBytes.length - 8, 4)
      .order(java.nio.ByteOrder.LITTLE_ENDIAN)
      .putInt(footerLen)
    System.arraycopy(Array[Byte]('P', 'A', 'R', '1'), 0, fileBytes, fileBytes.length - 4, 4)

    var tailCalls = 0
    var vectoredCalls = 0
    val mockRemote = new com.nvidia.spark.rapids.jni.fileio.RapidsInputFile {
      override def path(): String = "s3a://unit-bucket/t.parquet"
      override def getLength(): Long = fileBytes.length.toLong
      override def getLastModificationTime(): java.util.OptionalLong =
        java.util.OptionalLong.empty()
      override def open(): com.nvidia.spark.rapids.jni.fileio.SeekableInputStream =
        throw new UnsupportedOperationException()
      override def readTail(len: Long, out: ai.rapids.cudf.HostMemoryBuffer): Unit = {
        tailCalls += 1
        assert(len >= 65536L, s"Expected >=64KiB remote suffix prefetch, got $len")
        out.setBytes(0L, fileBytes, fileBytes.length - len.toInt, len.toInt)
      }
      override def readVectored(
          out: ai.rapids.cudf.HostMemoryBuffer,
          ranges: java.util.List[com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange])
          : Unit = {
        vectoredCalls += 1
      }
    }
    val remotePath = new org.apache.hadoop.fs.Path("s3a://unit-bucket/t.parquet")
    withResource(com.nvidia.spark.rapids.fileio.ParquetColumnarInputFile
        .readFooterBufferFromInputFile(mockRemote, remotePath)) { buf =>
      assert(buf.getLength == 4L + footerLen + 8L)
      assert(tailCalls == 1 && vectoredCalls == 0,
        s"Expected 1 tail call and 0 fallback calls, got tail=$tailCalls vec=$vectoredCalls")
    }

    val copyRanges = java.util.Collections.singletonList(
      new com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange(
        1024L, 25L * 1024L * 1024L, 0L))
    val sliced = com.nvidia.spark.rapids.fileio.hadoop.S3InputFile.sliceCopyRanges(
      copyRanges, 8L * 1024L * 1024L)
    assert(sliced.length == 4,
      s"Expected 25MiB range to slice into 4x<=8MiB GETs, got ${sliced.length}")
    assert(sliced.head.destOffset == 0L && sliced.last.destOffset == 24L * 1024L * 1024L)

    com.nvidia.spark.rapids.parquet.HybridScanMultithreadedParquetPartitionReader
      .clearRemoteFooterCacheForTesting()
    val oneGiB = 1024L * 1024L * 1024L
    val pf = org.apache.spark.sql.execution.datasources.PartitionedFile(
      org.apache.spark.sql.catalyst.InternalRow.empty,
      org.apache.spark.paths.SparkPath.fromUrlString("s3a://unit-bucket/part-00000.parquet"),
      0L,
      oneGiB,
      Array.empty[String],
      0L,
      oneGiB)
    val subSplits = com.nvidia.spark.rapids.parquet.HybridScanMultithreadedParquetPartitionReader
      .sliceFilesForReadyFirst(Array(pf), enabled = true, targetSliceBytes = 128L * 1024L * 1024L)
    assert(subSplits.length == 8,
      s"Expected 1GiB S3 split to tile into 8x128MiB slices, got ${subSplits.length}")
    assert(subSplits.map(_.length).sum == oneGiB)
    assert(subSplits.sliding(2).forall { case Array(a, b) => a.start + a.length == b.start })

    val footerFetchCount = new java.util.concurrent.atomic.AtomicInteger(0)
    val localFlights =
      new java.util.concurrent.ConcurrentHashMap[String,
        java.util.concurrent.CompletableFuture[Array[Byte]]]()
    val hconf = new org.apache.hadoop.conf.Configuration()
    val pool = java.util.concurrent.Executors.newFixedThreadPool(8)
    try {
      val latch = new java.util.concurrent.CountDownLatch(1)
      val futs = subSplits.map { s =>
        pool.submit(new java.util.concurrent.Callable[Long] {
          override def call(): Long = {
            latch.await()
            withResource(
              com.nvidia.spark.rapids.parquet.HybridScanMultithreadedParquetPartitionReader
                .readOrCoalesceFooter(s, hconf, (_, _) => {
                  footerFetchCount.incrementAndGet()
                  Thread.sleep(20)
                  val b = com.nvidia.spark.rapids.HostAlloc.alloc(1024, preferPinned = false)
                  b.setBytes(0L, Array.tabulate[Byte](1024)(i => (i & 0x7f).toByte), 0, 1024)
                  b
                }, localFlights)) { hmb =>
              assert(hmb.getByte(7) == 7.toByte && hmb.getByte(511) == 127.toByte)
              hmb.getLength
            }
          }
        })
      }
      latch.countDown()
      assert(futs.forall(_.get() == 1024L))
      assert(footerFetchCount.get() == 1,
        s"Expected SingleFlight footer cache = 1 fetch, got ${footerFetchCount.get()}")
    } finally {
      pool.shutdownNow()
      com.nvidia.spark.rapids.parquet.HybridScanMultithreadedParquetPartitionReader
        .clearRemoteFooterCacheForTesting()
    }
  }

  test("sequential broadcast replay and LeftOuter aggregate stream with 0 blocking shuffles") {
    val root = Files.createTempDirectory("aqe-r5-zero-blocking")
    val master = sys.props.getOrElse("waves.master", "local[8]")
    val conf = new SparkConf().setMaster(master).setAppName(getClass.getSimpleName + "-r5")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.sql.extensions", classOf[RapidsSparkSqlExtensionPolicies].getName)
      .set("spark.ui.enabled", "false")
      .set("spark.sql.warehouse.dir", root.toUri.toString)
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.cudf.shuffle.mode", "UCX")
      .set("spark.cudf.shuffle.ucx.useWakeup", "false")
      .set("spark.cudf.shuffle.compression.codec", "zstd")
      .set("spark.sql.shuffle.orderIndependentChecksum.enabled", "false")
      .set("spark.sql.shuffle.orderIndependentChecksum.enableFullRetryOnMismatch", "false")
      .set("spark.shuffle.checksum.enabled", "false")
      .set("spark.cudf.sql.enabled", "false")
      .set("spark.cudf.sql.streamingStageGroup.enabled", "true")
      .set("spark.cudf.sql.streamingStageGroup.maxConcurrentStreamingGroups", "1")
      .set("spark.cudf.sql.pipelinedShuffle.multicastReuse.enabled", "true")
      .set("spark.cudf.sql.format.parquet.hybridScan.enabled", "true")
      .set("spark.cudf.sql.reader.chunked", "false")
      .set("spark.cudf.sql.format.parquet.reader.type", "MULTITHREADED")
      .set("spark.cudf.sql.format.parquet.reader.footer.type", "NATIVE")
      .set("spark.cudf.sql.metrics.level", "DEBUG")
      .set("spark.cudf.filecache.allowPathRegexp", ".*")
      .set("spark.cudf.filecache.blockPathRegexp", "^$")
      .set("spark.sql.parquet.datetimeRebaseModeInRead", "EXCEPTION")
      .set("spark.sql.parquet.int96RebaseModeInRead", "EXCEPTION")
      .set("spark.cudf.sql.concurrentGpuTasks", "2")
      .set("spark.cudf.sql.batchSizeBytes", "64m")
      .set("spark.cudf.memory.pinnedPool.size", "1g")
      .set("spark.cudf.memory.pageablePool.size", "3g")
      .set("spark.cudf.memory.gpu.allocFraction", "0.31")
      .set("spark.cudf.memory.gpu.maxAllocFraction", "0.41")
      .set("spark.sql.shuffle.partitions", "16")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.shuffle.pipelined.nestedProbe.enabled", "true")
      .set("spark.sql.cbo.enabled", "true")
      .set("spark.sql.cbo.planStats.enabled", "true")
      .set("spark.sql.autoBroadcastJoinThreshold", "1048576")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "1048576")
      .set("spark.cudf.filecache.enabled", "true")
      .set("spark.sql.shuffle.distributedPipelined.enabled", "false")
    val spark = SparkSession.builder().config(conf).getOrCreate()
    try {
      val sc = spark.sparkContext
      if (!sc.isLocal) {
        val deadline = System.nanoTime() + 90000000000L
        while (sc.getExecutorMemoryStatus.size < 3 && System.nanoTime() < deadline) {
          Thread.sleep(250)
        }
      }
      val suppPath = root.resolve("supp").toUri.toString
      val itemPath = root.resolve("items").toUri.toString
      val custPath = root.resolve("cust").toUri.toString
      val ordPath = root.resolve("ord").toUri.toString
      spark.sql("""SELECT id AS s_key, concat('S', id, repeat('_pad_', 40)) AS s_name
        FROM range(0, 16384, 1, 4)""")
        .write.option("compression", "uncompressed").parquet(suppPath)
      spark.sql("""SELECT pmod(id, 256) AS l_skey, CAST((id % 97) + 1 AS BIGINT) AS rev
        FROM range(0, 65536, 1, 8)""").write.parquet(itemPath)
      spark.sql("SELECT id AS c_key FROM range(0, 30000, 1, 4)")
        .write.option("compression", "uncompressed").parquet(custPath)
      spark.sql("""SELECT id AS o_id, pmod(id * 7, 30000) AS o_ckey,
        CASE WHEN id % 100 = 0 THEN 'special requests' ELSE 'normal note padding text' END AS note
        FROM range(0, 180000, 1, 8)""")
        .write.option("compression", "uncompressed").parquet(ordPath)

      spark.read.parquet(suppPath).createOrReplaceTempView("supp_t")
      spark.read.parquet(itemPath).createOrReplaceTempView("item_t")
      spark.read.parquet(custPath).createOrReplaceTempView("cust_t")
      spark.read.parquet(ordPath).createOrReplaceTempView("ord_t")

      spark.sql("""
        CREATE OR REPLACE TEMP VIEW rev0 AS
        SELECT l_skey AS supplier_no, SUM(rev) AS total_rev
        FROM item_t WHERE l_skey >= 0 GROUP BY l_skey
      """)
      val replaySql = """
        SELECT s.s_key, s.s_name, r.total_rev
        FROM supp_t s JOIN rev0 r ON s.s_key = r.supplier_no
        WHERE r.total_rev = (SELECT MAX(total_rev) FROM rev0)
        ORDER BY s.s_key
      """
      val leftOuterSql = """
        SELECT c_count, COUNT(*) AS custdist
        FROM (
          SELECT c.c_key, COUNT(o.o_id) AS c_count
          FROM cust_t c LEFT OUTER JOIN ord_t o
            ON c.c_key = o.o_ckey AND o.note NOT LIKE '%special%requests%'
          GROUP BY c.c_key
        ) x
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC
      """

      for ((label, sql) <- Seq("cte_replay" -> replaySql, "leftouter_agg" -> leftOuterSql)) {
        val (staticBc, aqeBc) =
          if (label == "cte_replay") ("1048576", "16777216") else ("65536", "65536")
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", staticBc)
        spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", aqeBc)
        spark.conf.set("spark.cudf.sql.enabled", false)
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", false)
        val expected = spark.sql(sql).collect().map(_.toString)

        spark.conf.set("spark.cudf.sql.enabled", true)
        spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", true)
        val df1 = spark.sql(sql)
        val actual1 = df1.collect().map(_.toString)
        assert(actual1.sameElements(expected), s"Parity failed on $label")
        val plan1 = df1.queryExecution.executedPlan
        val hashNonPipe = collect(plan1) {
          case g: GpuShuffleExchangeExec
            if !g.pipelined &&
              g.gpuOutputPartitioning
                .isInstanceOf[com.nvidia.spark.rapids.shims.GpuHashPartitioning] &&
              g.outputPartitioning.numPartitions > 1 => g
        }
        assert(hashNonPipe.isEmpty,
          s"Expected 0 multi-partition hash blocking exchanges on $label:\n$plan1")
        if (label == "cte_replay") {
          val itemScans = (plan1 +: subqueriesAll(plan1)).flatMap { p =>
            collect(p) {
              case s: org.apache.spark.sql.rapids.GpuFileSourceScanExec
                if s.relation.location.rootPaths.exists(_.toString.contains("items")) => s
            }
          }.distinct
          val totalItemRows = itemScans.flatMap(_.metrics.get("numOutputRows")).map(_.value).sum
          assert(totalItemRows == 65536L,
            s"Expected cte_replay to scan item_t ONCE (65536 rows), got $totalItemRows:\n$plan1")
        }
      }

      val scanSql = "SELECT SUM(o_id), SUM(o_ckey) FROM ord_t WHERE o_ckey >= 0"
      val coldDf = spark.sql(scanSql)
      val coldVal = coldDf.collect().map(_.toString)
      var hotHitNative = 0L
      val deadline = System.nanoTime() + 5000000000L
      while (hotHitNative == 0L && System.nanoTime() < deadline) {
        val hotDf = spark.sql(scanSql)
        val hotVal = hotDf.collect().map(_.toString)
        assert(hotVal.sameElements(coldVal))
        val scans = collect(hotDf.queryExecution.executedPlan) {
          case s: org.apache.spark.sql.rapids.GpuFileSourceScanExec => s
        }
        val hits = scans.flatMap(_.metrics.get("filecacheDataRangeHits")).map(_.value).sum
        val nativeBytes =
          scans.flatMap(_.metrics.get("hybridScanNativeHostBytesRead")).map(_.value).sum
        if (hits > 0L && nativeBytes > 0L) {
          hotHitNative = nativeBytes
        } else {
          Thread.sleep(50)
        }
      }
      assert(hotHitNative > 0L,
        "Expected FileCache hits on HybridScan to read local cache files natively via KvikIO")
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(root.toFile)
    }
  }

  test("multiplexed pipelined write and internal right-sizing run zero-D2H live GPU streaming") {
    val root = Files.createTempDirectory("aqe-zero-d2h-mux")
    val conf = new SparkConf().setMaster("local[8]").setAppName(getClass.getSimpleName + "-mux")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.sql.extensions", classOf[RapidsSparkSqlExtensionPolicies].getName)
      .set("spark.ui.enabled", "false")
      .set("spark.sql.warehouse.dir", root.toUri.toString)
      .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
      .set("spark.shuffle.manager.incremental",
        "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
      .set("spark.cudf.shuffle.mode", "MULTITHREADED")
      .set("spark.cudf.shuffle.ucx.useWakeup", "false")
      .set("spark.sql.shuffle.orderIndependentChecksum.enabled", "false")
      .set("spark.sql.shuffle.orderIndependentChecksum.enableFullRetryOnMismatch", "false")
      .set("spark.shuffle.checksum.enabled", "false")
      .set("spark.cudf.sql.enabled", "false")
      .set("spark.cudf.sql.streamingStageGroup.enabled", "true")
      .set("spark.cudf.sql.streamingStageGroup.maxConcurrentStreamingGroups", "1")
      .set("spark.cudf.sql.concurrentGpuTasks", "2")
      .set("spark.cudf.sql.batchSizeBytes", "16m")
      .set("spark.cudf.memory.pinnedPool.size", "1g")
      .set("spark.cudf.memory.pageablePool.size", "3g")
      .set("spark.cudf.memory.gpu.allocFraction", "0.35")
      .set("spark.cudf.memory.gpu.maxAllocFraction", "0.45")
      .set("spark.sql.files.maxPartitionBytes", "128k")
      .set("spark.sql.shuffle.partitions", "64")
      .set("spark.sql.adaptive.enabled", "true")
      .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .set("spark.sql.adaptive.pipelinedShuffle.fullPlan.enabled", "true")
      .set("spark.sql.shuffle.pipelined.nestedProbe.enabled", "true")
      .set("spark.sql.join.preferSortMergeJoin", "false")
      .set("spark.sql.autoBroadcastJoinThreshold", "-1")
      .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
      .set("spark.cudf.sql.pipelinedShuffle.skipPureSinkAndBlockingSort.enabled", "false")
      .set("spark.cudf.sql.pipelinedShuffle.lowPermitSingleGpuGuard.enabled", "false")
      .set("spark.sql.shuffle.pipelined.selectiveCostGate.enabled", "false")
    val spark = SparkSession.builder().config(conf).getOrCreate()
    try {
      val leftIn = root.resolve("left_in").toUri.toString
      val rightIn = root.resolve("right_in").toUri.toString
      spark.range(0, 120000, 1, 16)
        .selectExpr("id AS join_key", "pmod(id * 17 + 3, 100003) AS lv")
        .write.parquet(leftIn)
      spark.range(0, 120000, 1, 16)
        .selectExpr("id AS join_key", "pmod(id * 29 + 5, 100019) AS rv")
        .write.parquet(rightIn)

      def buildPipeline(s: SparkSession) = {
        val jk = org.apache.spark.sql.functions.col("join_key")
        val l = s.read.parquet(leftIn).repartition(64, jk)
        val r = s.read.parquet(rightIn).repartition(64, jk)
        l.join(r.hint("shuffle_hash"), Seq("join_key"), "inner")
          .groupBy("join_key")
          .agg(org.apache.spark.sql.functions.sum(
            org.apache.spark.sql.functions.col("lv") +
              org.apache.spark.sql.functions.col("rv")).alias("metric"))
          .selectExpr("pmod(join_key, 10007) AS bucket_key", "join_key", "metric")
          .repartition(64, org.apache.spark.sql.functions.col("bucket_key"))
      }

      val cpuOut = root.resolve("cpu_out").toUri.toString
      spark.conf.set("spark.cudf.sql.enabled", false)
      spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", false)
      buildPipeline(spark).write.parquet(cpuOut)
      val expected = spark.read.parquet(cpuOut).collect().map(_.toString).sorted

      RapidsPipelinedShuffleInternalManager.collectClusterRtmAudit(reset = true)
      val gpuOut = root.resolve("gpu_out").toUri.toString
      spark.conf.set("spark.cudf.sql.enabled", true)
      spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", true)
      buildPipeline(spark).write.parquet(gpuOut)

      val audit = RapidsPipelinedShuffleInternalManager.collectClusterRtmAudit(reset = false)
      val totalStreamBytes = audit.deviceDirectBytes + audit.hostSpilledPacketBytes
      assert(audit.deviceDirectBytes > 0L, s"Expected positive deviceDirectBytes, got $audit")
      val d2hRatio = audit.hostSpilledPacketBytes.toDouble / math.max(1L, totalStreamBytes).toDouble
      assert(d2hRatio <= 0.05,
        s"Expected <= 5% D2H spill ratio in live multiplexed mode, got $d2hRatio ($audit)")

      val parquetFiles = Files.list(root.resolve("gpu_out")).iterator()
      var partFileCount = 0
      while (parquetFiles.hasNext) {
        val p = parquetFiles.next().getFileName.toString
        if (p.endsWith(".parquet")) partFileCount += 1
      }
      assert(partFileCount == 64, s"Expected exact 64 Parquet part files, got $partFileCount")

      spark.conf.set("spark.cudf.sql.enabled", false)
      spark.conf.set("spark.sql.shuffle.distributedPipelined.enabled", false)
      val actual = spark.read.parquet(gpuOut).collect().map(_.toString).sorted
      assert(actual.sameElements(expected))
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Utils.deleteRecursively(root.toFile)
    }
  }
}
