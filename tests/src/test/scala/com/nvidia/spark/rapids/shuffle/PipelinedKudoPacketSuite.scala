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

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector => CudfColumnVector, Cuda, DeviceMemoryBuffer, HostMemoryBuffer, Table}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types._

class PipelinedKudoPacketSuite extends AnyFunSuite {

  private val nestedSparkTypes: Array[DataType] = Array(
    LongType,
    StringType,
    DecimalType(18, 4),
    StructType(Seq(
      StructField("k", IntegerType, nullable = true),
      StructField("v", StringType, nullable = true))))

  private def buildSampleKudoDeviceSlices(): Array[(DeviceMemoryBuffer, Int)] = {
    withResource(CudfColumnVector.fromBoxedLongs(10L, null, 30L, 40L, 50L)) { c0 =>
      withResource(CudfColumnVector.fromStrings("alpha", null, "gamma", "", "omega")) { c1 =>
        withResource(CudfColumnVector.decimalFromBoxedLongs(-4, 12345L, null, -99L, 0L, 777L)) {
          c2 =>
            withResource(CudfColumnVector.fromBoxedInts(1, 2, null, 4, 5)) { sk =>
              withResource(CudfColumnVector.fromStrings("x", "yy", null, "zzzz", "w")) { sv =>
                withResource(CudfColumnVector.makeStruct(5, sk, sv)) { st =>
                  withResource(new Table(c0, c1, c2, st)) { tbl =>
                    val dmbs = KudoGpuSerializer.splitAndSerializeToDevice(tbl, 2, 4)
                    withResource(dmbs(0)) { dataDev =>
                      withResource(dmbs(1)) { offDev =>
                        withResource(HostMemoryBuffer.allocate(offDev.getLength, false)) { offH =>
                          offH.copyFromDeviceBufferAsync(offDev, Cuda.DEFAULT_STREAM)
                          Cuda.DEFAULT_STREAM.sync()
                          val counts = Array(2, 2, 1)
                          counts.indices.map { i =>
                            val s = offH.getLong(i * 8L)
                            val e = offH.getLong((i + 1) * 8L)
                            (dataDev.slice(s, e - s), counts(i))
                          }.toArray
                        }
                      }
                    }
                  }
                }
              }
            }
        }
      }
    }
  }

  test("Kudo packet round-trip coalesces device, host, mixed, and empty slices without leaks") {
    val codecCfg = new TableCompressionCodecConfig(65536L, 65536L)
    val slices = buildSampleKudoDeviceSlices()
    try {
      // 1. Device-resident packet + wire-simulated host packet + spilled packet + empty packet
      val p0 = withResource(slices(0)._1) { b =>
        RapidsUcxPacket.fromKudoDevice(b, slices(0)._2, fromLocal = true)
      }
      slices(0) = (null, 0)
      assert(p0.isKudoPacket && p0.isLocalRead && p0.rowCount == 2L)

      val p1WireHost = withResource(slices(1)._1) { b =>
        val raw = RapidsUcxPacket.fromKudoDevice(b, slices(1)._2, fromLocal = false)
        withResource(raw) { r =>
          val hb = HostMemoryBuffer.allocate(r.dataSize, false)
          hb.copyFromDeviceBuffer(r.currentDevBuf)
          RapidsUcxPacket.fromHostMetaBytes(r.serializedMeta, hb)
        }
      }
      slices(1) = (null, 0)
      assert(p1WireHost.isKudoPacket && !p1WireHost.isLocalRead && p1WireHost.rowCount == 2L)

      val p2Spilled = withResource(slices(2)._1) { b =>
        val pkt = RapidsUcxPacket.fromKudoDevice(b, slices(2)._2, fromLocal = false)
        RapidsUcxPacket.spillBatchToHost(ArrayBuffer(pkt))
        pkt.markFromLocalExecutor()
        pkt
      }
      slices(2) = (null, 0)
      assert(p2Spilled.isLocalRead && p2Spilled.currentDevBuf == null)

      val pEmpty = RapidsUcxPacket.fromKudoEmpty(0, fromLocal = true)
      val retained = p0.retainCopy()

      val batches = RapidsUcxPacket.coalescePacketsToBatches(
        Array(p0, pEmpty, p1WireHost, p2Spilled),
        nestedSparkTypes,
        codecCfg,
        128L << 20).toArray
      withResource(batches) { _ =>
        assert(batches.length == 1)
        assert(batches(0).numRows() == 5)
        assert(batches(0).numCols() == 4)
      }

      // Single retained Kudo packet zero-copy device assembly
      withResource(retained.toColumnarBatch(nestedSparkTypes)) { singleCb =>
        assert(singleCb.numRows() == 2)
        assert(singleCb.numCols() == 4)
      }

      // Zero-column (rows-only) Kudo packet coalescing
      val r0 = RapidsUcxPacket.fromKudoEmpty(7, fromLocal = true)
      val r1 = RapidsUcxPacket.fromDirectMetaBytes(r0.serializedMeta, null)
      val rowBatches = RapidsUcxPacket.coalescePacketsToBatches(
        Array(r0, r1), Array.empty[DataType], codecCfg, 64L << 20).toArray
      withResource(rowBatches) { _ =>
        assert(rowBatches.length == 1 && rowBatches(0).numRows() == 14)
      }
    } finally {
      slices.foreach { case (b, _) => if (b != null) b.close() }
    }
  }

  test("host LZ4 compression and off-semaphore decompression preserve compressible Kudo batches") {
    val codecCfg = new TableCompressionCodecConfig(65536L, 65536L)
    val n = 2048
    val repeated = Array.fill(n)("compressible_payload_value_0123456789")
    val longs = Array.tabulate[java.lang.Long](n)(i => java.lang.Long.valueOf(i.toLong))
    val types = Array[DataType](LongType, StringType)
    val (slice0, slice1) = withResource(CudfColumnVector.fromBoxedLongs(longs: _*)) { c0 =>
      withResource(CudfColumnVector.fromStrings(repeated: _*)) { c1 =>
        withResource(new Table(c0, c1)) { tbl =>
          val dmbs = KudoGpuSerializer.splitAndSerializeToDevice(tbl, 1024)
          withResource(dmbs(0)) { dataDev =>
            withResource(dmbs(1)) { offDev =>
              withResource(HostMemoryBuffer.allocate(offDev.getLength, false)) { offH =>
                offH.copyFromDeviceBufferAsync(offDev, Cuda.DEFAULT_STREAM)
                Cuda.DEFAULT_STREAM.sync()
                val b0 = offH.getLong(0L)
                val b1 = offH.getLong(8L)
                val b2 = offH.getLong(16L)
                (dataDev.slice(b0, b1 - b0), dataDev.slice(b1, b2 - b1))
              }
            }
          }
        }
      }
    }
    val p0 = withResource(slice0)(b => RapidsUcxPacket.fromKudoDevice(b, 1024))
    val p1 = withResource(slice1)(b => RapidsUcxPacket.fromKudoDevice(b, 1024))
    val rawSz0 = p0.dataSize
    RapidsUcxPacket.spillBatchToHost(ArrayBuffer(p0, p1))
    assert(p0.isKudoLz4 && p0.dataSize < rawSz0 / 2 && p0.uncompressedDataSize == rawSz0)

    // Wire round-trip of LZ4-compressed Kudo packet
    val p1Wire = withResource(p1) { r =>
      val hb = HostMemoryBuffer.allocate(r.dataSize, false)
      hb.copyFromHostBuffer(0L, r.currentHostBuf, 0L, r.dataSize)
      RapidsUcxPacket.fromHostMetaBytes(r.serializedMeta, hb)
    }
    assert(p1Wire.isKudoLz4 && p1Wire.uncompressedDataSize == rawSz0)

    val toBuild = Array(p0, p1Wire)
    RapidsUcxPacket.decompressHostKudoBeforeSemaphore(toBuild)
    assert(toBuild.forall(p => !p.isKudoLz4 && p.dataSize == rawSz0))

    val out = RapidsUcxPacket.coalescePacketsToBatches(
      toBuild, types, codecCfg, 128L << 20).toArray
    withResource(out) { _ =>
      assert(out.length == 1 && out(0).numRows() == 2048)
    }
  }

  test("uncompressed host spill and multiBufferCopyAsync coalesce fragmented and mixed slices") {
    val codecCfg = new TableCompressionCodecConfig(65536L, 65536L)
    val n = 2048
    val repeated = Array.fill(n)("uncompressed_ring_payload_0123456789")
    val longs = Array.tabulate[java.lang.Long](n)(i => java.lang.Long.valueOf(i.toLong))
    val types = Array[DataType](LongType, StringType)
    val slices = withResource(CudfColumnVector.fromBoxedLongs(longs: _*)) { c0 =>
      withResource(CudfColumnVector.fromStrings(repeated: _*)) { c1 =>
        withResource(new Table(c0, c1)) { tbl =>
          val dmbs = KudoGpuSerializer.splitAndSerializeToDevice(tbl, 256, 512, 768, 1024, 1536)
          withResource(dmbs(0)) { dataDev =>
            withResource(dmbs(1)) { offDev =>
              withResource(HostMemoryBuffer.allocate(offDev.getLength, false)) { offH =>
                offH.copyFromDeviceBufferAsync(offDev, Cuda.DEFAULT_STREAM)
                Cuda.DEFAULT_STREAM.sync()
                val counts = Array(256, 256, 256, 256, 512, 512)
                counts.indices.map { i =>
                  val s = offH.getLong(i * 8L)
                  val e = offH.getLong((i + 1) * 8L)
                  (dataDev.slice(s, e - s), counts(i))
                }.toArray
              }
            }
          }
        }
      }
    }
    try {
      // Spill slices 0..4 with preferUncompressedHost = true (0 LZ4 compression) and keep slice 5
      // on GPU device memory to exercise mixed coalesced H2D + D2D multiBufferCopyAsync assembly.
      val spilled = new ArrayBuffer[RapidsUcxPacket](5)
      (0 until 5).foreach { idx =>
        spilled += withResource(slices(idx)._1) { b =>
          RapidsUcxPacket.fromKudoDevice(b, slices(idx)._2, fromLocal = true)
        }
        slices(idx) = (null, 0)
      }
      RapidsUcxPacket.spillBatchToHost(spilled, preferUncompressedHost = true)
      assert(spilled.forall(p => !p.isKudoLz4 && p.currentDevBuf == null))

      // Fragment slices 1 and 3 into independent non-adjacent host allocations (>4 spans) so
      // decompressHostKudoBeforeSemaphore exercises off-semaphore host coalescing.
      Seq(1, 3).foreach { idx =>
        val orig = spilled(idx)
        val isolated = HostMemoryBuffer.allocate(orig.dataSize, false)
        isolated.copyFromHostBuffer(0L, orig.currentHostBuf, 0L, orig.dataSize)
        val meta = orig.serializedMeta
        orig.close()
        spilled(idx) = RapidsUcxPacket.fromHostMetaBytes(meta, isolated)
      }

      val devPkt = withResource(slices(5)._1) { b =>
        RapidsUcxPacket.fromKudoDevice(b, slices(5)._2, fromLocal = true)
      }
      slices(5) = (null, 0)

      val allPkts = (spilled :+ devPkt).toArray
      RapidsUcxPacket.decompressHostKudoBeforeSemaphore(allPkts)
      val out = RapidsUcxPacket.coalescePacketsToBatches(
        allPkts, types, codecCfg, 128L << 20).toArray
      withResource(out) { _ =>
        assert(out.length == 1 && out(0).numRows() == n)
      }
    } finally {
      slices.foreach { case (b, _) => if (b != null) b.close() }
    }
  }
}
