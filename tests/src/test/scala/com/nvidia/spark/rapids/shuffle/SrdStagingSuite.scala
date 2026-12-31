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

import com.nvidia.spark.rapids.shuffle.RapidsStreamingChunkController._
import org.scalatest.funsuite.AnyFunSuite

class SrdStagingSuite extends AnyFunSuite {
  test("SRD and non-RDMA TCP win over CUDA mask unless negated") {
    assert(usePinnedStaging("self,cuda_copy,cuda_ipc,tcp,srd"))
    assert(usePinnedStaging("self,sm,cuda_ipc,cuda_copy,tcp"))
    assert(!usePinnedStaging("self,cuda_ipc,rc_mlx5,dc_mlx5"))
    assert(!usePinnedStaging("self,cuda_ipc,tcp,rc_mlx5"))
    assert(!usePinnedStaging("^tcp,srd"))
  }

  test("staging slot credits stay bounded and are returned individually") {
    val slots = new StagingWindow(32)
    val acquired = ArrayBuffer.empty[Int]
    (0 until 34).foreach(_ => slots.acquire(i => acquired += i))
    assert(acquired.distinct.length == 32 && acquired.length == 32)
    slots.release(17)
    assert(acquired.length == 33 && acquired.last == 17)
    slots.release(3)
    assert(acquired.length == 34 && acquired.last == 3)
    assert(32L * SRD_SLICE_BYTES == (512L << 20))
    val slices = computeSliceRanges((32L << 20) + 1, SRD_SLICE_BYTES).toList
    assert(slices.map(_.length) == List(16L << 20, 16L << 20, 1L))
    assert(slices.last.offset == (32L << 20))
  }

  test("multi-lane RapidsUcxStreamingCommunicator binds parallel TCP lanes and stripes") {
    import ai.rapids.cudf.ColumnVector
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.RapidsConf
    import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer
    import org.apache.spark.SparkConf
    import org.apache.spark.sql.rapids.RapidsUcxPeerInfo
    import org.apache.spark.sql.types.{DataType, LongType}

    if (com.nvidia.spark.rapids.GpuDeviceManager.getDeviceId().isEmpty) {
      com.nvidia.spark.rapids.GpuDeviceManager.setGpuDeviceAndAcquire(0)
    }
    val conf = new RapidsConf(new SparkConf()
      .set(RapidsConf.SHUFFLE_UCX_USE_WAKEUP.key, "false")
      .set(RapidsConf.SHUFFLE_UCX_STREAMING_NUM_LANES.key, "4"))
    val shuffleId = 90910
    val numParts = 8
    val outQ = RapidsUcxOutputQueueManager.prepareShuffle(shuffleId, numParts)
    try {
      withResource(RapidsUcxTransportBridge.create(conf)) { srv =>
        withResource(RapidsUcxTransportBridge.create(conf)) { cli =>
          val srvPort = srv.startListener("127.0.0.1")
          val cliPort = cli.startListener("127.0.0.1")
          assert(srv.extraListenerPorts.length == 3)
          assert(cli.extraListenerPorts.length == 3)
          val srvPeer = RapidsUcxPeerInfo("srv", 1, "127.0.0.1", srvPort, srv.extraListenerPorts)
          val cliPeer = RapidsUcxPeerInfo("cli", 2, "127.0.0.1", cliPort, cli.extraListenerPorts)
          assert(srvPeer.allUcxPorts.distinct.length == 4)
          srv.setLocalPeerIndex(1)
          cli.setLocalPeerIndex(2)
          srv.connectPeer(cliPeer)
          cli.connectPeer(srvPeer)

          outQ.beginLocalWriter(1, isSingleUse = true, context = null)
          (0 until numParts).foreach { pIdx =>
            val vals = (0 until 64).map(i => (pIdx * 1000 + i).toLong)
            withResource(ColumnVector.fromLongs(vals: _*)) {
              c0 =>
                withResource(new ai.rapids.cudf.Table(c0)) { tbl =>
                  val dmbs = KudoGpuSerializer.splitAndSerializeToDevice(tbl)
                  withResource(dmbs(0)) { dataDev =>
                    withResource(dmbs(1)) { _ =>
                      val pkt = RapidsUcxPacket.fromKudoDevice(dataDev, 64)
                      outQ.enqueueBatch(Array(pIdx), Array(pkt), isSingleUse = true)
                    }
                  }
                }
            }
          }
          outQ.endLocalWriter()
          outQ.markGlobalAllMappersDone(numParts)

          val schema = Array[DataType](LongType)
          var totalRows = 0L
          (0 until numParts).foreach { pIdx =>
            withResource(new RapidsUcxExchangeQueue(shuffleId = shuffleId)) { exQ =>
              exQ.registerSource(
                cli.openRemoteSource(srvPeer, shuffleId, numParts, pIdx, singleUse = true, exQ))
              exQ.markNoMoreSources()
              var done = false
              while (!done) {
                val (pktOpt, _) = exQ.pollNext(null, 15000L)
                pktOpt match {
                  case None =>
                    done = true
                  case Some(p) =>
                    withResource(p.toColumnarBatch(schema)) { cb =>
                      totalRows += cb.numRows()
                    }
                }
              }
            }
          }
          assert(totalRows == numParts * 64L)
        }
      }
    } finally {
      RapidsUcxOutputQueueManager.unregisterShuffle(shuffleId)
    }
  }
}
