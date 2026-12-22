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

package com.nvidia.spark.rapids

import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.DeviceMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.TaskPriority
import com.nvidia.spark.rapids.shuffle.{PipelinedGroupLostException, RapidsBatchCallback, RapidsPacketBatch, RapidsUcxOutputQueue, RapidsUcxPacket, UcxPinnedOverflow}
import com.nvidia.spark.rapids.spill.{SpillableDeviceBufferHandle, SpillFramework, SpillUnitTestBase}

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext

class StreamingStageGroupSuite extends SpillUnitTestBase {
  test("UCX overflow credit follows the last live slice, not the writer") {
    val pool = new UcxPinnedOverflow
    assert(pool.tryAllocate(1, 0).isEmpty)
    val retained = withResource(pool.tryAllocate(1024, 1024).get)(_.slice(0, 1))
    withResource(retained) { _ =>
      assert(pool.tryAllocate(1, 1024).isEmpty)
    }
    withResource(pool.tryAllocate(1024, 1024).get) { buffer =>
      assert(buffer.getLength == 1024)
    }
  }

  test("single-use UCX overflow keeps distinct host slices after the writer releases its input") {
    val output = new RapidsUcxOutputQueue(18, 2, 1L)
    try {
      val (first, types) = buildTableOfLongs(100)
      withResource(first) { a =>
        withResource(buildTableOfLongs(257)._1) { b =>
          Arm.closeOnExcept(RapidsUcxPacket.fromContiguousTable(a)) { left =>
            Arm.closeOnExcept(RapidsUcxPacket.fromContiguousTable(b)) { right =>
              val budget = left.dataSize + right.dataSize
              output.enqueueBatch(Array(0, 1), Array(left, right), true, budget)
            }
          }
        }
      }
      output.markGlobalAllMappersDone(2)
      val rows = ArrayBuffer.empty[Int]
      val reader = new RapidsBatchCallback {
        override def onBatch(batch: RapidsPacketBatch): Unit = {
          withResource(batch.packets) { packets =>
            assert(packets.length == 1 && packets.head.currentHostBuf != null)
            withResource(packets.head.toColumnarBatch(types)) { cb =>
              rows += cb.numRows()
              withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
                host => assert(host.getLong(cb.numRows() - 1) == cb.numRows() - 1L)
              }
            }
          }
        }
      }
      output.requestBatch(1, true, 0, reader)
      output.requestBatch(0, true, 0, reader)
      assert(rows.toList == List(257, 100))
    } finally {
      output.closeAndRelease()
    }
  }

  test("local shuffle holds the same GPU buffer and restores a spilled replay") {
    val (ct, types) = buildTableOfLongs(4096)
    val address = ct.getBuffer.getAddress
    val held = SpillableColumnarBatch(ct, types, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
    withResource(RapidsUcxPacket.fromLocal(held)) { owner =>
      withResource(owner.retainCopy().toColumnarBatch(types)) { batch =>
        val col = batch.column(0).asInstanceOf[GpuColumnVectorFromBuffer]
        assert(col.getBuffer.getAddress == address)
      }
      assert(SpillFramework.stores.deviceStore.spill(1) > 0)
      withResource(owner.retainCopy().toColumnarBatch(types)) { restored =>
        assert(restored.numRows() == 4096)
        withResource(restored.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
          host => assert(host.getLong(4095) == 4095L)
        }
      }
    }
  }

  test("a live reader gets the GPU packet but later groups replay only host data") {
    val output = new RapidsUcxOutputQueue(17, 1, Long.MaxValue)
    try {
      val (table, types) = buildTableOfLongs(100)
      withResource(table) { t =>
        val size = withResource(RapidsUcxPacket.fromContiguousTable(t))(_.replayBytes)
        val received = ArrayBuffer.empty[Boolean]
        val read = new RapidsBatchCallback {
          override def onBatch(batch: RapidsPacketBatch): Unit = {
            assert(batch.packets.length == 1)
            withResource(batch.packets.head) { p =>
              received += (p.currentDevBuf != null)
              withResource(p.toColumnarBatch(types)) { cb =>
                assert(cb.numRows() == 100)
                withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
                  host => assert(host.getLong(99) == 99L)
                }
              }
            }
          }
        }
        output.requestBatch(0, false, 0, read)
        output.enqueueBatch(Array(0), Array(RapidsUcxPacket.fromContiguousTable(t)),
          isSingleUse = false, hostBudget = size, tee = true)
        assert(received.toList == List(true))
        withResource(RapidsUcxPacket.fromContiguousTable(t)) { packet =>
          val lost = intercept[PipelinedGroupLostException] {
            output.enqueueBatch(Array(0), Array(packet), false, size, tee = true)
          }
          assert(lost.shuffleId == 17)
        }
        output.markGlobalAllMappersDone(1)
        output.requestBatch(0, false, 0, read)
        output.requestBatch(0, false, 0, read)
        assert(received.toList == List(true, false, false))
      }
    } finally {
      output.closeAndRelease()
    }
  }

  test("executor stage reservations cover late arrivals and repeated dependency reads") {
    val tasks = (5001L to 5004L).map(new MockTaskContext(_, 0))
    val groups = Seq(Set(1), Set(2, 3), Set(4))
    try {
      val admission = StreamingStageGroupAdmission
      admission.register(tasks.head, groups.head, 2)
      admission.register(tasks.head, groups.head, 2)
      assert(admission.stageShare(groups.head, 1200, 2) == 300)
      admission.register(tasks(1), groups(1), 2)
      assert(admission.stageShare(groups(1), 1200, 2) == 200)
      admission.register(tasks(2), groups(2), 2)
      assert(groups.map(g => admission.stageShare(g, 1200, 2) * (g.size + 1)).sum <= 1200)
      tasks.head.markTaskComplete()
      assert(admission.stageShare(groups(1), 1200, 2) == 200)
      assert(admission.deviceBudget(tasks.head).isEmpty)
      admission.register(tasks.last, groups.head, 2)
      assert(admission.deviceBudget(tasks.last).isDefined)
    } finally {
      tasks.filterNot(_.isCompleted()).foreach(_.markTaskComplete())
      tasks.foreach(tc => TaskPriority.taskDone(tc.taskAttemptId()))
    }
  }

  test("streaming admission does not change upstream FIFO task priorities") {
    val task = new MockTaskContext(1001L, 0)
    try {
      val first = TaskPriority.getTaskPriority(1001L)
      assert(TaskPriority.getTaskPriority(1001L) == first)
      assert(TaskPriority.getTaskPriority(1002L) == first - 1)
      StreamingStageGroupAdmission.register(task, Set(1), 2)
      assert(TaskPriority.getTaskPriority(1001L) == first)
      assert(TaskPriority.getTaskPriority(1002L) == first - 1)
      task.markTaskComplete()
      TaskPriority.taskDone(1001L)
      assert(TaskPriority.getTaskPriority(1001L) == first - 2)
    } finally {
      TaskPriority.taskDone(1001L)
      TaskPriority.taskDone(1002L)
    }
  }

  test("group reservations span active group members but not siblings or later waves") {
    val tasks = (4001L to 4005L).map(new MockTaskContext(_, 0))
    val keys = Set(10, 20)
    try {
      val admission = StreamingStageGroupAdmission
      admission.register(tasks(0), keys, 1)
      assert(admission.deviceBudget(tasks(1)).isEmpty)
      admission.register(tasks(2), Set(30), 1)
      admission.register(tasks(3), keys, 1)
      tasks(0).markTaskComplete()
      assert(admission.stageShare(Set(30), 1200, 1) == 300)
      tasks(3).markTaskComplete()
      assert(admission.stageShare(Set(30), 1200, 1) == 600)
      admission.register(tasks(4), keys, 1)
      assert(admission.stageShare(keys, 1200, 1) == 200)
    } finally {
      tasks.filterNot(_.isCompleted()).foreach(_.markTaskComplete())
      tasks.foreach(tc => TaskPriority.taskDone(tc.taskAttemptId()))
    }
  }

  test("the device store preserves FIFO priority across streaming stages") {
    def buffer(depth: Int, size: Long): SpillableDeviceBufferHandle = {
      val tc = new MockTaskContext(3003L - depth, 0)
      TrampolineUtil.setTaskContext(tc)
      try {
        SpillableDeviceBufferHandle(DeviceMemoryBuffer.allocate(size))
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    }
    try {
      withResource(buffer(2, 128)) { leaf =>
        withResource(buffer(1, 256)) { intermediate =>
          withResource(buffer(0, 512)) { consumer =>
            assert(leaf.taskPriority > intermediate.taskPriority)
            assert(intermediate.taskPriority > consumer.taskPriority)
            val store = SpillFramework.stores.deviceStore
            assert(store.spill(1) == 512)
            assert(store.spill(1) == 256)
            assert(store.spill(1) == 128)
          }
        }
      }
    } finally {
      (3001L to 3003L).foreach(TaskPriority.taskDone)
    }
  }

  test("the CPU bridge and semaphore preserve submission order regardless of depth") {
    val semaphore = new PrioritySemaphore[Long](1, 0)
    val pool = Executors.newFixedThreadPool(3)
    val order = ArrayBuffer.empty[Int]
    val tasks = Seq(2, 1, 0).map(d => (new MockTaskContext(2003L - d, 0), d))
    try {
      semaphore.acquire(() => 1, () => false, 0, 0)
      val waiters = tasks.map { case (tc, depth) =>
        val id = tc.taskAttemptId()
        val priority = TaskPriority.getTaskPriority(id)
        assert(PrioritizedCpuBridgeTask(() => (), tc).priority == priority)
        // computePermits runs under the semaphore lock. Once the latch opens the
        // releasing thread cannot take that lock until this waiter is queued.
        val entered = new CountDownLatch(1)
        val waiter = pool.submit(new Runnable {
          override def run(): Unit = {
            semaphore.acquire(() => { entered.countDown(); 1L }, () => false, priority, id)
            try {
              order += depth
            } finally {
              semaphore.release(1)
            }
          }
        })
        assert(entered.await(10, TimeUnit.SECONDS))
        waiter
      }
      semaphore.release(1)
      waiters.foreach(_.get(10, TimeUnit.SECONDS))
      assert(order.toList == List(2, 1, 0))
    } finally {
      pool.shutdownNow()
      tasks.foreach { case (tc, _) => TaskPriority.taskDone(tc.taskAttemptId()) }
    }
  }
}
