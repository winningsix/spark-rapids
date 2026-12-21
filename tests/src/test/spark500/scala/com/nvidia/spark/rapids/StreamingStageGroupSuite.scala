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
import com.nvidia.spark.rapids.shuffle.RapidsUcxPacket
import com.nvidia.spark.rapids.spill.{SpillableDeviceBufferHandle, SpillFramework, SpillUnitTestBase}

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext

class StreamingStageGroupSuite extends SpillUnitTestBase {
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

  test("blocking FIFO decrements exactly once per task and cleanup forgets depth") {
    try {
      val first = TaskPriority.getTaskPriority(1001L)
      assert(TaskPriority.getTaskPriority(1001L) == first)
      assert(TaskPriority.getTaskPriority(1002L) == first - 1)
      TaskPriority.registerTaskTopologyDepth(1001L, 2)
      assert(TaskPriority.getTaskPriority(1002L) == first - 1)
      TaskPriority.taskDone(1001L)
      assert(TaskPriority.getTaskPriority(1001L) == first - 2)
    } finally {
      TaskPriority.taskDone(1001L)
      TaskPriority.taskDone(1002L)
    }
  }

  test("priority windows span active group members but not siblings or later waves") {
    val tasks = (4001L to 4005L).map(new MockTaskContext(_, 0))
    val keys = Set(10, 20)
    try {
      val first = StreamingStageGroupAdmission.priorityWindow(tasks(0), keys)
      TaskPriority.registerTaskTopologyDepth(4001L, 2)
      val blocking = TaskPriority.getTaskPriority(4002L)
      val sibling = StreamingStageGroupAdmission.priorityWindow(tasks(2), Set(30))
      assert(first > blocking && blocking > sibling)
      assert(StreamingStageGroupAdmission.priorityWindow(tasks(3), keys) == first)
      tasks(0).markTaskComplete()
      tasks(3).markTaskComplete()
      assert(StreamingStageGroupAdmission.priorityWindow(tasks(4), keys) < sibling)
    } finally {
      tasks.filterNot(_.isCompleted()).foreach(_.markTaskComplete())
      tasks.foreach(tc => TaskPriority.taskDone(tc.taskAttemptId()))
    }
  }

  test("the device store spills upstream buffers before the terminal consumer") {
    def buffer(depth: Int, size: Long): SpillableDeviceBufferHandle = {
      val tc = new MockTaskContext(3003L - depth, 0)
      TrampolineUtil.setTaskContext(tc)
      try {
        if (depth > 0) TaskPriority.registerTaskTopologyDepth(tc.taskAttemptId(), depth)
        SpillableDeviceBufferHandle(DeviceMemoryBuffer.allocate(size))
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    }
    try {
      withResource(buffer(2, 128)) { leaf =>
        withResource(buffer(1, 256)) { intermediate =>
          withResource(buffer(0, 512)) { consumer =>
            assert(leaf.taskPriority < intermediate.taskPriority)
            assert(intermediate.taskPriority < consumer.taskPriority)
            val store = SpillFramework.stores.deviceStore
            assert(store.spill(1) == 128)
            assert(store.spill(1) == 256)
            assert(store.spill(1) == 512)
          }
        }
      }
    } finally {
      (3001L to 3003L).foreach(TaskPriority.taskDone)
    }
  }

  test("an earlier leaf producer wakes after the intermediate and terminal consumer") {
    val semaphore = new PrioritySemaphore[Long](1, 0)
    val pool = Executors.newFixedThreadPool(3)
    val order = ArrayBuffer.empty[Int]
    val tasks = Seq(2, 1, 0).map(d => (new MockTaskContext(2003L - d, 0), d))
    try {
      semaphore.acquire(() => 1, () => false, 0, 0)
      val waiters = tasks.map { case (tc, depth) =>
        val id = tc.taskAttemptId()
        val fifo = TaskPriority.getTaskPriority(id)
        if (depth > 0) TaskPriority.registerTaskTopologyDepth(id, depth)
        val priority = TaskPriority.getTaskPriority(id)
        assert(priority == fifo - (depth.toLong << 40))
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
      assert(order.toList == List(0, 1, 2))
    } finally {
      pool.shutdownNow()
      tasks.foreach { case (tc, _) => TaskPriority.taskDone(tc.taskAttemptId()) }
    }
  }
}
