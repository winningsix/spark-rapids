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

package com.nvidia.spark.rapids

import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.jni.TaskPriority
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext

class StreamingStageGroupSuite extends AnyFunSuite {
  private def context(id: Long, depth: Int) = new MockTaskContext(id, 0) {
    override def getLocalProperty(key: String): String = key match {
      case StreamingStageGroupPriority.UpstreamDepth if depth > 0 => depth.toString
      case StreamingStageGroupPriority.StageCount if depth >= 0 => "3"
      case _ => null
    }
  }

  test("blocking FIFO is unchanged and the topology adjustment saturates without wrapping") {
    val first = context(1001L, -1)
    val second = context(1002L, -1)
    try {
      val base = TaskPriority.getTaskPriority(first.taskAttemptId())
      assert(StreamingStageGroupPriority.get(first) == base)
      assert(StreamingStageGroupPriority.get(second) < base)
      assert(StreamingStageGroupPriority.adjust(Long.MinValue, 0) == Long.MinValue)
      assert(StreamingStageGroupPriority.adjust(Long.MinValue + 1, 1) == Long.MinValue)
      assert(StreamingStageGroupPriority.adjust(Long.MaxValue, Int.MaxValue) == Long.MinValue)
      assert(StreamingStageGroupPriority.adjust(Long.MaxValue, 1 << 23) == -1)
    } finally {
      TaskPriority.taskDone(first.taskAttemptId())
      TaskPriority.taskDone(second.taskAttemptId())
    }
  }

  test("three cold stages fit while two blocking tasks still exhaust the same pool") {
    val conf = new SQLConf
    conf.setConfString(RapidsConf.CONCURRENT_GPU_TASKS.key, "2")
    val pool = 12L << 30
    def cold(depth: Int): Long = {
      val seed = GpuSemaphore.computeDefaultMemory(conf, context(depth, depth), pool)
      val estimator = new GpuStageMemoryEstimator(depth, seed, allowDynamicUpdate = true)
      GpuSemaphore.memToPermits(estimator.estimate())
    }
    val blocking = new PrioritySemaphore[Long](GpuSemaphore.memToPermits(pool), 0)
    assert(cold(-1) == GpuSemaphore.memToPermits(pool / 2))
    assert(blocking.tryAcquire(cold(-1), 0, () => false, 1))
    assert(blocking.tryAcquire(cold(-1), 0, () => false, 2))
    assert(!blocking.tryAcquire(1, 0, () => false, 3))
    val group = new PrioritySemaphore[Long](GpuSemaphore.memToPermits(pool), 0)
    Seq(2, 1, 0).foreach { depth =>
      assert(group.tryAcquire(cold(depth), 0, () => false, depth))
    }
    assert(!group.tryAcquire(1, 0, () => false, 4))
  }

  test("an earlier leaf producer wakes after the intermediate and terminal consumer") {
    val semaphore = new PrioritySemaphore[Long](1, 0)
    val pool = Executors.newFixedThreadPool(3)
    val order = ArrayBuffer.empty[Int]
    val tasks = Seq(2, 1, 0).map(d => context(2003L - d, d))
    try {
      semaphore.acquire(() => 1, () => false, 0, 0)
      val waiters = tasks.map { tc =>
        val id = tc.taskAttemptId()
        val fifo = TaskPriority.getTaskPriority(id)
        val depth = StreamingStageGroupPriority.depth(tc)
        StreamingStageGroupPriority.registerProducer(tc, depth)
        val priority = StreamingStageGroupPriority.get(tc)
        assert(priority == fifo - (depth.toLong << 40))
        if (classOf[TaskPriority].getMethods.exists(_.getName == "registerTaskTopologyDepth")) {
          assert(TaskPriority.getTaskPriority(id) == priority)
        }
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
      val bridge = tasks.map(tc => new ComparableFutureTask(
        PrioritizedCpuBridgeTask(() => (), tc)))
      assert(bridge.sortWith(CpuBridgeTaskComparator.compare(_, _) < 0) == bridge.reverse)
    } finally {
      pool.shutdownNow()
      tasks.foreach(tc => TaskPriority.taskDone(tc.taskAttemptId()))
    }
  }
}
