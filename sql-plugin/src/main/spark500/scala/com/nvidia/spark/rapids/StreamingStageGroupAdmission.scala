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

import java.util.WeakHashMap
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable

import com.nvidia.spark.rapids.io.async.{HostMemoryThrottle, Task, TrafficController}
import com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueue

import org.apache.spark.TaskContext

object StreamingStageGroupAdmission {
  private val waitingReadyConsumers = new AtomicInteger()

  def acquireForReadyBatch(context: TaskContext): Unit = {
    waitingReadyConsumers.incrementAndGet()
    try {
      GpuSemaphore.acquireIfNecessary(context)
    } finally {
      if (waitingReadyConsumers.decrementAndGet() == 0) {
        waitingReadyConsumers.synchronized { waitingReadyConsumers.notifyAll() }
      }
    }
  }

  // Only yield at a producer batch boundary, outside queue locks and without
  // holding the GPU. A slow consumer must never become a dependency of the scan.
  def yieldToConsumers(queue: RapidsUcxOutputQueue, beforeWait: () => Unit): Unit = {
    if (waitingReadyConsumers.get() > 0 && queue.isOverContinueThreshold) {
      beforeWait()
      waitingReadyConsumers.synchronized {
        if (waitingReadyConsumers.get() > 0) {
          TaskRegistryTracker.withRmmPoolWait { waitingReadyConsumers.wait(2L) }
        }
      }
    }
  }

  private val leaves = new WeakHashMap[RapidsUcxOutputQueue, TrafficController]()
  private final class Window(val capacity: Int) {
    val attempts = mutable.HashMap.empty[Long, Int]
  }
  private val windows = mutable.Map.empty[Set[Int], Window]

  // A task can deserialize several dependencies and also open a producer iterator.
  // Charge it once per connected group, independently of GPU permit acquisition.
  def register(context: TaskContext, keys: Set[Int], capacity: Int): Unit = {
    val id = context.taskAttemptId()
    val (window, first) = windows.synchronized {
      val w = windows.getOrElseUpdate(keys, new Window(capacity))
      (w, w.attempts.put(id, context.stageId()).isEmpty)
    }
    if (first) {
      ScalableTaskCompletion.onTaskCompletion(context) {
        windows.synchronized {
          window.attempts.remove(id)
          if (window.attempts.isEmpty) windows.remove(keys)
        }
      }
    }
  }

  // Reserve room for late consumers and groups, even before their first task arrives.
  private[rapids] def stageShare(keys: Set[Int], device: Long, capacity: Int): Long =
    windows.synchronized {
      val stages = windows.get(keys).fold(0)(_.attempts.valuesIterator.toSet.size)
      val groups = math.max(capacity, windows.size)
      math.max(1L, device / groups / math.max(stages, keys.size + 1))
    }

  def deviceBudget(context: TaskContext): Option[Long] = {
    val id = context.taskAttemptId()
    val device = GpuDeviceManager.getMemorySize
    windows.synchronized {
      windows.iterator.collect {
        case (keys, w) if w.attempts.contains(id) => stageShare(keys, device, w.capacity)
      }.minOption
    }
  }

  // Reserve before opening a remote scan. Each leaf has its own share, scoped to
  // its output queue's lifetime, so one side of a join cannot starve the other.
  def admitLeaf(queue: RapidsUcxOutputQueue, context: TaskContext,
      batch: Long, budget: Long): Unit = {
    require(batch <= budget, "Remote scan exceeds its streaming reservation")
    val controller = leaves.synchronized {
      leaves.computeIfAbsent(queue, _ => new TrafficController(new HostMemoryThrottle(budget)))
    }
    val reservation = new Task[Unit](batch, () => ())
    controller.blockUntilRunnable(reservation)
    ScalableTaskCompletion.onTaskCompletion(context) {
      controller.taskCompleted(reservation)
    }
  }
}
