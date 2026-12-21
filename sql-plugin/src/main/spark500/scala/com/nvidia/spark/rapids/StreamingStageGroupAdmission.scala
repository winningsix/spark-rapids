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

import scala.collection.mutable

import com.nvidia.spark.rapids.io.async.{HostMemoryThrottle, Task, TrafficController}
import com.nvidia.spark.rapids.jni.TaskPriority
import com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueue

import org.apache.spark.TaskContext

object StreamingStageGroupAdmission {
  private val leaves = new WeakHashMap[RapidsUcxOutputQueue, TrafficController]()
  private final class Window(val fifo: Long) {
    var active = 0
  }
  private val windows = mutable.Map.empty[Set[Int], Window]

  // Capture FIFO before the producer registers its depth. Once the last task finishes,
  // a later wave (or retry) must not jump ahead of unrelated work.
  private[rapids] def priorityWindow(context: TaskContext, keys: Set[Int]): Long = {
    val window = windows.synchronized {
      val w = windows.getOrElseUpdate(keys,
        new Window(TaskPriority.getTaskPriority(context.taskAttemptId())))
      w.active += 1
      w
    }
    ScalableTaskCompletion.onTaskCompletion(context) {
      windows.synchronized {
        window.active -= 1
        if (window.active == 0) windows.remove(keys)
      }
    }
    window.fifo
  }

  def seed(context: TaskContext, keys: Set[Int]): Unit = {
    val share = math.max(1L, GpuDeviceManager.getMemorySize / (keys.size + 1))
    GpuSemaphore.registerStreamingStageBudget(context, share, priorityWindow(context, keys))
  }

  // Reserve before opening a remote scan. Each leaf has its own share, scoped to
  // its output queue's lifetime, so one side of a join cannot starve the other.
  def admitLeaf(queue: RapidsUcxOutputQueue, context: TaskContext,
      batch: Long, budget: Long): Unit = {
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
