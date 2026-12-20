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

import com.nvidia.spark.rapids.io.async.{HostMemoryThrottle, Task, TrafficController}
import com.nvidia.spark.rapids.jni.TaskPriority
import com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueue

import org.apache.spark.TaskContext

object StreamingStageGroupAdmission {
  private val leaves = new WeakHashMap[RapidsUcxOutputQueue, TrafficController]()

  // JNI builds predating topology registration still support FIFO task priorities.
  private lazy val register = try {
    Some(classOf[TaskPriority].getMethod("registerTaskTopologyDepth",
      classOf[Long], classOf[Int]))
  } catch {
    case _: NoSuchMethodException => None
  }

  def registerDepth(id: Long, depth: Int): Unit = {
    register.foreach(_.invoke(null, Long.box(id), Int.box(depth)))
  }

  def seed(stageId: Int, stageCount: Int): Unit = {
    val share = math.max(1L, GpuDeviceManager.getMemorySize / stageCount)
    GpuSemaphore.registerStreamingStageBudget(stageId, share)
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
