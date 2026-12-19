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

import com.nvidia.spark.rapids.jni.TaskPriority

import org.apache.spark.TaskContext

/** Task-local metadata, shared by the owning thread and its async runners. */
object StreamingStageGroupPriority {
  val StageCount = "spark.rapids.internal.streamingStageGroup.stageCount"
  val UpstreamDepth = "spark.rapids.internal.streamingStageGroup.upstreamDepth"
  val ScanBudget = "spark.rapids.internal.streamingStageGroup.scanBudget"
  private val Tier = 1L << 40

  // Older JNI builds only have FIFO lookup and taskDone. Keep the original FIFO value
  // assigned at task start; never apply the offset twice on builds with a native setter.
  private lazy val nativeSetter = try {
    Some(classOf[TaskPriority].getMethod("setTaskPriority", classOf[Long], classOf[Long]))
  } catch {
    case _: NoSuchMethodException => None
  }

  def adjust(base: Long, upstreamDepth: Int): Long = {
    if (upstreamDepth <= 0) {
      base
    } else if (upstreamDepth > Long.MaxValue / Tier) {
      (BigInt(base) - BigInt(upstreamDepth) * Tier).max(Long.MinValue).toLong
    } else {
      val offset = upstreamDepth * Tier
      if (base < Long.MinValue + offset) Long.MinValue else base - offset
    }
  }

  def depth(context: TaskContext): Int = {
    val raw = context.getLocalProperty(UpstreamDepth)
    if (raw == null) 0 else raw.toInt
  }

  def registerProducer(context: TaskContext, upstreamDepth: Int): Unit = {
    nativeSetter.foreach { setter =>
      val id = context.taskAttemptId()
      setter.invoke(null, Long.box(id), Long.box(adjust(TaskPriority.getTaskPriority(id),
        upstreamDepth)))
    }
  }

  def get(context: TaskContext): Long = {
    val base = TaskPriority.getTaskPriority(context.taskAttemptId())
    val hops = depth(context)
    if (hops == 0 || nativeSetter.isDefined) base else adjust(base, hops)
  }
}
