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

import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuMetric, RapidsConf}

import org.apache.spark.{Partitioner, PipelinedShuffleDependency, ShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.serializer.{Serializer, SerializerInstance}
import org.apache.spark.shuffle.{RapidsPipelinedShuffleManagerBase, ShuffleReader, ShuffleReadMetricsReporter, ShuffleWriteProcessor}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPipelinedShuffleManagerLike}
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

object PipelinedShuffleShims {
  def supportsUcxPipelinedAutoConfig: Boolean = true

  def initPipelinedShuffleManagerIfNeeded(): Unit = {
    Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).foreach {
      case r: RapidsPipelinedShuffleManagerLike => r.initialize
      case _ =>
    }
  }

  def isPipelinedShuffleManagerReady(): Boolean = {
    Option(SparkEnv.get).exists(e =>
      e.pipelinedShuffleManager != null &&
        e.blockManager != null &&
        e.blockManager.blockManagerId != null)
  }

  private lazy val isJucxClassPresent: Boolean = {
    try {
      com.nvidia.spark.rapids.ShimReflectionUtils.loadClass("org.openucx.jucx.ucp.UcpContext")
      true
    } catch {
      case _: Throwable => false
    }
  }

  def isUcxPipelinedShuffleAvailable(conf: RapidsConf): Boolean = {
    val sparkEnv = SparkEnv.get
    if (sparkEnv == null) {
      false
    } else {
      val mgr = sparkEnv.pipelinedShuffleManager
      val isRapidsPipelined =
        (mgr != null && mgr.isInstanceOf[RapidsPipelinedShuffleManagerLike]) ||
          GpuShuffleEnv.isRapidsPipelinedShuffleConfigured(sparkEnv.conf)
      val modeSupported = conf.isUCXShuffleManagerMode ||
        (conf.isMultiThreadedShuffleManagerMode && isJucxClassPresent)
      isRapidsPipelined &&
        conf.shuffleManagerEnabled &&
        modeSupported &&
        !GpuShuffleEnv.isExternalShuffleEnabled &&
        !GpuShuffleEnv.isSparkAuthenticateEnabled &&
        conf.isSqlExecuteOnGPU
    }
  }

  def isPipelinedShuffleDependency(dep: ShuffleDependency[_, _, _]): Boolean =
    dep.isInstanceOf[PipelinedShuffleDependency[_, _, _]]

  def pipelinedShuffleRequiresDetachedRecords: Boolean =
    Option(SparkEnv.get).exists { env =>
      env.pipelinedShuffleManager != null &&
        env.pipelinedShuffleManager.requiresDetachedRecords
    }

  def getShuffleReader[K, C](
      dependency: ShuffleDependency[_, _, _],
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter,
      useFullMapRange: Boolean): ShuffleReader[K, C] = {
    val manager = SparkEnv.get.shuffleManagerFor(dependency)
    if (useFullMapRange) {
      manager.getReader(
        dependency.shuffleHandle,
        startPartition,
        endPartition,
        context,
        metrics)
    } else {
      manager.getReader(
        dependency.shuffleHandle,
        startMapIndex,
        endMapIndex,
        startPartition,
        endPartition,
        context,
        metrics)
    }
  }

  def createPipelinedShuffleDependency(
      rdd: RDD[_ <: Product2[Int, ColumnarBatch]],
      partitioner: Partitioner,
      sparkTypes: Array[DataType],
      serializer: Serializer,
      shuffleWriterProcessor: ShuffleWriteProcessor,
      metrics: Map[String, SQLMetric],
      multiplicity: Int,
      replayCount: Int): ShuffleDependency[Int, ColumnarBatch, ColumnarBatch] = {
    val dep = new GpuPipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
      rdd,
      partitioner,
      sparkTypes,
      serializer,
      shuffleWriterProcessor = shuffleWriterProcessor,
      metrics = metrics)
    dep.setReaderRouteMultiplicity(multiplicity)
    if (replayCount > 0) {
      dep.addReplayLeases(replayCount)
    }
    dep
  }

  def markPipelinedDependenciesReplayable(rdd: RDD[_]): Boolean = {
    val supportsReplay = Option(SparkEnv.get).exists { env =>
      env.pipelinedShuffleManager != null &&
        env.pipelinedShuffleManager.supportsSequentialReplay
    }
    if (!supportsReplay) {
      false
    } else {
      val visited = mutable.HashSet.empty[RDD[_]]
      val pending = mutable.ArrayDeque[RDD[_]](rdd)
      var found = false
      while (pending.nonEmpty) {
        val current = pending.removeHead()
        if (visited.add(current)) {
          current.dependencies.foreach {
            case dep: PipelinedShuffleDependency[_, _, _] =>
              dep.markReplayLeaseAvailable()
              Option(SparkEnv.get).map(_.pipelinedShuffleManager).foreach {
                case r: RapidsPipelinedShuffleManagerBase =>
                  RapidsPipelinedShuffleInternalManager.notifyReplayLeases(
                    r, dep.shuffleId, dep.replayReaderRouteCount)
                case _ =>
              }
              found = true
            case _: ShuffleDependency[_, _, _] =>
              // Regular ShuffleDependency materializes durable map outputs on first run;
              // subsequent jobs read those map outputs without re-running upstream stages.
            case dep =>
              pending.append(dep.rdd)
          }
        }
      }
      found
    }
  }

  def newColumnarBatchSerializerInstance(
      metrics: Map[String, GpuMetric],
      dataTypes: Array[DataType],
      useKudo: Boolean,
      needsKudoGPUSlicing: Boolean,
      kudoMeasureBufferCopy: Boolean): SerializerInstance = {
    if (needsKudoGPUSlicing) {
      new KudoGpuStreamingSerializerInstance(metrics, dataTypes)
    } else if (useKudo) {
      new KudoHostStreamingSerializerInstance(metrics, dataTypes, kudoMeasureBufferCopy)
    } else {
      new JCudfStreamingSerializerInstance(metrics)
    }
  }
}
