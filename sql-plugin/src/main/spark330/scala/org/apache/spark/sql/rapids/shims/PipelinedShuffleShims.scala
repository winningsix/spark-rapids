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
{"spark":["330","350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import com.nvidia.spark.rapids.{GpuColumnarBatchSerializerInstance, GpuMetric, KudoGpuSerializerInstance, KudoSerializerInstance, RapidsConf, SparkPlanMeta}

import org.apache.spark.{Partition, Partitioner, ShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.serializer.{Serializer, SerializerInstance}
import org.apache.spark.shuffle.{ShuffleReader, ShuffleReadMetricsReporter, ShuffleWriteProcessor}
import org.apache.spark.sql.catalyst.plans.logical.LogicalPlan
import org.apache.spark.sql.execution.{ShufflePartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLShuffleReadMetricsReporter}
import org.apache.spark.sql.rapids.ShuffleManagerShims
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

trait PipelinedShuffleRddMixin {
  protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec]
}

object PipelinedShuffleShims {
  def tagPipelinedShuffleForGpu(
      meta: SparkPlanMeta[ShuffleExchangeExec], shuffle: ShuffleExchangeExec): Unit = {}
  def isPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean = false

  def preferredLocations(
      partition: Partition,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch]): Seq[String] = Nil

  def getReaderAndPartSize(
      split: Partition, context: TaskContext,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      sqlMetricsReporter: SQLShuffleReadMetricsReporter): (ShuffleReader[Nothing, Nothing], Long) =
    throw new UnsupportedOperationException("Pipelined shuffle requires Spark 5.0+")

  def wrapReaderBatchIterator(
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      context: TaskContext, iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = iter

  def supportsUcxPipelinedAutoConfig: Boolean = false

  def initPipelinedShuffleManagerIfNeeded(): Unit = {}

  def stopPipelinedShuffleManagerIfNeeded(): Unit = {}

  def isPipelinedShuffleManagerReady(): Boolean = true

  def isUcxPipelinedShuffleAvailable(conf: RapidsConf): Boolean = false

  def compressSumJoin(plan: LogicalPlan, conf: RapidsConf): Option[LogicalPlan] = None

  def localGroups(plan: LogicalPlan, conf: RapidsConf,
      prepare: LogicalPlan => SparkPlan): Option[SparkPlan] = None

  def isPipelinedShuffleDependency(dep: ShuffleDependency[_, _, _]): Boolean = false

  def pipelinedShuffleRequiresDetachedRecords: Boolean = false

  def requiresDetachedRecords(dependency: ShuffleDependency[_, _, _]): Boolean = false

  def liveReducePartitions(numPartitions: Int): Option[Array[Boolean]] = None

  @scala.annotation.nowarn("cat=deprecation&origin=org.apache.spark.SparkEnv.shuffleManager")
  def getShuffleReader[K, C](
      dependency: ShuffleDependency[_, _, _],
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter,
      useFullMapRange: Boolean): ShuffleReader[K, C] = {
    val manager = SparkEnv.get.shuffleManager
    if (useFullMapRange) {
      manager.getReader(
        dependency.shuffleHandle,
        startPartition,
        endPartition,
        context,
        metrics)
    } else {
      ShuffleManagerShims.getReader(
        manager,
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
    throw new UnsupportedOperationException(
      "Pipelined shuffle is not supported on this Spark version")
  }

  def markPipelinedDependenciesReplayable(rdd: RDD[_]): Boolean = false

  def multiplexedWriteTaskCount(plan: SparkPlan): Option[Int] = None

  def tryExecuteMultiplexedColumnarWrite(
      writePlan: SparkPlan,
      child: SparkPlan,
      description: org.apache.spark.sql.rapids.GpuWriteJobDescription,
      committer: org.apache.spark.internal.io.FileCommitProtocol,
      baseOutputDebugPath: Option[String],
      excludeMetrics: Seq[GpuMetric])
      : Option[RDD[org.apache.spark.sql.connector.write.WriterCommitMessage]] =
    None

  def newColumnarBatchSerializerInstance(
      metrics: Map[String, GpuMetric],
      dataTypes: Array[DataType],
      useKudo: Boolean,
      needsKudoGPUSlicing: Boolean,
      kudoMeasureBufferCopy: Boolean): SerializerInstance = {
    if (needsKudoGPUSlicing) {
      new KudoGpuSerializerInstance(metrics, dataTypes)
    } else if (useKudo) {
      new KudoSerializerInstance(metrics, dataTypes, kudoMeasureBufferCopy)
    } else {
      new GpuColumnarBatchSerializerInstance(metrics)
    }
  }
}
