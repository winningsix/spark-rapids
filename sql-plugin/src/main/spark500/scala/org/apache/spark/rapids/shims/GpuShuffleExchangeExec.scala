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

package org.apache.spark.rapids.shims

import com.nvidia.spark.rapids.GpuPartitioning

import org.apache.spark.SparkEnv
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.plans.logical.Statistics
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{ShufflePartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.exchange.{ShuffleExchangeLike, ShuffleOrigin}
import org.apache.spark.sql.rapids.execution.{GpuShuffleExchangeExecBaseWithMetrics, ShuffledBatchRDD}

case class GpuShuffleExchangeExec(
    gpuOutputPartitioning: GpuPartitioning,
    child: SparkPlan,
    shuffleOrigin: ShuffleOrigin,
    advisoryPartitionSize: Option[Long] = None,
    pipelined: Boolean = false)(
    cpuOutputPartitioning: Partitioning)
    extends GpuShuffleExchangeExecBaseWithMetrics(gpuOutputPartitioning, child)
        with ShuffleExchangeLike {

  @transient private var pipelinedReaderRouteMultiplicity: Int = 1
  @transient private var pipelinedExchangeReuseKey: Int = id
  @transient private var pipelinedSequentialReplayCount: Int = 0
  @transient @volatile private var allocatedShuffleId: Option[Int] = None

  override def isPipelinedShuffle: Boolean = pipelined

  override protected def pipelinedMultiplicity: Int = pipelinedReaderRouteMultiplicity

  override protected def pipelinedReplayCount: Int = pipelinedSequentialReplayCount

  override protected def recordAllocatedShuffleId(idValue: Int): Unit = {
    allocatedShuffleId = Some(idValue)
  }

  private[spark] def initializedShuffleId: Option[Int] = allocatedShuffleId

  private[spark] def pipelinedReuseKey: Int = pipelinedExchangeReuseKey

  private[spark] def setPipelinedReuseKey(key: Int): Unit = {
    pipelinedExchangeReuseKey = key
  }

  private[spark] def setPipelinedReaderRouteMultiplicity(multiplicity: Int): Unit = {
    require(multiplicity > 0, s"Reader route multiplicity must be positive: $multiplicity")
    pipelinedReaderRouteMultiplicity = multiplicity
  }

  private[spark] def setPipelinedSequentialReplays(count: Int): Unit = {
    require(count >= 0, s"Sequential replay count must be non-negative: $count")
    pipelinedSequentialReplayCount = count
  }

  private[spark] def copyPipelinedStateFrom(other: GpuShuffleExchangeExec): Unit = {
    pipelinedReaderRouteMultiplicity = other.pipelinedReaderRouteMultiplicity
    pipelinedExchangeReuseKey = other.pipelinedExchangeReuseKey
    pipelinedSequentialReplayCount = other.pipelinedSequentialReplayCount
  }

  private[spark] def withPipelinedShuffle: GpuShuffleExchangeExec = {
    val marked = copy(pipelined = true)(cpuOutputPartitioning)
    marked.copyTagsFrom(this)
    marked.copyPipelinedStateFrom(this)
    marked
  }

  override protected def doCanonicalize(): SparkPlan = {
    val canonical = super.doCanonicalize().asInstanceOf[GpuShuffleExchangeExec]
    val isRapidsUcxPipelined = Option(SparkEnv.get).exists { env =>
      env.pipelinedShuffleManager != null &&
        env.pipelinedShuffleManager.isInstanceOf[
          org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike]
    }
    val supportsReplay = Option(SparkEnv.get).exists { env =>
      env.pipelinedShuffleManager != null &&
        env.pipelinedShuffleManager.supportsSequentialReplay
    }
    if (!isRapidsUcxPipelined && supportsReplay && canonical.pipelined) {
      canonical.copy(pipelined = false)(canonical.outputPartitioning)
    } else {
      canonical
    }
  }

  override def stringArgs: Iterator[Any] = {
    val baseArgs = Iterator(gpuOutputPartitioning, shuffleOrigin, advisoryPartitionSize)
    val pipelinedArg = if (pipelined) Iterator("isPipelined=true") else Iterator.empty
    baseArgs ++ pipelinedArg ++ Iterator(s"[plan_id=$id]")
  }

  override def withNewChildInternal(newChild: SparkPlan): GpuShuffleExchangeExec = {
    val copied = copy(child = newChild)(cpuOutputPartitioning)
    copied.copyPipelinedStateFrom(this)
    copied
  }

  def shuffleId: Int = shuffleDependencyColumnar.shuffleId

  override def otherCopyArgs: Seq[AnyRef] = cpuOutputPartitioning :: Nil

  override val outputPartitioning: Partitioning = cpuOutputPartitioning

  override def numMappers: Int = shuffleDependencyColumnar.rdd.getNumPartitions

  override def numPartitions: Int = shuffleDependencyColumnar.partitioner.numPartitions

  override def getShuffleRDD(partitionSpecs: Array[ShufflePartitionSpec]): RDD[_] = {
    new ShuffledBatchRDD(shuffleDependencyColumnar, metrics ++ readMetrics, partitionSpecs)
  }

  override def runtimeStatistics: Statistics = {
    Statistics(
      sizeInBytes = metrics("dataSize").value,
      rowCount = Some(metrics("numOutputRows").value)
    )
  }
}
