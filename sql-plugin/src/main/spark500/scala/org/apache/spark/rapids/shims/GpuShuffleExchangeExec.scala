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

import scala.concurrent.Future

import com.nvidia.spark.rapids.GpuPartitioning

import org.apache.spark.{MapOutputStatistics, ShuffleDependency, SparkEnv}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.plans.logical.Statistics
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{ShufflePartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.exchange.{ShuffleExchangeLike, ShuffleOrigin, StreamingReplayOwner, StreamingStageGroupRecovery}
import org.apache.spark.sql.rapids.execution.{GpuShuffleExchangeExecBaseWithMetrics, ShuffledBatchRDD}
import org.apache.spark.sql.rapids.shims.{GpuPipelinedShuffleDependency, RapidsPipelinedShuffleInternalManager, StreamingStageGroup}
import org.apache.spark.sql.vectorized.ColumnarBatch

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

  @transient private[spark] var replayOwner: Option[StreamingReplayOwner] = None

  override protected def pipelinedReplayCount: Int =
    pipelinedSequentialReplayCount + replayOwner.size

  @transient private[spark] var streamingStageGroup: Option[StreamingStageGroup] = None
  @transient @volatile private var replacement: Option[GpuShuffleExchangeExec] = None

  override protected def submitMapStage(): Future[MapOutputStatistics] = {
    if (StreamingStageGroupRecovery.containsGroup(child)) {
      StreamingStageGroupRecovery.submit(this, recovered => replacement = Some(recovered))
    } else {
      super.submitMapStage()
    }
  }

  override def shuffleDependencyColumnar: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch] =
    replacement match {
      case Some(recovered) => recovered.shuffleDependencyColumnar
      case None => sharedDependency
    }

  @transient private lazy val sharedDependency:
      ShuffleDependency[Int, ColumnarBatch, ColumnarBatch] = {
    val producer = replayOwner.filter(_ => pipelined)
      .map(_.resolve(this))
      .filter(p => (p ne this) || streamingStageGroup.isDefined)
      .getOrElse(this)
    if (producer eq this) {
      super.shuffleDependencyColumnar
    } else {
      val dep = producer.shuffleDependencyColumnar
      allocatedShuffleId = Some(dep.shuffleId)
      dep
    }
  }

  override protected def recordAllocatedShuffle(dependency: ShuffleDependency[_, _, _]): Unit = {
    // Recovery must use the membership accepted at allocation, not a stale plan annotation.
    streamingStageGroup = dependency match {
      case d: GpuPipelinedShuffleDependency[_, _, _] =>
        streamingStageGroup.foreach { g =>
          d.setStreamingStageGroup(g)
          RapidsPipelinedShuffleInternalManager.bindShuffleReuseKey(
            dependency.shuffleId, pipelinedReuseKey, g.buildReuseKeys)
        }
        d.streamingStageGroup
      case _ => None
    }
    allocatedShuffleId = Some(dependency.shuffleId)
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
    streamingStageGroup = other.streamingStageGroup
    replayOwner = other.replayOwner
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
    replacement.map(_.runtimeStatistics).getOrElse(Statistics(
      sizeInBytes = metrics("dataSize").value,
      rowCount = Some(metrics("numOutputRows").value)
    ))
  }
}
