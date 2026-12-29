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

import java.io.ObjectInputStream

import scala.reflect.ClassTag

import com.nvidia.spark.rapids.StreamingStageGroupAdmission
import com.nvidia.spark.rapids.shuffle.RapidsUcxOutputQueueManager

import org.apache.spark.{Aggregator, Partition, Partitioner, PipelinedShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.{MapPartitionsRDD, RDD}
import org.apache.spark.serializer.Serializer
import org.apache.spark.shuffle.ShuffleWriteProcessor
import org.apache.spark.sql.execution.datasources.FilePartition
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.DataType

private[spark] object StreamingStageGroup {
  val Enabled = "spark.cudf.sql.streamingStageGroup.enabled"

  def enabled(conf: SQLConf): Boolean = conf.getConfString(Enabled, "false").toBoolean
}

private[spark] case class StreamingStageGroup(
    keys: Set[Int], upstreamDepth: Int, hostBytesPerExchange: Long, leafBatchBytes: Long,
    localReaders: Int = 1, exchangeReuse: Boolean = false,
    capacity: Int = 1, readerWaves: Boolean = false,
    buildReuseKeys: Set[Int] = Set.empty) {
  val stageCount: Int = keys.size + 1

  // Local scans already have UCX credit backpressure. Only remote reads need
  // a startup reservation.
  def remoteScanBytes(split: Partition): Long = split match {
    case files: FilePartition if leafBatchBytes > 0 =>
      files.files.foldLeft(0L) { (bytes, file) =>
        val scheme = file.pathUri.getScheme
        if (scheme == null || "file".equalsIgnoreCase(scheme)) {
          bytes
        } else {
          bytes + math.min(file.length, leafBatchBytes - bytes)
        }
      }
    case _ => 0L
  }
}

// ShuffleMapTask constructs its input iterator *before* calling getWriter. Install the
// producer tier before that iterator can start a scan, build a join or acquire the GPU.
private[shims] final class StreamingStageGroupRDD[T: ClassTag](parent: RDD[T])
    extends MapPartitionsRDD[T, T](parent, (_, _, it) => it, preservesPartitioning = true) {
  var group: Option[(StreamingStageGroup, Int, Int)] = None

  override def compute(split: Partition, context: TaskContext): Iterator[T] = {
    group.foreach { case (g, shuffleId, partitions) =>
      StreamingStageGroupAdmission.register(context, g.keys, g.capacity)
      val scanBytes = g.remoteScanBytes(split)
      if (scanBytes > 0) {
        val queue = RapidsUcxOutputQueueManager.getOrCreate(shuffleId, partitions)
        StreamingStageGroupAdmission.admitLeaf(queue, context, scanBytes, g.hostBytesPerExchange)
      }
    }
    super.compute(split, context)
  }
}

class GpuPipelinedShuffleDependency[K: ClassTag, V: ClassTag, C: ClassTag](
    rdd: RDD[_ <: Product2[K, V]],
    partitioner: Partitioner,
    val sparkTypes: Array[DataType],
    serializer: Serializer = SparkEnv.get.serializer,
    keyOrdering: Option[Ordering[K]] = None,
    aggregator: Option[Aggregator[K, V, C]] = None,
    mapSideCombine: Boolean = false,
    shuffleWriterProcessor: ShuffleWriteProcessor = new ShuffleWriteProcessor,
    val metrics: Map[String, SQLMetric] = Map.empty)
  extends PipelinedShuffleDependency[K, V, C](
    rdd,
    partitioner,
    serializer,
    keyOrdering,
    aggregator,
    mapSideCombine,
    shuffleWriterProcessor) {

  override def toString: String = "GPU Pipelined Shuffle Dependency"

  private[spark] var streamingStageGroup: Option[StreamingStageGroup] = None

  private[shims] def readerCount: Int = readerRouteMultiplicity + replayReaderRouteCount

  private[shims] def shared: Boolean =
    streamingStageGroup.exists(_.exchangeReuse) && readerCount > 1

  private[shims] def localFanout: Boolean = readerRouteMultiplicity > 1 &&
    replayReaderRouteCount == 0 && streamingStageGroup.exists(_.localReaders == readerCount)

  private[shims] def singleDestination: Boolean = readerCount == 1 || localFanout

  // Reserve disjoint halves for the producer tee and the local fanout. A reader
  // can move to another executor between jobs, so neither can replace the other.
  private[shims] def queueBudget: Long = streamingStageGroup.fold(Long.MaxValue) { group =>
    if (shared) group.hostBytesPerExchange / 2 else group.hostBytesPerExchange
  }

  private[spark] def setStreamingStageGroup(group: StreamingStageGroup): Unit = {
    // An exchange may have been annotated before the session disabled groups.
    super.rdd match {
      case input: StreamingStageGroupRDD[_] =>
        streamingStageGroup = Some(group)
        input.group = Some((group, shuffleId, partitioner.numPartitions))
      case _ =>
    }
  }

  // Both reader and writer task binaries carry the dependency. Do not use the job's
  // run epoch as a membership flag: it also reaches unrelated blocking stages.
  private def readObject(in: ObjectInputStream): Unit = {
    in.defaultReadObject()
    streamingStageGroup.foreach { g =>
      Option(TaskContext.get()).foreach { tc =>
        StreamingStageGroupAdmission.register(tc, g.keys, g.capacity)
      }
    }
  }
}
