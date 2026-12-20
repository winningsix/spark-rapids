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
import scala.jdk.CollectionConverters._
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.{Arm, GpuMetric, RapidsConf}
import org.apache.hadoop.fs.Path
import org.apache.parquet.column.statistics.LongStatistics
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

import org.apache.spark.{Partitioner, PipelinedShuffleDependency, ShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.serializer.{Serializer, SerializerInstance}
import org.apache.spark.shuffle.{RapidsPipelinedShuffleManagerBase, ShuffleReader, ShuffleReadMetricsReporter, ShuffleWriteProcessor}
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, EqualTo, EvalMode, Expression, Literal, Multiply, UnscaledValue, Upper}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Complete, Count, Max, Min, Sum}
import org.apache.spark.sql.catalyst.planning.PhysicalAggregation
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint, LogicalPlan, Project}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, InMemoryFileIndex, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPipelinedShuffleManagerLike}
import org.apache.spark.sql.types.{DataType, DoubleType, LongType, StringType}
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

  // Spark splits a Parquet scan only between row groups. Disjoint closed
  // intervals for a non-null key therefore imply partition-local groups.
  // Do not cache this proof by path or use sampled catalog statistics.
  private def separateRanges(fs: HadoopFsRelation, key: Attribute): Boolean = {
    val files = fs.location.inputFiles
    val maxFooters = 128
    if (files.isEmpty || files.length > maxFooters || !files.forall(_.startsWith("file:")) ||
        files.distinct.length != files.length ||
        fs.sparkSession.sessionState.conf.parquetFieldIdReadEnabled ||
        fs.dataSchema.fields.count(_.name.equalsIgnoreCase(key.name)) != 1 ||
        !fs.dataSchema.fields.exists(f => f.name == key.name && f.dataType == LongType)) {
      false
    } else {
      val intervals = new java.util.concurrent.ConcurrentLinkedQueue[(Long, Long)]()
      val conf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
      try {
        val complete = java.util.Arrays.stream(files).parallel().allMatch { file =>
          val input = HadoopInputFile.fromPath(new Path(file), conf)
          Arm.withResource(ParquetFileReader.open(input)) { reader =>
            val footer = reader.getFooter
            val schema = footer.getFileMetaData.getSchema
            val field = schema.getType(schema.getFieldIndex(key.name)).asPrimitiveType()
            schema.getFields.asScala.count(_.getName.equalsIgnoreCase(key.name)) == 1 &&
              field.getLogicalTypeAnnotation == null &&
              field.getPrimitiveTypeName == PrimitiveTypeName.INT64 &&
              footer.getBlocks.asScala.forall { block =>
                block.getColumns.asScala.find(_.getPath.toArray.sameElements(Array(key.name)))
                  .exists { column =>
                    column.getStatistics match {
                      case stats: LongStatistics if stats.hasNonNullValue &&
                          stats.isNumNullsSet && stats.getNumNulls == 0 &&
                          column.getValueCount == block.getRowCount =>
                        intervals.add((stats.getMin, stats.getMax))
                      case _ => false
                    }
                  }
              }
          }
        }
        complete && intervals.size > 1 && intervals.asScala.toSeq.sortBy(_._1)
          .sliding(2).forall { pair =>
            val (lo, hi) = pair.head
            val (nextLo, nextHi) = pair.last
            lo <= hi && hi < nextLo && nextLo <= nextHi
          }
      } catch {
        case NonFatal(_) => false
      }
    }
  }

  def localGroups(plan: LogicalPlan, conf: RapidsConf,
      prepare: LogicalPlan => SparkPlan): Option[SparkPlan] = {
    def source(node: LogicalPlan, key: Attribute): Option[HadoopFsRelation] = node match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) &&
          cols.exists(_.semanticEquals(key)) => source(child, key)
      case Filter(_, child) => source(child, key)
      case lr: LogicalRelation if lr.output.exists(a =>
          a.semanticEquals(key) && a.name == key.name) => lr.relation match {
        case fs: HadoopFsRelation if fs.location.isInstanceOf[InMemoryFileIndex] &&
            fs.fileFormat.getClass == classOf[ParquetFileFormat] &&
            fs.partitionSchema.isEmpty => Some(fs)
        case _ => None
      }
      case _ => None
    }
    plan match {
      case PhysicalAggregation(Seq(key: Attribute), functions, output, child)
          if key.dataType == LongType && !plan.isStreaming && plan.deterministic &&
            plan.conf.adaptiveExecutionEnabled && plan.conf.pipelinedShuffleFullPlanAQEEnabled &&
            functions.nonEmpty && functions.forall {
              case AggregateExpression(_: Min | _: Max | _: Count, Complete, false, None, _) =>
                true
              case AggregateExpression(sum: Sum, Complete, false, None, _) =>
                sum.dataType == LongType || sum.dataType == DoubleType
              case _ => false
            } && isUcxPipelinedShuffleAvailable(conf) &&
            Aggregate.supportsHashAggregate(
              functions.flatMap(_.aggregateFunction.aggBufferAttributes), Seq(key)) &&
            source(child, key).exists(separateRanges(_, key)) =>
        // Complete merges all batches within the task. Leave child distribution
        // unspecified: downstream joins must still request their own partitioning.
        Some(HashAggregateExec(None, false, None, Seq(key), functions,
          functions.map(_.resultAttribute), 0, output, prepare(child)))
      case _ => None
    }
  }

  // Compress an entire narrow lookup tuple, not just its join keys: different
  // payloads must still produce separate groups. Planning after DecimalAggregates
  // lets us restrict the transformation to Spark's wrapping Long accumulator.
  def compressSumJoin(plan: LogicalPlan, conf: RapidsConf): Option[LogicalPlan] = {
    def scan(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scan(child)
      case Filter(cond, child) if cond.deterministic => scan(child)
      case _: LogicalRelation => true
      case _ => false
    }

    def key(e: Expression): Boolean = e match {
      case _: Attribute | Upper(_: Attribute) => true
      case _ => false
    }

    def equality(e: Expression, dim: LogicalPlan): Boolean = e match {
      case EqualTo(a, b) if key(a) && key(b) =>
        a.references.subsetOf(dim.outputSet) != b.references.subsetOf(dim.outputSet)
      case _ => false
    }

    def lookup(agg: Aggregate, dim: LogicalPlan, x: Expression, y: Expression): Boolean = {
      val keys = (x.references ++ y.references).intersect(dim.outputSet)
      val payload = dim.outputSet -- keys
      // Only target binary string tuples with two lookup keys and one grouping
      // column. Group by the raw keys even when the join compares upper-case values.
      keys.size == 2 && payload.size == 1 && dim.output.size == dim.outputSet.size &&
        dim.output.forall(_.dataType == StringType) && equality(x, dim) && equality(y, dim) &&
        agg.groupingExpressions.exists(_.references == payload) && scan(dim)
    }

    plan match {
      case agg: Aggregate if agg.groupingExpressions.forall(_.isInstanceOf[Attribute]) =>
        agg.child match {
          case p @ Project(cols, j @ Join(left, dim, Inner, Some(And(x, y)), JoinHint.NONE))
              if cols.forall(_.isInstanceOf[Attribute]) && !plan.isStreaming &&
                plan.conf.adaptiveExecutionEnabled && isUcxPipelinedShuffleAvailable(conf) &&
                lookup(agg, dim, x, y) =>
            agg.aggregateExpressions.flatMap(_.collect { case a: AggregateExpression => a }) match {
              case Seq(a @ AggregateExpression(s @ Sum(u @ UnscaledValue(v: Attribute), ctx),
                  Complete, false, None, _)) if ctx.evalMode == EvalMode.LEGACY &&
                    left.outputSet.contains(v) =>
                // Long multiplication and repeated addition agree modulo 2^64.
                // Leave MakeDecimal, the final overflow check and all-null sums intact.
                val count = Alias(Count(Seq(Literal(1))).toAggregateExpression(), "_copies")()
                val compressed = Aggregate(dim.output, dim.output :+ count, dim)
                val child = p.copy(projectList = cols :+ count.toAttribute,
                  child = j.copy(right = compressed))
                val weighted = a.copy(aggregateFunction =
                  s.copy(child = Multiply(u, count.toAttribute, ctx)))
                val result = agg.copy(child = child).transformExpressionsDown {
                  case e: AggregateExpression if e == a => weighted
                }
                Some(result)
              case _ => None
            }
          case _ => None
        }
      case _ => None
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
    val input: RDD[_ <: Product2[Int, ColumnarBatch]] =
      if (SparkEnv.get.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]) {
        new StreamingStageGroupRDD[Product2[Int, ColumnarBatch]](
          rdd.asInstanceOf[RDD[Product2[Int, ColumnarBatch]]])
      } else {
        rdd
      }
    val dep = new GpuPipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
      input,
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
