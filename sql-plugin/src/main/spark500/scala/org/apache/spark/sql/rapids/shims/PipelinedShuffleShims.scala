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

import com.google.common.util.concurrent.Uninterruptibles
import com.nvidia.spark.rapids.{Arm, CoalesceReadOption, GpuMetric, GpuSemaphore, RapidsConf, SparkPlanMeta, TaskRegistryTracker}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.apache.hadoop.fs.{EtagSource, FileStatus}
import org.apache.parquet.column.statistics.LongStatistics
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

import org.apache.spark.{Partition, Partitioner, PipelinedShuffleDependency, ShuffleDependency, SparkContext, SparkEnv, TaskContext}
import org.apache.spark.rdd.{RDD, ShuffleReducePartitionMapping}
import org.apache.spark.serializer.{Serializer, SerializerInstance}
import org.apache.spark.shuffle.{PipelinedShuffleManager, RapidsPipelinedShuffleManagerBase, ShuffleReader, ShuffleReadMetricsReporter, ShuffleWriteProcessor}
import org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, CaseWhen, Cast, EqualTo, EvalMode, Expression, Literal, Multiply, UnscaledValue, Upper}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Complete, Count, Max, Min, Sum}
import org.apache.spark.sql.catalyst.planning.PhysicalAggregation
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, HintInfo, Join, JoinHint, LogicalPlan, NO_BROADCAST_HASH, Project, Window}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, RangePartitioning}
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, PartialMapperPartitionSpec, PartialReducerPartitionSpec, ShufflePartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{BroadcastQueryStageExec, LogicalQueryStage, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, InMemoryFileIndex, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLShuffleReadMetricsReporter}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPipelinedShuffleManagerLike}
import org.apache.spark.sql.rapids.execution.{ShuffledBatchRDDPartition, TrampolineUtil}
import org.apache.spark.sql.types.{ByteType, DataType, DecimalType, DoubleType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.BlockManagerId
import org.apache.spark.util.{ThreadUtils, Utils}

trait PipelinedShuffleRddMixin extends ShuffleReducePartitionMapping {
  protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec]

  override def reducePartitionIndex(partitionIndex: Int): Option[Int] =
    pipelinedPartitionSpecs.lift(partitionIndex).flatMap(PipelinedShuffleShims.reducer)
}

object PipelinedShuffleShims {
  def tagPipelinedShuffleForGpu(
      meta: SparkPlanMeta[ShuffleExchangeExec], shuffle: ShuffleExchangeExec): Unit = {
    if (shuffle.pipelined) {
      val supportedManager = Option(SparkEnv.get).exists { env =>
        val mgr = env.pipelinedShuffleManager
        mgr.isInstanceOf[PipelinedChannelShuffleManager] ||
          mgr.isInstanceOf[org.apache.spark.shuffle.streaming.StreamingShuffleManager]
      }
      if (!supportedManager && !isUcxPipelinedShuffleAvailable(meta.conf)) {
        meta.willNotWorkOnGpu(shuffle.outputPartitioning match {
          case _: RangePartitioning => "pipelined range shuffle is not supported on GPU"
          case _ => "pipelined shuffle SQL exchange is not yet enabled on GPU"
        })
      }
    }
  }

  def isPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean =
    dependency.isInstanceOf[PipelinedShuffleDependency[_, _, _]]

  private def isRapidsPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean =
    Option(SparkEnv.get).exists(env =>
      dependency != null && env.shuffleManagerFor(dependency)
        .isInstanceOf[RapidsPipelinedShuffleManagerLike])

  def preferredLocations(
      partition: Partition,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch]): Seq[String] = {
    if (!isRapidsPipelinedDependency(dependency)) {
      Nil
    } else {
      val env = SparkEnv.get
      val execs = if (env != null && env.blockManager != null && env.blockManager.master != null) {
        env.blockManager.master.getMemoryStatus.keysIterator
          .filterNot(_.isDriver)
          .toArray
          .sortBy(_.executorId)
      } else {
        Array.empty[BlockManagerId]
      }
      if (execs.length > 1) {
        val target = execs(java.lang.Math.floorMod(partition.index, execs.length))
        Seq(s"executor_${target.host}_${target.executorId}")
      } else {
        Nil
      }
    }
  }

  private[shims] def reducer(spec: ShufflePartitionSpec): Option[Int] = spec match {
    case CoalescedPartitionSpec(start, end, _) if start >= 0 && end > start && end == start + 1 =>
      Some(start)
    case PartialReducerPartitionSpec(reducerIndex, _, _, _)
        if Option(SparkEnv.get).exists(
          _.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]) =>
      Some(reducerIndex)
    case _ => None
  }

  def getReaderAndPartSize(
      split: Partition, context: TaskContext,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      sqlMetricsReporter: SQLShuffleReadMetricsReporter):
      (ShuffleReader[Nothing, Nothing], Long) = {
    val spec = split.asInstanceOf[ShuffledBatchRDDPartition].spec
    if (isRapidsPipelinedDependency(dependency)) {
      val reader = spec match {
        case CoalescedPartitionSpec(startReducerIndex, endReducerIndex, _) =>
          getShuffleReader[Nothing, Nothing](dependency, 0, Int.MaxValue,
            startReducerIndex, endReducerIndex, context, sqlMetricsReporter, useFullMapRange = true)
        case PartialReducerPartitionSpec(reducerIndex, startMapIndex, endMapIndex, _) =>
          getShuffleReader[Nothing, Nothing](dependency, startMapIndex, endMapIndex,
            reducerIndex, reducerIndex + 1, context, sqlMetricsReporter, useFullMapRange = false)
        case s: PartialMapperPartitionSpec =>
          getShuffleReader[Nothing, Nothing](dependency, s.mapIndex, s.mapIndex + 1,
            s.startReducerIndex, s.endReducerIndex, context, sqlMetricsReporter,
            useFullMapRange = false)
        case s: CoalescedMapperPartitionSpec =>
          getShuffleReader[Nothing, Nothing](dependency, s.startMapIndex, s.endMapIndex,
            0, s.numReducers, context, sqlMetricsReporter, useFullMapRange = false)
        case other =>
          throw new UnsupportedOperationException(s"Unsupported shuffle partition spec: $other")
      }
      (reader, 0L)
    } else {
      // StreamingShuffleManager ignores map ranges. Accepting a split would duplicate rows.
      val start = reducer(spec).filter(_ < dependency.partitioner.numPartitions).getOrElse {
        throw new IllegalArgumentException(
          s"Pipelined shuffle ${dependency.shuffleId} requires one reducer and all maps, got $spec")
      }
      // A task waiting on a prefetch future can hold the only GPU permit needed by the writer.
      require(!CoalesceReadOption(SQLConf.get).useAsync,
        s"Pipelined shuffle requires ${RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key}=false")
      val reader = SparkEnv.get.shuffleManagerFor(dependency).getReader[Nothing, Nothing](
        dependency.shuffleHandle, start, start + 1, context, sqlMetricsReporter)
      // PARTITION_SIZE measures materialized map output bytes. Live streams have no such blocks.
      (reader, 0L)
    }
  }

  def wrapReaderBatchIterator(
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      context: TaskContext, iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] =
    if (isPipelinedDependency(dependency) && !isRapidsPipelinedDependency(dependency)) {
      new PipelinedBatches(context, iter)
    } else {
      iter
    }

  /**
   * Hand off one host batch at a time from a lazily started daemon reader thread so the Spark
   * task thread releases `GpuSemaphore` only when it actually has to wait for upstream data.
   */
  private[shims] class PipelinedBatches(context: TaskContext, input: Iterator[ColumnarBatch])
    extends Iterator[ColumnarBatch] with AutoCloseable {
    private val taskThread = Thread.currentThread()
    private var pendingBatch: ColumnarBatch = _
    @volatile private var finished = false
    private var failure: Throwable = _
    private var producer: Thread = _
    context.addTaskPreCompletionListener(_ => close())

    override def close(): Unit = {
      // Stop before Spark frees the reader's current frame, even if a read ate the interrupt.
      val p = synchronized {
        finish()
        val started = producer
        producer = null
        started
      }
      if (p != null && (p ne Thread.currentThread())) {
        p.interrupt()
        Uninterruptibles.joinUninterruptibly(p)
      }
      synchronized { withResource(pendingBatch)(_ => pendingBatch = null) }
    }

    private def finish(error: Throwable = null): Unit = synchronized {
      if (!finished) failure = error
      finished = true
      notifyAll()
    }

    private def produce(): Unit = try {
      // Spark creates deserializers (and their task cleanup hooks) lazily in hasNext.
      TrampolineUtil.setTaskContext(context)
      RmmSpark.poolThreadWorkingOnTask(context.taskAttemptId())
      try {
        while (!finished && input.hasNext) {
          val batch = input.next()
          synchronized {
            if (finished) {
              batch.close()
            } else {
              pendingBatch = batch
              notifyAll()
              while (pendingBatch != null && !finished) wait()
            }
          }
        }
      } finally RmmSpark.poolThreadFinishedForTask(context.taskAttemptId())
      finish()
    } catch {
      case t: Throwable =>
        finish(t)
        if (Utils.isFatalError(t)) throw t
    } finally TrampolineUtil.unsetTaskContext()

    override def hasNext: Boolean = synchronized {
      if (producer == null && !finished) {
        if (context.isCompleted() || context.isInterrupted()) {
          finish()
        } else {
          val p = new Thread(
            () => produce(), s"pipelined shuffle reader for task ${context.taskAttemptId()}")
          p.setDaemon(true)
          p.start()
          producer = p
        }
      }
      if (pendingBatch == null && !finished) {
        if ((Thread.currentThread() eq taskThread) && (TaskContext.get() eq context)) {
          GpuSemaphore.releaseIfNecessary(context)
        }
        TaskRegistryTracker.withRmmPoolWait {
          while (pendingBatch == null && !finished) wait()
        }
      }
      if (failure != null) throw failure
      pendingBatch != null
    }

    override def next(): ColumnarBatch = synchronized {
      if (!hasNext) throw new NoSuchElementException("End of pipelined shuffle")
      val batch = pendingBatch
      pendingBatch = null
      notifyAll()
      batch
    }
  }

  def supportsUcxPipelinedAutoConfig: Boolean = true

  def initPipelinedShuffleManagerIfNeeded(): Unit = {
    Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).foreach {
      case r: RapidsPipelinedShuffleManagerLike => r.initialize
      case _ =>
    }
  }

  def stopPipelinedShuffleManagerIfNeeded(): Unit = {
    Option(SparkEnv.get).map(_.pipelinedShuffleManager).foreach {
      case r: RapidsPipelinedShuffleManagerLike => r.stop()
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

  private case class RangeObjectId(path: String, length: Long, etag: String)
  private case class RangeSnapshot(files: Vector[RangeObjectId], keyName: String)
  private val separateRangeCache =
    new java.util.LinkedHashMap[RangeSnapshot, java.lang.Boolean](32, 0.75f, true) {
      override def removeEldestEntry(
          e: java.util.Map.Entry[RangeSnapshot, java.lang.Boolean]): Boolean = size() > 32
    }

  private[shims] def resolveSeparateRanges(files: Vector[FileStatus], keyName: String)
      (compute: => Boolean): Boolean = {
    val ids = files.collect {
      case f: EtagSource if f.getPath.toUri.getScheme == "s3a" &&
          Option(f.getEtag).exists(_.nonEmpty) =>
        RangeObjectId(f.getPath.toString, f.getLen, f.getEtag)
    }
    if (ids.isEmpty || ids.size != files.size || ids.size > 4096) {
      compute
    } else {
      val key = RangeSnapshot(ids, keyName)
      val cached = separateRangeCache.synchronized(separateRangeCache.get(key))
      if (cached != null) {
        cached.booleanValue()
      } else {
        val value = compute
        separateRangeCache.synchronized {
          separateRangeCache.put(key, java.lang.Boolean.valueOf(value))
        }
        value
      }
    }
  }

  // Spark splits a Parquet scan only between row groups. Disjoint closed
  // intervals for a non-null key therefore imply partition-local groups.
  // Cache on S3 only when every object carries a non-empty immutable ETag + length.
  private def separateRanges(fs: HadoopFsRelation, key: Attribute): Boolean = {
    val maxFooters = 4096
    if (fs.sparkSession.sessionState.conf.parquetFieldIdReadEnabled ||
        fs.dataSchema.fields.count(_.name.equalsIgnoreCase(key.name)) != 1 ||
        !fs.dataSchema.fields.exists(f => f.name == key.name && f.dataType == LongType)) {
      false
    } else try {
      val statuses = fs.location.listFiles(Nil, Nil).iterator.flatMap(_.files)
        .map(_.fileStatus).toVector
      val paths = statuses.map(_.getPath.toString)
      val supportedScheme = statuses.nonEmpty && statuses.forall { s =>
        val scheme = s.getPath.toUri.getScheme
        scheme == "file" || scheme == "s3a"
      }
      if (!supportedScheme || statuses.size > maxFooters || paths.distinct.size != paths.size) {
        false
      } else {
        resolveSeparateRanges(statuses, key.name) {
          val conf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
          conf.setClassLoader(
            Option(Thread.currentThread().getContextClassLoader).getOrElse(getClass.getClassLoader))
          val remote = statuses.forall(_.getPath.toUri.getScheme == "s3a")
          val threads = if (remote) 128 else 16
          def checkFile(status: FileStatus): Option[Seq[(Long, Long)]] = {
            val input = HadoopInputFile.fromStatus(status, conf)
            Arm.withResource(ParquetFileReader.open(input)) { reader =>
              val footer = reader.getFooter
              val schema = footer.getFileMetaData.getSchema
              val field = schema.getType(schema.getFieldIndex(key.name)).asPrimitiveType()
              if (schema.getFields.asScala.count(_.getName.equalsIgnoreCase(key.name)) != 1 ||
                  field.getLogicalTypeAnnotation != null ||
                  field.getPrimitiveTypeName != PrimitiveTypeName.INT64) {
                None
              } else {
                val blockRanges = footer.getBlocks.asScala.map { block =>
                  block.getColumns.asScala.find(_.getPath.toArray.sameElements(Array(key.name)))
                    .flatMap { column =>
                      column.getStatistics match {
                        case stats: LongStatistics if stats.hasNonNullValue &&
                            stats.isNumNullsSet && stats.getNumNulls == 0 &&
                            column.getValueCount == block.getRowCount =>
                          Some((stats.getMin, stats.getMax))
                        case _ => None
                      }
                    }
                }
                if (blockRanges.forall(_.isDefined)) Some(blockRanges.flatten.toSeq) else None
              }
            }
          }
          val fileResults = statuses.iterator.grouped(if (remote) 512 else 128).flatMap { batch =>
            if (batch.size == 1) batch.map(checkFile)
            else ThreadUtils.parmap(batch, "separateRanges", threads.min(batch.size))(checkFile)
          }.toVector
          if (!fileResults.forall(_.isDefined)) {
            false
          } else {
            val sorted = fileResults.iterator.flatMap(_.get).toSeq.sortBy(_._1)
            sorted.size > 1 && sorted.sliding(2).forall { pair =>
              val (lo, hi) = pair.head
              val (nextLo, nextHi) = pair.last
              lo <= hi && hi < nextLo && nextLo <= nextHi
            }
          }
        }
      }
    } catch {
      case NonFatal(_) => false
    }
  }

  // Keep wide payloads out of a shuffle on unrelated keys.
  private def deferWideLookup(plan: LogicalPlan, conf: RapidsConf): Option[LogicalPlan] = {
    def scan(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scan(child)
      case Filter(cond, _: LogicalRelation) => cond.deterministic
      case _ => false
    }

    def enabled(j: Join): Boolean = !j.isStreaming && j.deterministic &&
      j.conf.adaptiveExecutionEnabled && j.conf.pipelinedShuffleFullPlanAQEEnabled &&
      StreamingStageGroup.enabled(j.conf) && isUcxPipelinedShuffleAvailable(conf)

    def connects(e: EqualTo, left: LogicalPlan, right: LogicalPlan): Boolean =
      e.children.forall(_.isInstanceOf[Attribute]) &&
        e.references.intersect(left.outputSet).size == 1 &&
        e.references.intersect(right.outputSet).size == 1

    // Replanning replaces the dimension with its completed broadcast. Keep
    // using that stage rather than introducing a second scan of the dimension.
    def lookupScan(dim: LogicalPlan): Boolean = dim match {
      case LogicalQueryStage(original, b: BroadcastQueryStageExec) =>
        b.isMaterialized && scan(original) && original.subqueriesAll.isEmpty
      case _ => scan(dim) && dim.subqueriesAll.isEmpty
    }

    plan match {
      // A semi join retains early filtering but not duplicate build rows.
      // Reuse the same broadcast after the composite join to restore both
      // the strings and their original multiplicity.
      case j @ Join(Project(cols, lookup @ Join(fact, dim, Inner,
          Some(key: EqualTo), JoinHint.NONE)), peer, Inner,
          Some(And(a: EqualTo, b: EqualTo)), JoinHint.NONE)
          if peer.output.size == 2 && peer.output.forall(_.dataType == LongType) &&
            cols.forall(_.isInstanceOf[Attribute]) && scan(fact) && scan(peer) &&
            cols.count(c => dim.outputSet.contains(c.toAttribute) &&
              c.dataType == StringType) >= 2 && connects(key, fact, dim) &&
            key.references.forall(_.dataType == LongType) && connects(a, fact, peer) &&
            connects(b, fact, peer) && key.references.intersect(j.references).isEmpty &&
            lookup.duplicateResolved && lookup.outputSet.intersect(peer.outputSet).isEmpty &&
            j.conf.exchangeReuseEnabled && enabled(j) && lookupScan(dim) &&
            dim.stats.sizeInBytes <= j.conf.autoBroadcastJoinThreshold &&
            peer.stats.sizeInBytes > j.conf.autoBroadcastJoinThreshold =>
        val filtered = lookup.copy(joinType = LeftSemi)
        val matched = j.copy(left = filtered)
        Some(Project(j.output, lookup.copy(left = matched)))
      // Match a two-key bridge to the grouped input first. This also leaves
      // the output clustered by the wide key for a downstream aggregation.
      case j @ Join(Project(cols, Join(wide, bridge, Inner,
          Some(first: EqualTo), JoinHint.NONE)),
          groups: Aggregate, Inner, Some(second: EqualTo),
          JoinHint.NONE) if bridge.output.size == 2 &&
            cols.count(c => wide.outputSet.contains(c.toAttribute)) >= 5 &&
            groups.groupingExpressions.size == 1 && groups.output.size == 2 &&
            second.references.exists(_.semanticEquals(groups.groupingExpressions.head)) &&
            cols.forall(_.isInstanceOf[Attribute]) && scan(wide) && scan(bridge) &&
            connects(first, wide, bridge) && connects(second, bridge, groups) &&
            first.references.intersect(second.references).isEmpty &&
            wide.outputSet.intersect(bridge.outputSet ++ groups.outputSet).isEmpty &&
            bridge.outputSet.intersect(groups.outputSet).isEmpty && enabled(j) =>
        val matched = Join(bridge, groups, Inner, Some(second), JoinHint.NONE)
        Some(Project(j.output, Join(wide, matched, Inner, Some(first), JoinHint.NONE)))
      case _ => None
    }
  }

  // A later window can request a second alias of the same grouped sum.
  // Restore it after the ordered window so siblings needing just one copy
  // can reuse the same shuffle. Plan this before AQE binds the stage output.
  private def deferDuplicateSum(w: Window): Option[LogicalPlan] = w.child match {
    case a: Aggregate if a.aggregateExpressions.size == a.groupingExpressions.size + 2 &&
        a.aggregateExpressions.dropRight(2).forall(_.isInstanceOf[Attribute]) =>
      a.aggregateExpressions.takeRight(2) match {
        case Seq(first: Alias, other: Alias) if first.child.deterministic &&
            first.child.semanticEquals(other.child) && first.child.exists(_.isInstanceOf[Sum]) &&
            first.dataType == other.dataType && first.nullable == other.nullable &&
            first.exprId != other.exprId && !w.references.contains(other.toAttribute) =>
          val narrow = a.copy(aggregateExpressions = a.aggregateExpressions.init)
          val restored = Alias(first.toAttribute, other.name)(
            other.exprId, other.qualifier, Some(other.metadata))
          val result = (narrow.output :+ restored) ++ w.windowExpressions.map(_.toAttribute)
          Some(Project(result, w.copy(child = narrow)))
        case _ => None
      }
    case _ => None
  }

  // With a raised adaptive broadcast limit, avoid replicating an already shuffled
  // build unless it saves a large composite shuffle on a scan that has not run yet.
  private def keepLargeShuffle(j: Join, conf: RapidsConf): Option[Join] = j match {
    case Join(left, right, Inner, Some(condition), JoinHint.NONE)
        if (left.isInstanceOf[LogicalQueryStage] || right.isInstanceOf[LogicalQueryStage]) &&
          !j.isStreaming && j.conf.adaptiveExecutionEnabled &&
          j.conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(j.conf) &&
          isUcxPipelinedShuffleAvailable(conf) =>
      val threshold = j.conf.getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
        .getOrElse(-1L)
      val smallBuild = j.conf.getConf(SQLConf.ADVISORY_PARTITION_SIZE_IN_BYTES) / 2
      def equi(e: Expression): Boolean = e match {
        case And(a, b) => equi(a) && equi(b)
        case EqualTo(a: Attribute, b: Attribute) =>
          (left.outputSet.contains(a) && right.outputSet.contains(b)) ||
            (left.outputSet.contains(b) && right.outputSet.contains(a))
        case _ => false
      }
      // Require a scan large enough to amortize a full wave of build copies.
      val maxReadersPerWave = 64
      def largeScan(p: LogicalPlan): Boolean = p match {
        case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => largeScan(child)
        case Filter(_, child) => largeScan(child)
        case rel: LogicalRelation => rel.stats.sizeInBytes > BigInt(threshold) * maxReadersPerWave
        case _ => false
      }
      // With matching hash shuffles, broadcasting saves no writes. Keep small builds
      // eligible unless processing one copy per partition exceeds the broadcast limit.
      def keyed(p: LogicalPlan, key: Attribute): Option[Int] = p match {
        case LogicalQueryStage(_, q: ShuffleQueryStageExec) if q.isMaterialized =>
          q.outputPartitioning match {
            case HashPartitioning(Seq(k), n) if n > 1 && k.semanticEquals(key) => Some(n)
            case _ => None
          }
        case _ => None
      }
      lazy val alignedPartitions = condition match {
        case EqualTo(a: Attribute, b: Attribute) =>
          val (l, r) = if (left.outputSet.contains(a)) (a, b) else (b, a)
          keyed(left, l).filter(n => keyed(right, r).contains(n))
        case _ => None
      }
      def preserve(input: LogicalPlan, probe: LogicalPlan): Option[HintInfo] = input match {
        case s @ LogicalQueryStage(_, q: ShuffleQueryStageExec)
            if q.isMaterialized && s.stats.isRuntime &&
              s.stats.sizeInBytes <= threshold && (s.stats.sizeInBytes > smallBuild ||
                alignedPartitions.exists(n => s.stats.sizeInBytes * n > threshold)) &&
              !(condition.isInstanceOf[And] && largeScan(probe)) =>
          Some(HintInfo(strategy = Some(NO_BROADCAST_HASH)))
        case _ => None
      }
      if (threshold > smallBuild && equi(condition)) {
        val hint = JoinHint(preserve(left, right), preserve(right, left))
        Option.when(hint != JoinHint.NONE)(j.copy(hint = hint))
      } else {
        None
      }
    case _ => None
  }

  // SUM of zero/one indicators distributes over an inner equijoin: every matching
  // peer row contributes the same total, even for duplicate keys on either side.
  // Other consumers (notably COUNT(*)) could observe the extra rows.
  private def narrowCounters(a: Aggregate, conf: RapidsConf): Option[LogicalPlan] = {
    def savesBytes(input: LogicalPlan, key: Attribute, counters: Int): Boolean = {
      // Statistics price the shuffle only. No assumption of key uniqueness.
      val stats = input.stats
      stats.rowCount.exists { rows =>
        stats.attributeStats.get(key).flatMap(_.distinctCount).exists { groups =>
          val width = key.dataType.defaultSize
          rows * (width + counters * ByteType.defaultSize) <
            groups * (width + counters * LongType.defaultSize)
        }
      }
    }

    a.child match {
      case p @ Project(cols, j @ Join(Aggregate(Seq(key: Attribute), outputs, input, None),
          peer, Inner, Some(eq: EqualTo), JoinHint.NONE))
          if outputs.size >= 3 && outputs.head.semanticEquals(key) && key.dataType == LongType &&
            cols.forall(_.isInstanceOf[Attribute]) && j.duplicateResolved &&
            eq.children.forall(_.isInstanceOf[Attribute]) && eq.references.contains(key) &&
            eq.references.intersect(peer.outputSet).size == 1 &&
            a.groupingExpressions.forall {
              case x: Attribute => peer.outputSet.contains(x)
              case _ => false
            } && !a.isStreaming && a.deterministic && a.subqueriesAll.isEmpty &&
            a.conf.cboEnabled && a.conf.adaptiveExecutionEnabled &&
            a.conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(a.conf) &&
            isUcxPipelinedShuffleAvailable(conf) =>
        val flags = outputs.tail.collect {
          case n @ Alias(AggregateExpression(Sum(c @ CaseWhen(Seq((_, Literal(1, _))),
              Some(Literal(0, _))), _), Complete, false, None, _), _) =>
            n.exprId -> Alias(Cast(c, ByteType), n.name)()
        }.toMap
        val onlySums = a.aggregateExpressions.forall {
          case x: Attribute => peer.outputSet.contains(x)
          case Alias(AggregateExpression(Sum(x: Attribute, _), Complete, false, None, _), _) =>
            flags.contains(x.exprId)
          case _ => false
        }
        Option.when(flags.size == outputs.size - 1 && onlySums &&
            savesBytes(input, key, flags.size)) {
          val projected = Project(key +: outputs.tail.map(x => flags(x.exprId)), input)
          val restored = cols.map { x =>
            flags.get(x.exprId).map { flag =>
              Alias(Cast(flag.toAttribute, LongType), x.name)(x.exprId, x.qualifier)
            }.getOrElse(x)
          }
          a.copy(child = p.copy(projectList = restored, child = j.copy(left = projected)))
        }
      case _ => None
    }
  }

  def localGroups(plan: LogicalPlan, conf: RapidsConf,
      prepare: LogicalPlan => SparkPlan): Option[SparkPlan] = {
    def source(node: LogicalPlan, key: Attribute): Option[HadoopFsRelation] = node match {
      case Project(cols, child) if cols.forall(_.deterministic) &&
          cols.exists {
            case a: Attribute => a.semanticEquals(key)
            case _ => false
          } => source(child, key)
      case Filter(cond, child) if cond.deterministic => source(child, key)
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
                sum.dataType == LongType || sum.dataType == DoubleType ||
                  sum.dataType.isInstanceOf[DecimalType]
              case _ => false
            } && isUcxPipelinedShuffleAvailable(conf) &&
            Aggregate.supportsHashAggregate(
              functions.flatMap(_.aggregateFunction.aggBufferAttributes), Seq(key)) &&
            source(child, key).exists(separateRanges(_, key)) =>
        // Complete merges all batches within the task. Leave child distribution
        // unspecified: downstream joins must still request their own partitioning.
        Some(HashAggregateExec(None, false, None, Seq(key), functions,
          functions.map(_.resultAttribute), 0, output, prepare(child)))
      case a: Aggregate => narrowCounters(a, conf).map(prepare)
      case w: Window if w.orderSpec.nonEmpty && w.partitionSpec.nonEmpty &&
          w.conf.exchangeReuseEnabled && w.conf.adaptiveExecutionEnabled &&
          w.conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(w.conf) &&
          !w.isStreaming && isUcxPipelinedShuffleAvailable(conf) =>
        deferDuplicateSum(w).map(prepare)
      case j: Join => deferWideLookup(j, conf).orElse(keepLargeShuffle(j, conf)).map(prepare)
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

  def requiresDetachedRecords(dependency: ShuffleDependency[_, _, _]): Boolean =
    isPipelinedDependency(dependency) && Option(SparkEnv.get).exists { env =>
      env.shuffleManagerFor(dependency) match {
        case p: PipelinedShuffleManager => p.requiresDetachedRecords
        case _ => false
      }
    }

  def liveReducePartitions(numPartitions: Int): Option[Array[Boolean]] =
    Option(TaskContext.get()).flatMap(tc =>
      Option(tc.getLocalProperty(SparkContext.SPARK_PIPELINED_LIVE_REDUCE_PARTITIONS))
    ).map { prop =>
      val live = prop.split(",").filter(_.nonEmpty).map(_.toInt).toSet
      Array.tabulate(numPartitions)(live.contains)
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
      if (StreamingStageGroup.enabled(SQLConf.get) &&
          SparkEnv.get.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike]) {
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

  private sealed trait MuxWriteSource
  private final case class UnaryMuxSource(
      exchange: org.apache.spark.rapids.shims.GpuShuffleExchangeExec,
      unaryOps: Seq[SparkPlan]) extends MuxWriteSource
  private final case class InnerJoinMuxSource(
      join: com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoinExec,
      streamExchange: org.apache.spark.rapids.shims.GpuShuffleExchangeExec,
      streamUnaryOps: Seq[SparkPlan],
      buildStage: ShuffleQueryStageExec,
      streamIsLeft: Boolean,
      postJoinOps: Seq[SparkPlan]) extends MuxWriteSource

  private def computeTargetLiveWriteTasks(
      plan: SparkPlan,
      numPartitions: Int,
      hasUpstreamPipelinedParent: Boolean = false): Int = {
    val scOpt = Option(plan.session).map(_.sparkContext)
      .orElse(org.apache.spark.SparkContext.getActive)
    val (executors, totalSlots) = scOpt.map { sc =>
      val prof = sc.resourceProfileManager.defaultResourceProfile
      val slots = math.max(1, sc.maxNumConcurrentTasks(prof))
      val execs = if (sc.isLocal) {
        1
      } else {
        val live = sc.getExecutorIds().size
        if (live > 0) live else math.max(1, sc.conf.getInt("spark.executor.instances", 1))
      }
      (execs, slots)
    }.getOrElse((1, 16))
    val slotsPerExec = math.max(2, totalSlots / executors)
    val maxGroups = Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).collect {
      case _: RapidsPipelinedShuffleManagerLike =>
        RapidsPipelinedShuffleInternalManager.groupCapacity.limit
    }.getOrElse(1)
    val perExecConsumers = if (maxGroups >= 2 || hasUpstreamPipelinedParent) {
      math.max(2, math.min(4, slotsPerExec / 4))
    } else if (slotsPerExec <= 8) {
      math.max(2, slotsPerExec / 2 - 1)
    } else {
      math.max(2, math.min(6, (slotsPerExec * 3) / 8))
    }
    math.min(numPartitions, math.max(2, executors * perExecConsumers))
  }

  private def totalClusterDeviceMemory(plan: SparkPlan): Long = {
    val rapidsConf = new RapidsConf(plan.conf)
    val perGpu = rapidsConf.rmmExactAlloc
      .orElse(RapidsPipelinedShuffleInternalManager.streamingStageGroupCapacity.map(_._1))
      .orElse(Option(com.nvidia.spark.rapids.GpuDeviceManager.getMemorySize).filter(_ > 0L))
      .getOrElse(24L << 30)
    val execs = Option(plan.session).map(_.sparkContext)
      .orElse(org.apache.spark.SparkContext.getActive)
      .map { sc =>
        if (sc.isLocal) 1 else math.max(1, sc.conf.getInt("spark.executor.instances", 1))
      }.getOrElse(1)
    perGpu * execs.toLong
  }

  private def matchUnaryPipelinedChain(
      node: SparkPlan,
      accTopDown: List[SparkPlan])
      : Option[(org.apache.spark.rapids.shims.GpuShuffleExchangeExec, Seq[SparkPlan])] =
    node match {
      case g: org.apache.spark.rapids.shims.GpuShuffleExchangeExec
          if g.usesPipelinedGPUShuffle &&
            !g.streamingStageGroup.exists(_.exchangeReuse) &&
            g.replayOwner.isEmpty =>
        // Execute unary operators bottom-up (closest to exchange first).
        Some((g, accTopDown))
      case cb: com.nvidia.spark.rapids.GpuCoalesceBatches =>
        matchUnaryPipelinedChain(cb.child, accTopDown)
      case proj: com.nvidia.spark.rapids.GpuProjectExec
          if proj.projectList.forall(_.deterministic) =>
        matchUnaryPipelinedChain(proj.child, proj :: accTopDown)
      case filt: com.nvidia.spark.rapids.GpuFilterExec if filt.condition.deterministic =>
        matchUnaryPipelinedChain(filt.child, filt :: accTopDown)
      case _ => None
    }

  private def matchMuxWriteSource(
      writeExec: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec)
      : Option[(MuxWriteSource, Int)] = {
    if (writeExec.partitionColumns.nonEmpty || writeExec.bucketSpec.nonEmpty) {
      return None
    }
    if (!StreamingStageGroup.enabled(writeExec.conf) ||
        !Option(SparkEnv.get).exists(
          _.pipelinedShuffleManager.isInstanceOf[RapidsPipelinedShuffleManagerLike])) {
      return None
    }
    val scOpt = Option(writeExec.session).map(_.sparkContext)
      .orElse(org.apache.spark.SparkContext.getActive)
    val numExecs = scOpt.map { sc =>
      if (sc.isLocal) 1 else math.max(1, sc.conf.getInt("spark.executor.instances", 1))
    }.getOrElse(1)
    val multiNodeSmallGpu = !scOpt.exists(_.isLocal) && numExecs >= 2 &&
      (totalClusterDeviceMemory(writeExec) / math.max(1L, numExecs.toLong)) < (64L << 30)
    matchUnaryPipelinedChain(writeExec.child, Nil) match {
      case Some((ex, ops)) =>
        val n = ex.outputPartitioning.numPartitions
        val wideNestedSchema = ex.output.length > 32 ||
          ex.output.exists(_.dataType.isInstanceOf[org.apache.spark.sql.types.StructType])
        if (multiNodeSmallGpu && (n > 96 || wideNestedSchema)) {
          return None
        }
        val multiHop = ex.child.exists {
          case g: org.apache.spark.rapids.shims.GpuShuffleExchangeExec => g.usesPipelinedGPUShuffle
          case _ => false
        }
        val k = computeTargetLiveWriteTasks(writeExec, n, hasUpstreamPipelinedParent = multiHop)
        if (n > k) Some((UnaryMuxSource(ex, ops), k)) else None
      case None =>
        // Check Pattern B: [GpuProject / GpuCoalesceBatches]* ->
        // GpuShuffledSymmetricHashJoin(Inner, None)
        def peelPostJoin(
            n: SparkPlan,
            postBottomUp: List[SparkPlan])
            : Option[(com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoinExec, Seq[SparkPlan])] =
          n match {
            case j: com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoinExec
                if j.joinType == Inner && j.condition.isEmpty && !j.isSkewJoin =>
              Some((j, postBottomUp))
            case cb: com.nvidia.spark.rapids.GpuCoalesceBatches =>
              peelPostJoin(cb.child, postBottomUp)
            case proj: com.nvidia.spark.rapids.GpuProjectExec
                if proj.projectList.forall(_.deterministic) =>
              peelPostJoin(proj.child, proj :: postBottomUp)
            case _ => None
          }
        peelPostJoin(writeExec.child, Nil).flatMap { case (join, postOps) =>
          val leftStream = matchUnaryPipelinedChain(join.left, Nil)
          val rightStream = matchUnaryPipelinedChain(join.right, Nil)
          def unwrapMatStage(p: SparkPlan): Option[ShuffleQueryStageExec] = p match {
            case sqs: ShuffleQueryStageExec if sqs.isMaterialized => Some(sqs)
            case com.nvidia.spark.rapids.GpuCoalesceBatches(sqs: ShuffleQueryStageExec, _)
                if sqs.isMaterialized => Some(sqs)
            case com.nvidia.spark.rapids.GpuShuffleCoalesceExec(sqs: ShuffleQueryStageExec, _)
                if sqs.isMaterialized => Some(sqs)
            case _ => None
          }
          val candidateOpt = (leftStream, unwrapMatStage(join.right)) match {
            case (Some((sEx, sOps)), Some(bStage)) =>
              Some((sEx, sOps, bStage, true))
            case _ =>
              (rightStream, unwrapMatStage(join.left)) match {
                case (Some((sEx, sOps)), Some(bStage)) =>
                  Some((sEx, sOps, bStage, false))
                case _ => None
              }
          }
          candidateOpt.flatMap { case (sEx, sOps, bStage, streamIsLeft) =>
            val n = sEx.outputPartitioning.numPartitions
            val bParts = bStage.plan.outputPartitioning.numPartitions
            val k = computeTargetLiveWriteTasks(writeExec, n)
            val statsBytes = bStage.getRuntimeStatistics.sizeInBytes
            val maxBuildBytes = BigInt((totalClusterDeviceMemory(writeExec) * 42L) / 100L)
            if (n == bParts && n > k && statsBytes >= 0 && statsBytes <= maxBuildBytes) {
              Some((InnerJoinMuxSource(join, sEx, sOps, bStage, streamIsLeft, postOps), k))
            } else {
              None
            }
          }
        }
    }
  }

  def multiplexedWriteTaskCount(plan: SparkPlan): Option[Int] = plan match {
    case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec =>
      matchMuxWriteSource(w).map(_._2)
    case _ => None
  }

  def tryExecuteMultiplexedColumnarWrite(
      writePlan: SparkPlan,
      child: SparkPlan,
      description: org.apache.spark.sql.rapids.GpuWriteJobDescription,
      committer: org.apache.spark.internal.io.FileCommitProtocol,
      baseOutputDebugPath: Option[String],
      excludeMetrics: Seq[GpuMetric])
      : Option[RDD[org.apache.spark.sql.connector.write.WriterCommitMessage]] = {
    val writeExec = writePlan match {
      case w: org.apache.spark.sql.execution.datasources.GpuWriteFilesExec => w
      case _ => return None
    }
    matchMuxWriteSource(writeExec).map { case (muxSource, numTasks) =>
      val sc = writeExec.session.sparkContext
      val jobTrackerID = org.apache.spark.internal.io.SparkHadoopWriterUtils.createJobTrackerID(
        new java.util.Date())
      val hostLocations: Array[String] = if (sc.isLocal) {
        Array.empty[String]
      } else {
        sc.getExecutorMemoryStatus.keysIterator
          .filterNot(_ == sc.conf.get("spark.driver.host", ""))
          .map(hp => hp.split(':').head)
          .filter(_.nonEmpty)
          .toArray
          .distinct
          .sorted
      }

      def bindUnaryStep(op: SparkPlan): ColumnarBatch => Option[ColumnarBatch] = op match {
        case proj: com.nvidia.spark.rapids.GpuProjectExec =>
          val bound = com.nvidia.spark.rapids.GpuBindReferences.bindGpuReferences(
            proj.projectList, proj.child.output, Map.empty[String, GpuMetric])
          (cb: ColumnarBatch) =>
            Some(com.nvidia.spark.rapids.GpuProjectExec.projectAndClose(
              cb, bound, com.nvidia.spark.rapids.NoopMetric))
        case filt: com.nvidia.spark.rapids.GpuFilterExec =>
          val bound = com.nvidia.spark.rapids.GpuBindReferences.bindGpuReference(
            filt.condition, filt.child.output, Map.empty[String, GpuMetric])
          val noop = com.nvidia.spark.rapids.NoopMetric
          (cb: ColumnarBatch) => {
            val filtered = com.nvidia.spark.rapids.GpuFilter(cb, bound, noop, noop, noop)
            if (filtered.numRows() > 0) {
              Some(filtered)
            } else {
              filtered.close()
              None
            }
          }
        case other =>
          throw new IllegalStateException(
            s"Unsupported multiplexed unary operator: ${other.getClass}")
      }

      def applyUnaryChain(
          cb: ColumnarBatch,
          steps: Array[ColumnarBatch => Option[ColumnarBatch]]): Option[ColumnarBatch] = {
        var cur: Option[ColumnarBatch] = Some(cb)
        var i = 0
        while (i < steps.length && cur.isDefined) {
          cur = steps(i)(cur.get)
          i += 1
        }
        cur
      }

      muxSource match {
        case UnaryMuxSource(exchange, unaryOps) =>
          val pipeDep = exchange.shuffleDependencyColumnar
            .asInstanceOf[GpuPipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch]]
          val totalParts = pipeDep.partitioner.numPartitions
          val steps = unaryOps.map(bindUnaryStep).toArray
          new MultiplexedPipelinedWriteRDD(
            sc,
            numTasks,
            totalParts,
            hostLocations,
            Seq(pipeDep),
            (splitIdx, partitionIds, context) => {
              pipeDep.streamingStageGroup.foreach { g =>
                com.nvidia.spark.rapids.StreamingStageGroupAdmission.register(
                  context, g.keys, g.capacity)
              }
              val readMetrics = context.taskMetrics().createTempShuffleReadMetrics()
              val rawIter = RapidsPipelinedShuffleInternalManager.readMultiplexedPartitions(
                pipeDep, partitionIds, context, readMetrics)
              val transformedIter = if (steps.isEmpty) {
                rawIter
              } else {
                rawIter.flatMap { case (subIdx, cb) =>
                  applyUnaryChain(cb, steps).map(out => (subIdx, out))
                }
              }
              val ret = org.apache.spark.sql.rapids.GpuFileFormatWriter.executeMultiplexedTask(
                description,
                jobTrackerID,
                context.stageId(),
                splitIdx,
                context.taskAttemptId().toInt & Int.MaxValue,
                committer,
                partitionIds,
                transformedIter,
                baseOutputDebugPath,
                excludeMetrics)
              Iterator.single(ret)
            })

        case InnerJoinMuxSource(join, streamEx, streamOps, buildStage, streamIsLeft, postOps) =>
          val pipeDep = streamEx.shuffleDependencyColumnar
            .asInstanceOf[GpuPipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch]]
          val buildRdd = buildStage.executeColumnar()
          val totalParts = pipeDep.partitioner.numPartitions
          val streamSteps = streamOps.map(bindUnaryStep).toArray
          val postSteps = postOps.map(bindUnaryStep).toArray
          val (streamKeyExprs, streamAttrs, buildKeyExprs, buildAttrs) = if (streamIsLeft) {
            (join.leftKeys, join.left.output, join.rightKeys, join.right.output)
          } else {
            (join.rightKeys, join.right.output, join.leftKeys, join.left.output)
          }
          val boundStreamKeys = com.nvidia.spark.rapids.GpuBindReferences.bindGpuReferences(
            streamKeyExprs, streamAttrs, Map.empty[String, GpuMetric])
          val boundBuildKeys = com.nvidia.spark.rapids.GpuBindReferences.bindGpuReferences(
            buildKeyExprs, buildAttrs, Map.empty[String, GpuMetric])
          val streamTypes = streamAttrs.map(_.dataType).toArray
          val buildTypes = buildAttrs.map(_.dataType).toArray
          val narrowBuildDep = new org.apache.spark.NarrowDependency[ColumnarBatch](buildRdd) {
            override def getParents(partitionId: Int): Seq[Int] =
              partitionId until totalParts by numTasks
          }

          new MultiplexedPipelinedWriteRDD(
            sc,
            numTasks,
            totalParts,
            hostLocations,
            Seq(pipeDep, narrowBuildDep),
            (splitIdx, partitionIds, context) => {
              pipeDep.streamingStageGroup.foreach { g =>
                com.nvidia.spark.rapids.StreamingStageGroupAdmission.register(
                  context, g.keys, g.capacity)
              }
              val readMetrics = context.taskMetrics().createTempShuffleReadMetrics()
              // Open multiplexed streaming queues FIRST so all partitions connect at t=0.
              val rawStreamIter = RapidsPipelinedShuffleInternalManager.readMultiplexedPartitions(
                pipeDep, partitionIds, context, readMetrics)
              val numSub = partitionIds.length
              val buildLoaded = new Array[Boolean](numSub)
              val buildBatches = new Array[ColumnarBatch](numSub)
              val buildKeyTables = new Array[ai.rapids.cudf.Table](numSub)
              val buildHashJoins = new Array[ai.rapids.cudf.HashJoin](numSub)

              def closeAllBuildState(): Unit = {
                var i = 0
                while (i < numSub) {
                  if (buildHashJoins(i) != null) {
                    try { buildHashJoins(i).close() } catch { case NonFatal(_) => }
                    buildHashJoins(i) = null
                  }
                  if (buildKeyTables(i) != null) {
                    try { buildKeyTables(i).close() } catch { case NonFatal(_) => }
                    buildKeyTables(i) = null
                  }
                  if (buildBatches(i) != null) {
                    try { buildBatches(i).close() } catch { case NonFatal(_) => }
                    buildBatches(i) = null
                  }
                  i += 1
                }
              }

              com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion(context) {
                closeAllBuildState()
              }

              def ensureBuildLoaded(subIdx: Int): Boolean = {
                if (!buildLoaded(subIdx)) {
                  buildLoaded(subIdx) = true
                  val pid = partitionIds(subIdx)
                  // Release GPU semaphore before fetching materialized build blocks so sibling
                  // tasks never block on disk/network shuffle read.
                  GpuSemaphore.releaseIfNecessary(context)
                  val partIter = buildRdd.iterator(buildRdd.partitions(pid), context)
                  val spBuf =
                    new mutable.ArrayBuffer[com.nvidia.spark.rapids.SpillableColumnarBatch]()
                  com.nvidia.spark.rapids.Arm.closeOnExcept(spBuf) { _ =>
                    while (partIter.hasNext) {
                      val b = partIter.next()
                      if (b.numRows() > 0) {
                        spBuf += com.nvidia.spark.rapids.SpillableColumnarBatch(
                          b, com.nvidia.spark.rapids.SpillPriorities.ACTIVE_BATCHING_PRIORITY)
                      } else {
                        b.close()
                      }
                    }
                  }
                  GpuSemaphore.acquireIfNecessary(context)
                  if (spBuf.nonEmpty) {
                    val cbs = com.nvidia.spark.rapids.RapidsPluginImplicits
                      .AutoCloseableProducingSeq(spBuf.toSeq).safeMap(_.getColumnarBatch())
                    spBuf.foreach(_.close())
                    val concatBatch = if (cbs.length == 1) {
                      cbs.head
                    } else {
                      com.nvidia.spark.rapids.ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(
                        cbs.toArray, buildTypes)
                    }
                    com.nvidia.spark.rapids.Arm.closeOnExcept(concatBatch) { _ =>
                      val keysCb = com.nvidia.spark.rapids.GpuProjectExec.project(
                        concatBatch, boundBuildKeys)
                      val keysTbl = try {
                        com.nvidia.spark.rapids.GpuColumnVector.from(keysCb)
                      } finally {
                        keysCb.close()
                      }
                      com.nvidia.spark.rapids.Arm.closeOnExcept(keysTbl) { _ =>
                        val hj = new ai.rapids.cudf.HashJoin(keysTbl, false)
                        buildBatches(subIdx) = concatBatch
                        buildKeyTables(subIdx) = keysTbl
                        buildHashJoins(subIdx) = hj
                      }
                    }
                  }
                }
                buildHashJoins(subIdx) != null
              }

              val joinedMuxIter: Iterator[(Int, ColumnarBatch)] = rawStreamIter.flatMap {
                case (subIdx, rawStreamCb) =>
                  applyUnaryChain(rawStreamCb, streamSteps) match {
                    case None => Iterator.empty
                    case Some(streamCb) =>
                      val outBatches = new mutable.ArrayBuffer[(Int, ColumnarBatch)](2)
                      com.nvidia.spark.rapids.Arm.withResource(streamCb) { sCb =>
                        if (sCb.numRows() > 0 && ensureBuildLoaded(subIdx)) {
                          val hj = buildHashJoins(subIdx)
                          val bCb = buildBatches(subIdx)
                          val sKeysCb = com.nvidia.spark.rapids.GpuProjectExec.project(
                            sCb, boundStreamKeys)
                          val maps = com.nvidia.spark.rapids.Arm.withResource(sKeysCb) { sk =>
                            com.nvidia.spark.rapids.Arm.withResource(
                              com.nvidia.spark.rapids.GpuColumnVector.from(sk)) { skTbl =>
                              skTbl.innerJoinGatherMaps(hj)
                            }
                          }
                          try {
                            val matchedRows = maps(0).getRowCount
                            if (matchedRows > 0L) {
                              com.nvidia.spark.rapids.Arm.withResource(
                                com.nvidia.spark.rapids.GpuColumnVector.from(sCb)) { sTbl =>
                                com.nvidia.spark.rapids.Arm.withResource(
                                  com.nvidia.spark.rapids.GpuColumnVector.from(bCb)) { bTbl =>
                                  val maxChunk = 67108864
                                  var rowOff = 0L
                                  while (rowOff < matchedRows) {
                                    val chunkLen = math.min(
                                      maxChunk.toLong, matchedRows - rowOff).toInt
                                    val gStreamBatch = com.nvidia.spark.rapids.Arm.withResource(
                                      maps(0).toColumnView(rowOff, chunkLen)) { sv =>
                                      val oob = ai.rapids.cudf.OutOfBoundsPolicy.DONT_CHECK
                                      com.nvidia.spark.rapids.Arm.withResource(
                                        sTbl.gather(sv, oob)) { gsTbl =>
                                        com.nvidia.spark.rapids.GpuColumnVector.from(
                                          gsTbl, streamTypes)
                                      }
                                    }
                                    val joinedChunk = com.nvidia.spark.rapids.Arm.closeOnExcept(
                                      gStreamBatch) { _ =>
                                      val gBuildBatch = com.nvidia.spark.rapids.Arm.withResource(
                                        maps(1).toColumnView(rowOff, chunkLen)) { bv =>
                                        val oob = ai.rapids.cudf.OutOfBoundsPolicy.DONT_CHECK
                                        com.nvidia.spark.rapids.Arm.withResource(
                                          bTbl.gather(bv, oob)) { gbTbl =>
                                          com.nvidia.spark.rapids.GpuColumnVector.from(
                                            gbTbl, buildTypes)
                                        }
                                      }
                                      val (lBatch, rBatch) = if (streamIsLeft) {
                                        (gStreamBatch, gBuildBatch)
                                      } else {
                                        (gBuildBatch, gStreamBatch)
                                      }
                                      com.nvidia.spark.rapids.GpuColumnVector.combineColumns(
                                        lBatch, rBatch)
                                    }
                                    applyUnaryChain(joinedChunk, postSteps).foreach { finalCb =>
                                      outBatches += ((subIdx, finalCb))
                                    }
                                    rowOff += chunkLen.toLong
                                  }
                                }
                              }
                            }
                          } finally {
                            var mi = 0
                            while (mi < maps.length) {
                              if (maps(mi) != null) maps(mi).close()
                              mi += 1
                            }
                          }
                        }
                      }
                      outBatches.iterator
                  }
              }

              try {
                val ret = org.apache.spark.sql.rapids.GpuFileFormatWriter.executeMultiplexedTask(
                  description,
                  jobTrackerID,
                  context.stageId(),
                  splitIdx,
                  context.taskAttemptId().toInt & Int.MaxValue,
                  committer,
                  partitionIds,
                  joinedMuxIter,
                  baseOutputDebugPath,
                  excludeMetrics)
                Iterator.single(ret)
              } finally {
                closeAllBuildState()
              }
            })
      }
    }
  }

  private final class MultiplexedWritePartition(
      override val index: Int,
      val partitionIds: Array[Int]) extends org.apache.spark.Partition

  private final class MultiplexedPipelinedWriteRDD(
      sc: org.apache.spark.SparkContext,
      numMuxTasks: Int,
      totalLogicalPartitions: Int,
      preferredHosts: Array[String],
      deps: Seq[org.apache.spark.Dependency[_]],
      execFn: (Int, Array[Int], TaskContext) =>
        Iterator[org.apache.spark.sql.connector.write.WriterCommitMessage])
    extends RDD[org.apache.spark.sql.connector.write.WriterCommitMessage](sc, deps) {

    override protected def getPartitions: Array[org.apache.spark.Partition] = {
      Array.tabulate(numMuxTasks) { idx =>
        new MultiplexedWritePartition(
          idx, (idx until totalLogicalPartitions by numMuxTasks).toArray)
      }
    }

    override protected def getPreferredLocations(split: org.apache.spark.Partition): Seq[String] = {
      if (preferredHosts.isEmpty) {
        Nil
      } else {
        Seq(preferredHosts(split.index % preferredHosts.length))
      }
    }

    override def compute(
        split: org.apache.spark.Partition,
        context: TaskContext)
        : Iterator[org.apache.spark.sql.connector.write.WriterCommitMessage] = {
      val mp = split.asInstanceOf[MultiplexedWritePartition]
      execFn(mp.index, mp.partitionIds, context)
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
