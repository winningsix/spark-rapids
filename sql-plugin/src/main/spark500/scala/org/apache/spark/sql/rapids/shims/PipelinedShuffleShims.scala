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
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, EqualTo, EvalMode, Expression, Literal, Multiply, UnscaledValue, Upper}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Complete, Count, Sum}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftAnti, LeftOuter, LeftSemi, RightOuter}
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, JoinHint, LogicalPlan, Project}
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPipelinedShuffleManagerLike}
import org.apache.spark.sql.types.{DataType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

object PipelinedShuffleShims {
  def supportsUcxPipelinedAutoConfig: Boolean = true

  def initPipelinedShuffleManagerIfNeeded(): Unit = {
    Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).foreach {
      case r: RapidsPipelinedShuffleManagerLike => r.initialize
      case _ =>
    }
  }

  def stopPipelinedShuffleManagerIfNeeded(): Unit = {
    Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).foreach(_.stop())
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

  // Join a two-key bridge to its grouped input before attaching the wide side.
  // This keeps the payload out of the second shuffle and leaves the output
  // clustered by the wide key for a possible downstream aggregation.
  private def deferWideLookup(plan: LogicalPlan, conf: => RapidsConf): Option[LogicalPlan] = {
    def scan(p: LogicalPlan): Boolean = p match {
      case Project(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scan(child)
      case Filter(cond, _: LogicalRelation) => cond.deterministic
      case _ => false
    }

    plan match {
      case j @ Join(Project(cols, Join(wide, bridge, Inner,
          Some(first @ EqualTo(_: Attribute, _: Attribute)), JoinHint.NONE)),
          groups: Aggregate, Inner, Some(second @ EqualTo(_: Attribute, _: Attribute)),
          JoinHint.NONE) if bridge.output.size == 2 &&
            cols.count(c => wide.outputSet.contains(c.toAttribute)) >= 5 &&
            groups.groupingExpressions.size == 1 && groups.output.size == 2 &&
            second.references.exists(_.semanticEquals(groups.groupingExpressions.head)) &&
            cols.forall(_.isInstanceOf[Attribute]) && scan(wide) && scan(bridge) &&
            first.references.intersect(wide.outputSet).size == 1 &&
            first.references.intersect(bridge.outputSet).size == 1 &&
            second.references.intersect(bridge.outputSet).size == 1 &&
            second.references.intersect(groups.outputSet).size == 1 &&
            first.references.intersect(second.references).isEmpty &&
            wide.outputSet.intersect(bridge.outputSet ++ groups.outputSet).isEmpty &&
            bridge.outputSet.intersect(groups.outputSet).isEmpty && !j.isStreaming &&
            j.deterministic && j.conf.adaptiveExecutionEnabled &&
            j.conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(j.conf) &&
            isUcxPipelinedShuffleAvailable(conf) =>
        val matched = Join(bridge, groups, Inner, Some(second), JoinHint.NONE)
        Some(Project(j.output, Join(wide, matched, Inner, Some(first), JoinHint.NONE)))
      case _ => None
    }
  }

  // Avoid collecting an already partitioned build for broadcast when the probe can
  // stream from a scan or has a matching shuffle of its own. Bound each hash map
  // with the same partition size checks as AQE's shuffled hash join selection.
  private[sql] def keepPartitionedBuild(join: Join): Option[Join] = {
    import org.apache.spark.sql.catalyst.expressions.Not
    import org.apache.spark.sql.catalyst.planning.ExtractEquiJoinKeys
    import org.apache.spark.sql.catalyst.plans.logical.{HintInfo, SHUFFLE_HASH}
    import org.apache.spark.sql.catalyst.plans.physical.ClusteredDistribution
    import org.apache.spark.sql.execution.adaptive.{BroadcastQueryStageExec, LogicalQueryStage,
      ShuffleQueryStageExec}

    def keyed(
        input: LogicalQueryStage,
        keys: Seq[Expression]): Option[ShuffleQueryStageExec] = {
      input.physicalPlan match {
        case s: ShuffleQueryStageExec if keys.nonEmpty &&
            s.outputPartitioning.numPartitions > 1 &&
            s.outputPartitioning.satisfies(
              ClusteredDistribution(keys, requireAllClusterKeys = true)) => Some(s)
        case _ => None
      }
    }

    def singleKey(input: LogicalQueryStage, eq: EqualTo): Option[ShuffleQueryStageExec] = {
      val keys = eq.references.intersect(input.outputSet)
      if (keys.size == 1) keyed(input, keys.toSeq) else None
    }

    def probeInput(plan: LogicalPlan, eq: EqualTo, partitions: Int): Boolean = plan match {
      case s: LogicalQueryStage =>
        singleKey(s, eq).exists(_.outputPartitioning.numPartitions == partitions)
      case Project(cols, child) if cols.forall {
          case _: Attribute | Alias(_: Attribute, _) => true
          case _ => false
        } => probeInput(child, eq, partitions)
      // Broadcast semi joins only filter the stream. Look through them so a
      // completed build need not be broadcast while the probe scan is pending.
      case Join(left, right: LogicalQueryStage, LeftSemi, Some(_: EqualTo), _)
          if right.physicalPlan.isInstanceOf[BroadcastQueryStageExec] =>
        probeInput(left, eq, partitions)
      // A lookup can feed a second lookup through a different column. Stream
      // that join's output into the next shuffle when the key comes from a
      // partitioned input of the first join, even if its peer is still running.
      case j @ Join(_, _, Inner, Some(first @ EqualTo(_: Attribute, _: Attribute)), _)
          if first.references.intersect(eq.references).isEmpty =>
        j.children.exists {
          case s: LogicalQueryStage if eq.references.intersect(s.outputSet).size == 1 =>
            singleKey(s, first).exists(_.outputPartitioning.numPartitions == partitions)
          case _ => false
        }
      case Filter(cond, _: LogicalRelation) => cond.deterministic
      case _: LogicalRelation => true
      case _ => false
    }

    def eligible(
        build: LogicalPlan,
        probe: LogicalPlan,
        buildKeys: Seq[Expression],
        probeKeys: Seq[Expression]): Boolean = build match {
      case stage: LogicalQueryStage if stage.isMaterialized =>
        keyed(stage, buildKeys).exists { shuffle =>
          val conf = join.conf
          val limit = conf.getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
            .getOrElse(conf.autoBroadcastJoinThreshold)
          val target = conf.getConf(SQLConf.ADVISORY_PARTITION_SIZE_IN_BYTES)
          val local = conf.getConf(SQLConf.ADAPTIVE_MAX_SHUFFLE_HASH_JOIN_LOCAL_MAP_THRESHOLD)
          val bytes = stage.stats.sizeInBytes
          val partitions = shuffle.outputPartitioning.numPartitions
          // Repartitioning a large scan on a composite key can cost much
          // more than broadcasting the build. Only reuse aligned shuffles.
          def canReuse: Boolean = probeKeys match {
            case Seq(key) => probeInput(probe, EqualTo(buildKeys.head, key), partitions)
            case _ => probe match {
              case s: LogicalQueryStage =>
                keyed(s, probeKeys).exists(_.outputPartitioning.numPartitions == partitions)
              case _ => false
            }
          }
          bytes <= limit && bytes * partitions > target && local >= target &&
            canReuse && bytes <= probe.stats.sizeInBytes &&
            shuffle.mapStats.exists(_.bytesByPartitionId.forall(_ <= local))
        }
      case _ => false
    }

    // Use Spark's paired keys in partition order, leaving any inequality
    // on the original join. Computed and null-safe keys need other distributions.
    join match {
      case ExtractEquiJoinKeys(Inner, lk, rk, residual, _, left, right, JoinHint.NONE)
          if join.conf.adaptiveExecutionEnabled && !join.isStreaming &&
            residual.forall {
              case Not(_: EqualTo) => true
              case _ => false
            } &&
            lk.forall(_.isInstanceOf[Attribute]) && rk.forall(_.isInstanceOf[Attribute]) =>
        val shuffle = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
        if (eligible(left, right, lk, rk)) {
          Some(join.copy(hint = JoinHint(shuffle, None)))
        } else if (eligible(right, left, rk, lk)) {
          Some(join.copy(hint = JoinHint(None, shuffle)))
        } else {
          None
        }
      case _ => None
    }
  }

  private def hintBoundedWindowExtremumJoin(join: Join): Option[Join] = {
    import org.apache.spark.sql.catalyst.expressions.WindowExpression
    import org.apache.spark.sql.catalyst.expressions.aggregate.{Max, Min}
    import org.apache.spark.sql.catalyst.plans.logical.{BROADCAST, HintInfo, Window}

    def isBoundedWindowExtremum(side: LogicalPlan, limit: Long): Boolean = {
      def hasExtremumEq(p: LogicalPlan): Boolean = p match {
        case Project(_, ch) => hasExtremumEq(ch)
        case Filter(cond, Project(_, w: Window)) =>
          w.windowExpressions.exists {
            case al @ Alias(WindowExpression(ae: AggregateExpression, _), _)
                if ae.aggregateFunction.isInstanceOf[Min] ||
                   ae.aggregateFunction.isInstanceOf[Max] =>
              cond.exists {
                case EqualTo(l, r) =>
                  l.references.contains(al.toAttribute) || r.references.contains(al.toAttribute)
                case _ => false
              }
            case _ => false
          }
        case Filter(cond, w: Window) =>
          w.windowExpressions.exists {
            case al @ Alias(WindowExpression(ae: AggregateExpression, _), _)
                if ae.aggregateFunction.isInstanceOf[Min] ||
                   ae.aggregateFunction.isInstanceOf[Max] =>
              cond.exists {
                case EqualTo(l, r) =>
                  l.references.contains(al.toAttribute) || r.references.contains(al.toAttribute)
                case _ => false
              }
            case _ => false
          }
        case _ => false
      }
      val innerJoinOpt = side match {
        case Project(cols, ij: Join) if cols.forall(_.isInstanceOf[Attribute]) => Some(ij)
        case ij: Join => Some(ij)
        case _ => None
      }
      innerJoinOpt.exists {
        case Join(il, ir, Inner, Some(_: EqualTo), _) =>
          (hasExtremumEq(il) && ir.stats.sizeInBytes > 0 && ir.stats.sizeInBytes <= limit) ||
            (hasExtremumEq(ir) && il.stats.sizeInBytes > 0 && il.stats.sizeInBytes <= limit)
        case _ => false
      }
    }

    join match {
      case Join(l, r, Inner, Some(_: EqualTo), JoinHint.NONE)
          if join.conf.autoBroadcastJoinThreshold > 0 =>
        val limit = join.conf.autoBroadcastJoinThreshold
        val bcast = Some(HintInfo(strategy = Some(BROADCAST)))
        if (isBoundedWindowExtremum(l, limit) && r.stats.sizeInBytes > limit / 4) {
          Some(join.copy(hint = JoinHint(bcast, None)))
        } else if (isBoundedWindowExtremum(r, limit) && l.stats.sizeInBytes > limit / 4) {
          Some(join.copy(hint = JoinHint(None, bcast)))
        } else {
          None
        }
      case _ => None
    }
  }

  // Compress an entire narrow lookup tuple, not just its join keys: different
  // payloads must still produce separate groups. Planning after DecimalAggregates
  // lets us restrict the transformation to Spark's wrapping Long accumulator.
  def compressSumJoin(plan: LogicalPlan, conf: => RapidsConf): Option[LogicalPlan] = {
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
      // Selectivity estimates can trigger a broadcast hint after the logical pruning
      // rule has already run. Reuse that decision before planning the two shuffles.
      case j @ Join(_, _, Inner | LeftOuter | RightOuter | LeftSemi | LeftAnti,
          Some(_: And | _: EqualTo), JoinHint.NONE) if !j.isStreaming && j.deterministic &&
            j.conf.adaptiveExecutionEnabled && j.conf.exchangeReuseEnabled =>
        val pruned = RapidsPipelinedExchangeUtils.pruneJoinInputs(j, hintedOnly = true)
        Option.when(pruned ne j)(pruned)
          .orElse(hintBoundedWindowExtremumJoin(j))
          .orElse(deferWideLookup(j, conf))
          .orElse {
            keepPartitionedBuild(j).filter(_ => j.conf.pipelinedShuffleFullPlanAQEEnabled &&
              StreamingStageGroup.enabled(j.conf) && isUcxPipelinedShuffleAvailable(conf))
          }
      case _: Join => deferWideLookup(plan, conf)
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
