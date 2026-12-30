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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import java.util.IdentityHashMap

import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuBringBackToHost, GpuBuildLeft, GpuColumnarToRowExec, GpuExec, GpuRowToColumnarExec, HostColumnarToGpu, RapidsConf, RapidsMeta}

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.{SparkSession, SparkSessionExtensions}
import org.apache.spark.sql.catalyst.expressions.{Alias, Ascending, Attribute, Coalesce, EqualTo, EvalMode, IsNotNull, Literal, NumericEvalContext, SortOrder}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Complete, Count, Sum}
import org.apache.spark.sql.catalyst.optimizer.BuildLeft
import org.apache.spark.sql.catalyst.plans.LeftOuter
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, GlobalLimit, Join, JoinHint, LeafNode, LocalLimit, LogicalPlan, Project, Sort, SubqueryAlias}
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.{FileSourceScanExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{QueryStageSchedulingPolicy, ReadyExchangeRef, StageDeferral, StageWaveContext, WaveRef}
import org.apache.spark.sql.execution.exchange.{Exchange, PipelinedExchangePlacementPolicy,
  RapidsPipelinedExchangeUtils, ReusedExchangeExec, ShuffleExchangeExec, ShuffleExchangeLike,
  StreamingExchangeReuse, StreamingStageGroupBudget, StreamingStageGroupPlanning}
import org.apache.spark.sql.execution.joins.HashJoin
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.GpuHashJoin
import org.apache.spark.sql.types.IntegralType

/** Opt in alongside SQLExecPlugin on Spark builds providing both policy interfaces. */
class RapidsSparkSqlExtensionPolicies extends (SparkSessionExtensions => Unit) {
  override def apply(extensions: SparkSessionExtensions): Unit = {
    extensions.injectPreCBORule(_ => StableAggregateLimit)
    val decimalRules = new java.util.WeakHashMap[SparkSession, GpuDecimalBoundsNarrowing]()
    extensions.injectPreCBORule { session =>
      decimalRules.synchronized {
        decimalRules.computeIfAbsent(session, _ => new GpuDecimalBoundsNarrowing)
      }
    }
    extensions.injectOptimizerRule(_ => LeftOuterCountPushdown)
    extensions.injectRuntimeOptimizerRule(_ => GpuRuntimeBroadcast)
    if (RapidsSparkSqlExtensionPolicies.hasStagePolicySpi) {
      OptionalPolicySpiRegistration.register(extensions)
    }
  }
}

private object RapidsSparkSqlExtensionPolicies {
  lazy val hasStagePolicySpi: Boolean = try {
    val _ = Class.forName("org.apache.spark.sql.execution.adaptive.QueryStageSchedulingPolicy")
    val _ = Class.forName(
      "org.apache.spark.sql.execution.exchange.PipelinedExchangePlacementPolicy")
    classOf[SparkSessionExtensions].getMethods.exists(
      _.getName == "injectQueryStageSchedulingPolicy")
  } catch {
    case _: ClassNotFoundException => false
  }
}

private object OptionalPolicySpiRegistration {
  def register(extensions: SparkSessionExtensions): Unit = {
    extensions.injectQueryStageSchedulingPolicy(_ => new GpuStageSchedulingAndPlacementPolicy)
    extensions.injectPipelinedExchangePlacementPolicy(_ => new GpuStageSchedulingAndPlacementPolicy)
  }
}

/**
 * Push non-distinct `COUNT(rightCol)` below a single-key integral `LEFT OUTER JOIN` before
 * shuffling the right relation: `COUNT(rCol)` over `L LEFT OUTER JOIN R ON lk = rk` equals
 * `SUM(COALESCE(pre_cnt, 0L))` over `L LEFT OUTER JOIN (SELECT rk, COUNT(rCol) AS pre_cnt
 * FROM R WHERE rk IS NOT NULL GROUP BY rk) ON lk = rk` for arbitrary multisets `L` and `R`.
 */
private[shims] object LeftOuterCountPushdown extends Rule[LogicalPlan] {
  private def simpleRightScanTree(p: LogicalPlan): Boolean = p match {
    case _: LeafNode => p.deterministic
    case Filter(c, child) => c.deterministic && simpleRightScanTree(child)
    case Project(list, child) =>
      list.forall(e => e.deterministic && e.isInstanceOf[Attribute]) && simpleRightScanTree(child)
    case SubqueryAlias(_, child) => simpleRightScanTree(child)
    case _ => false
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming) return plan
    plan.transformUp {
      case agg @ Aggregate(groupExprs, aggExprs, child, None)
          if groupExprs.nonEmpty && aggExprs.nonEmpty =>
        val joinOpt: Option[(Join, Option[Project])] = child match {
          case j: Join => Some((j, None))
          case p @ Project(projList, j: Join)
              if projList.forall(_.isInstanceOf[Attribute]) => Some((j, Some(p)))
          case _ => None
        }
        joinOpt match {
          case Some((j @ Join(left, right, LeftOuter, Some(EqualTo(a: Attribute, b: Attribute)),
              JoinHint.NONE), projOpt))
              if a.dataType.isInstanceOf[IntegralType] && a.dataType == b.dataType &&
                simpleRightScanTree(right) &&
                groupExprs.forall(g => g.deterministic && g.references.subsetOf(left.outputSet)) =>
            val keyPair =
              if (left.outputSet.contains(a) && right.outputSet.contains(b)) Some((a, b))
              else if (left.outputSet.contains(b) && right.outputSet.contains(a)) Some((b, a))
              else None
            val countTargets = aggExprs.collect {
              case al @ Alias(AggregateExpression(Count(Seq(col: Attribute)),
                  Complete, false, None, _), _)
                  if right.outputSet.contains(col) =>
                (al, col)
            }
            val otherExprsOk = aggExprs.forall {
              case al: Alias if countTargets.exists(_._1.exprId == al.exprId) => true
              case ne => ne.deterministic && ne.references.subsetOf(left.outputSet) &&
                !ne.exists(_.isInstanceOf[AggregateExpression])
            }
            (keyPair, countTargets) match {
              case (Some((lk, rk)), Seq((targetAlias, rCol))) if otherExprsOk =>
                val preCnt = Alias(Count(rCol).toAggregateExpression(), "__rapids_pre_cnt")()
                val nullablePreCnt = preCnt.toAttribute.withNullability(true)
                val rightAgg =
                  Aggregate(Seq(rk), Seq(rk, preCnt), Filter(IsNotNull(rk), right), None)
                val newJoin = j.copy(right = rightAgg, condition = Some(EqualTo(lk, rk)))
                val newChild = projOpt match {
                  case Some(p) =>
                    val kept = p.projectList.filter(ne => left.outputSet.contains(ne.toAttribute))
                    p.copy(projectList = kept :+ nullablePreCnt, child = newJoin)
                  case None => newJoin
                }
                val sumFn = Sum(Coalesce(Seq(nullablePreCnt, Literal(0L))),
                  NumericEvalContext(EvalMode.LEGACY))
                val sumExpr = Coalesce(Seq(
                  AggregateExpression(sumFn, Complete, isDistinct = false), Literal(0L)))
                val newAggExprs = aggExprs.map {
                  case al: Alias if al.exprId == targetAlias.exprId =>
                    Alias(sumExpr, al.name)(exprId = al.exprId, qualifier = al.qualifier,
                      explicitMetadata = al.explicitMetadata,
                      nonInheritableMetadataKeys = al.nonInheritableMetadataKeys)
                  case other => other
                }
                agg.copy(aggregateExpressions = newAggExprs, child = newChild)
              case _ => agg
            }
          case _ => agg
        }
    }
  }
}

/**
 * Resolve exact sort-key ties deterministically at a top-level grouped limit by appending
 * remaining integral grouping attributes in ascending order without altering any SQL prefix order.
 */
private[shims] object StableAggregateLimit extends Rule[LogicalPlan] {
  override def apply(plan: LogicalPlan): LogicalPlan = plan match {
    case g @ GlobalLimit(_, l @ LocalLimit(_, s @ Sort(order, true, a: Aggregate, _)))
        if !g.isStreaming && order.nonEmpty && order.forall(o =>
          o.child.isInstanceOf[Attribute] &&
            a.output.exists(_.semanticEquals(o.child))) =>
      val keys = a.output.filter { col =>
        col.dataType.isInstanceOf[IntegralType] &&
          a.groupingExpressions.exists(_.semanticEquals(col)) &&
          !order.exists(_.child.semanticEquals(col))
      }
      if (keys.isEmpty) plan else {
        val stable = s.copy(order = order ++ keys.map(SortOrder(_, Ascending)))
        g.copy(child = l.copy(child = stable))
      }
    case _ => plan
  }
}

class GpuStageSchedulingAndPlacementPolicy extends QueryStageSchedulingPolicy
    with PipelinedExchangePlacementPolicy {

  private def enabled(conf: SQLConf): Boolean = {
    val rapids = new RapidsConf(conf)
    rapids.isSqlEnabled && rapids.isSqlExecuteOnGPU
  }

  private def fullPlanUcx(conf: SQLConf): Boolean =
    conf.getConf(SQLConf.DISTRIBUTED_PIPELINED_SHUFFLE_ENABLED) &&
      conf.pipelinedShuffleFullPlanAQEEnabled && StreamingStageGroup.enabled(conf) &&
      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(conf))

  // Placement runs before the RAPIDS prep rule; AQE can still have native join nodes even
  // after prep because conversion normally happens during each stage's columnar transitions.
  private def buildAndProbe(plan: SparkPlan): Seq[(SparkPlan, SparkPlan)] = plan.collect {
    case j: GpuHashJoin =>
      if (j.buildSide == GpuBuildLeft) (j.left, j.right) else (j.right, j.left)
    case j: HashJoin if !fallback(j) =>
      if (j.buildSide == BuildLeft) (j.left, j.right) else (j.right, j.left)
  }

  private def fallback(p: SparkPlan): Boolean =
    p.getTagValue(RapidsMeta.gpuSupportedTag).exists(_.nonEmpty)

  private def crossesBoundary(p: SparkPlan, gpu: Boolean): Boolean = p match {
    case _: GpuBringBackToHost | _: GpuColumnarToRowExec | _: GpuRowToColumnarExec |
         _: HostColumnarToGpu => true
    case _ => fallback(p) || p.isInstanceOf[GpuExec] != gpu
  }

  override def deferStages(context: StageWaveContext): Seq[StageDeferral] = {
    if (!enabled(context.conf) || context.readyExchanges.isEmpty) {
      Nil
    } else {
      // QueryStageExec.id is local to its AQE plan and can collide with a SparkPlan.id.
      val live = new IdentityHashMap[SparkPlan, WaveRef]()
      val ucx = fullPlanUcx(context.conf)
      // Independent durable map jobs do not open a probe reader. Holding them behind
      // the entire build subtree serializes sibling scans in multi-join plans.
      def needsBuild(r: ReadyExchangeRef): Boolean = !ucx || r.exchange.exists {
        case s: ShuffleExchangeExec => s.pipelined
        case g: GpuShuffleExchangeExec => g.pipelined
        case _ => false
      }
      (context.inFlight ++ context.mandatoryLaunches ++ context.readyExchanges)
        .foreach(r => live.put(r.plan, r))
      // Scope Build-before-Probe deferral strictly to the direct Probe frontier of an
      // incomplete Build in the same join, never blocking nested Build stages inside Probe.
      def directBuildGates(node: SparkPlan): Set[WaveRef] = {
        if (live.containsKey(node)) {
          Set(live.get(node))
        } else node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
               _: org.apache.spark.sql.execution.exchange.BroadcastExchangeLike => Set.empty
          case other => other.children.iterator.flatMap(directBuildGates).toSet
        }
      }
      def directProbeTargets(node: SparkPlan): Seq[WaveRef] = {
        if (live.containsKey(node)) {
          Seq(live.get(node))
        } else node match {
          case _: org.apache.spark.sql.execution.adaptive.QueryStageExec |
               _: org.apache.spark.sql.execution.exchange.BroadcastExchangeLike => Nil
          case j: GpuHashJoin =>
            val streamSide = if (j.buildSide == GpuBuildLeft) j.right else j.left
            directProbeTargets(streamSide)
          case j: HashJoin if !fallback(j) =>
            val streamSide = if (j.buildSide == BuildLeft) j.right else j.left
            directProbeTargets(streamSide)
          case other => other.children.flatMap(directProbeTargets)
        }
      }
      buildAndProbe(context.plan).flatMap { case (build, probe) =>
        val gates = directBuildGates(build)
        if (gates.isEmpty) Nil else {
          directProbeTargets(probe).collect {
            case r: ReadyExchangeRef if needsBuild(r) => StageDeferral(r, gates)
          }
        }
      }
    }
  }

  override def canPipelineExchange(exchange: ShuffleExchangeLike, plan: SparkPlan,
      isAdaptive: Boolean, conf: SQLConf): Boolean = {
    !enabled(conf) || (!fallback(exchange) &&
      !crossesBoundary(exchange.child, exchange.isInstanceOf[GpuExec]) &&
      !RapidsPipelinedExchangeUtils.isBlockedByPureSinkOrImmediateSort(exchange, plan, conf))
  }

  override def selectSubgroupBarrierIds(candidateIds: Set[Int], plan: SparkPlan,
      isAdaptive: Boolean, conf: SQLConf): Set[Int] = {
    if (!enabled(conf) || candidateIds.isEmpty) {
      Set.empty
    } else if (isAdaptive && fullPlanUcx(conf)) {
      // The pre-conversion tree has neither the final join sides nor coalesced widths.
      // Keep Spark's build frontiers and canPipelineExchange checks, but let
      // capConnectedPipelinedGroups budget each UCX wave after GPU conversion. A cut
      // here would also discard every nested probe below a materialized build.
      val windowBarriers = if (conf.coalesceShufflePartitionsEnabled) {
        StreamingExchangeReuse.windowReuseBarriers(plan).intersect(candidateIds)
      } else {
        Set.empty[Int]
      }
      val reuseBarriers = if (!RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(conf)) {
        RapidsPipelinedExchangeUtils.sharedExchangePlanIds(plan).intersect(candidateIds)
      } else {
        Set.empty[Int]
      }
      windowBarriers ++ reuseBarriers
    } else {
      val sc = plan.session.sparkContext
      val slots = sc.maxNumConcurrentTasks(sc.resourceProfileManager.defaultResourceProfile)
      val busy = sc.statusTracker.getExecutorInfos.iterator.map(_.numRunningTasks().toLong).sum
      barriers(candidateIds, plan, isAdaptive, StreamingStageGroupPlanning.budget(plan),
        slots - busy)
    }
  }

  private[shims] def barriers(candidateIds: Set[Int], plan: SparkPlan, isAdaptive: Boolean,
      budget: StreamingStageGroupBudget, availableSlots: Long): Set[Int] = {
    val protectedBuilds = mutable.Set.empty[Int]
    if (isAdaptive) {
      buildAndProbe(plan).foreach { case (build, _) =>
        build.foreach {
          case s: ShuffleExchangeLike if candidateIds(s.id) => protectedBuilds += s.id
          case _ =>
        }
      }
    }

    // Grow the result group towards its producers. A rejected edge ends that path, so
    // a large prefix cannot consume the budget of an otherwise feasible suffix.
    // Count only shuffled hash-join builds in this narrow stage, not broadcast joins or
    // operators behind another exchange.
    def stageBuilds(p: SparkPlan): Int = p match {
      case _: ShuffleExchangeLike |
           _: org.apache.spark.sql.execution.exchange.BroadcastExchangeLike |
           _: org.apache.spark.sql.execution.adaptive.QueryStageExec => 0
      case _: com.nvidia.spark.rapids.GpuShuffledHashJoinExec |
           _: com.nvidia.spark.rapids.GpuShuffledSizedHashJoinExec[_] |
           _: org.apache.spark.sql.execution.joins.ShuffledHashJoinExec |
           _: org.apache.spark.sql.execution.joins.SortMergeJoinExec =>
        1 + p.children.map(stageBuilds).sum
      case _ => p.children.map(stageBuilds).sum
    }
    val accepted = mutable.Set.empty[Int]
    var demand = plan.outputPartitioning.numPartitions.toLong
    var consumers = 0L
    var bytes = BigInt(0)
    var builds = List(stageBuilds(plan))
    val gpu = plan.isInstanceOf[GpuExec]
    // A file scan reports UnknownPartitioning(0) before its splits are planned. UCX
    // can run the scan in waves, so reserve one producer as in stage-group demand.
    // Never infer progress across a join, an exchange or a CPU fallback boundary.
    lazy val scanWaves = StreamingStageGroup.enabled(plan.conf) &&
      PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(new RapidsConf(plan.conf))
    def scanLeaf(p: SparkPlan): Boolean = p match {
      case _ if crossesBoundary(p, gpu) => false
      case _: FileSourceScanExec | _: GpuFileSourceScanExec => true
      case _: Exchange => false
      case _ => p.children.size == 1 && scanLeaf(p.children.head)
    }
    def visit(p: SparkPlan): Unit = p match {
      case s: ShuffleExchangeLike if candidateIds(s.id) && !protectedBuilds(s.id) =>
        val partitions = s.child.outputPartitioning.numPartitions
        val width = if (partitions == 0 && scanWaves && scanLeaf(s.child)) 1 else partitions
        val readers = s.outputPartitioning.numPartitions
        val nextBytes = bytes + s.child.logicalLink.map(_.stats.sizeInBytes)
          .getOrElse(BigInt(Long.MaxValue))
        val nextBuilds = stageBuilds(s.child) :: builds
        if (!crossesBoundary(s, gpu) && !crossesBoundary(s.child, gpu) &&
            demand > 0 && width > 0 && readers > 0 && demand + width <= availableSlots &&
            consumers + readers <= Int.MaxValue &&
            budget.fits(builds.size, (consumers + readers).toInt, nextBuilds, nextBytes)) {
          accepted += s.id
          demand += width
          consumers += readers
          bytes = nextBytes
          builds = nextBuilds
          visit(s.child)
        }
      case _: ShuffleExchangeLike |
           _: org.apache.spark.sql.execution.exchange.BroadcastExchangeLike |
           _: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
      case other if !crossesBoundary(other, gpu) => other.children.foreach(visit)
      case _ =>
    }
    visit(plan)
    // A reuse alias has no children; reject its producer even if a direct reader was accepted.
    plan.collect {
      case ReusedExchangeExec(_, s: ShuffleExchangeLike) if candidateIds(s.id) => s.id
      case s: ShuffleExchangeLike if candidateIds(s.id) && !accepted(s.id) => s.id
    }.toSet
  }
}
