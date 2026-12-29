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

package org.apache.spark.sql.execution.exchange

import scala.collection.mutable

import com.nvidia.spark.rapids.RapidsConf

import org.apache.spark.{PipelinedShuffleDependency, SparkEnv}
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, SinglePartition}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{ScalarSubquery, SparkPlan, SQLExecution, SubqueryExec, UnaryExecNode, UnionExec}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, AQEEnablePipelinedShuffle}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.reuse.ReuseExchangeAndSubquery
import org.apache.spark.sql.execution.window.WindowExec

/** Spark's cluster AQE placement forces reused exchanges into the stage cache before
 * columnar rules run. Defer only a proven shared hash frontier, leaving its inputs
 * visible to AQE. If columnar conversion is disabled this is a regular CPU shuffle.
 */
private[exchange] case class DeferredHashExchange(
    override val outputPartitioning: HashPartitioning,
    child: SparkPlan,
    shuffleOrigin: ShuffleOrigin,
    advisory: Option[Long]) extends UnaryExecNode {
  override def output: Seq[Attribute] = child.output
  def exchange: ShuffleExchangeExec = {
    val result = ShuffleExchangeExec(outputPartitioning, child, shuffleOrigin, advisory)
    result.copyTagsFrom(this)
    result
  }
  override protected def doExecute(): RDD[InternalRow] = exchange.execute()
  override protected def withNewChildInternal(newChild: SparkPlan): SparkPlan =
    copy(child = newChild)
}

/** Shared only by the two sites in one prepared physical plan, never a global
 * canonical-plan cache. AQE may replace either site during re-optimization.
 */
private[spark] final class StreamingReplayOwner extends Serializable {
  @transient private var build: GpuShuffleExchangeExec = _
  @transient private var execution: String = _

  def resolve(site: GpuShuffleExchangeExec): GpuShuffleExchangeExec = synchronized {
    val id = site.session.sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
    if (build == null || execution != id) {
      execution = id
      build = site
      site
    } else if (id != null && build.initializedShuffleId.exists(
        SparkEnv.get.pipelinedShuffleManager.holdsShuffle) && site.sameResult(build)) {
      build.shuffleDependencyColumnar match {
        case d: PipelinedShuffleDependency[_, _, _] if d.isReplayLeaseAvailable => build
        case _ => site
      }
    } else {
      site
    }
  }
}

private[sql] object StreamingExchangeReuse {
  private val owner = TreeNodeTag[StreamingReplayOwner]("rapids.streamingReplayOwner")

  def replayOwner(plan: SparkPlan): Option[StreamingReplayOwner] = plan.getTagValue(owner)

  // Spark deduplicates *before* invoking placement. Its reuse leaves hide the
  // nested aggregate, so checking just the candidate's own reader count would
  // inline that aggregate into one leg and give AQE different cache keys.
  def windowReuseBarriers(plan: SparkPlan): Set[Int] = {
    val shared = plan.collect {
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => s.pipelinedReuseKey
    }.toSet
    if (shared.isEmpty) {
      Set.empty
    } else {
      def frontier(node: SparkPlan): Set[Int] = node match {
        case s: ShuffleExchangeExec if shared(s.pipelinedReuseKey) =>
          s.collect { case input: ShuffleExchangeExec => input.id }.toSet
        case _: Exchange => Set.empty
        case other if other.children.size == 1 => frontier(other.children.head)
        case _ => Set.empty
      }
      plan.collect { case w: WindowExec => frontier(w.child) }.flatten.toSet
    }
  }

  private def deferred(s: ShuffleExchangeExec,
      replay: Option[StreamingReplayOwner]): DeferredHashExchange = {
    val result = DeferredHashExchange(s.outputPartitioning.asInstanceOf[HashPartitioning],
      s.child, s.shuffleOrigin, s.advisoryPartitionSize)
    result.copyTagsFrom(s)
    replay.foreach(result.setTagValue(owner, _))
    result
  }

  def defer(plan: SparkPlan): SparkPlan = {
    if (!RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(plan.conf)) {
      return plan
    }
    // All candidates are multi-partition ENSURE_REQUIREMENTS hashes. AQE cannot
    // decide whether to coalesce them until it has map statistics. Never hide a
    // potential shuffle stage (including a private HAVING aggregate) from that rule.
    val allowReplay = !plan.conf.coalesceShufflePartitionsEnabled
    // Even without coalescing, a regular exchange is already shared via stageCache.
    // Only an inline producer would be executed again in a later job. Consult Spark's
    // placement on a copy: it mutates per-exchange reader counts. Do this only for
    // ordered pairs, not the common coalescing or same-stage multicast paths.
    lazy val inline = AQEEnablePipelinedShuffle(plan.clone()).collect {
      case s: ShuffleExchangeExec if s.pipelined => s.canonicalized
    }.toSet
    def canReplay(s: ShuffleExchangeExec): Boolean =
      allowReplay && !s.logicalLink.exists(_.getTagValue(
        EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true)) && inline(s.canonicalized)

    val sites = mutable.Map.empty[SparkPlan, mutable.ArrayBuffer[(ShuffleExchangeExec, Int)]]
    val broadcasts = mutable.Map.empty[Int, Int]
    val aggregateParents = mutable.Map.empty[Int, Int]
    def visit(node: SparkPlan, scope: Int): Unit = node match {
      case s: ShuffleExchangeExec =>
        // A decorrelated scalar aggregates the shared input down to a single
        // partition inside the broadcast job. The probe still runs strictly later.
        if (s.outputPartitioning == SinglePartition && broadcasts.contains(scope)) {
          broadcasts(s.id) = broadcasts(scope)
        }
        if (s.shuffleOrigin == ENSURE_REQUIREMENTS &&
            s.outputPartitioning.isInstanceOf[HashPartitioning] &&
            s.outputPartitioning.numPartitions > 1 && s.child.deterministic &&
            s.child.subqueriesAll.isEmpty &&
            !RapidsPipelinedExchangeUtils.hasIndeterminateAncestor(s.child)) {
          sites.getOrElseUpdate(s.canonicalized, mutable.ArrayBuffer.empty) += ((s, scope))
          if (s.child.isInstanceOf[HashAggregateExec]) aggregateParents(s.id) = scope
        }
        visit(s.child, s.id)
      case b: BroadcastExchangeExec =>
        broadcasts(b.id) = scope
        visit(b.child, b.id)
      case _: UnionExec | _: Exchange =>
      case other if !PipelinedShuffleEligibility.isUnsupportedConsumer(other, true) =>
        other.children.foreach(visit(_, scope))
      case _ =>
    }
    val root = -1
    visit(plan, root)
    // The eligibility walk stops at unsupported consumers. Count *all* siblings
    // before hiding an exchange from AQE, including those behind such a boundary.
    // A window can also be replanned with only a subset of its original CTE legs.
    val cached = mutable.Set.empty[SparkPlan]
    val occurrences = mutable.Map.empty[SparkPlan, Int].withDefaultValue(0)
    def count(node: SparkPlan, window: Boolean): Unit = node match {
      case s: ShuffleExchangeExec =>
        val key = s.canonicalized
        occurrences(key) += 1
        if (window && !allowReplay) cached += key
        count(s.child, window = false)
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => cached += s.canonicalized
      case other =>
        other.children.foreach(count(_, window || other.isInstanceOf[WindowExec]))
    }
    if (sites.valuesIterator.exists(_.size > 1)) count(plan, window = false)
    val selected = mutable.Map.empty[Int, Option[StreamingReplayOwner]]
    val privateAggregates = sites.valuesIterator.filter(_.size == 1)
      .map(_.head._1.id).filter(aggregateParents.contains).toSet
    sites.valuesIterator.filter(_.size > 1).foreach { group =>
      val scopes = group.map(_._2).toSet
      // A broadcast build completes before the result job. Never share between
      // two independently submitted AQE siblings: Spark forbids concurrent jobs.
      // When the probe aggregates again (HAVING with a scalar), keep its private
      // exchange inline too. Otherwise AQE can submit it concurrently with the build.
      val probe = if (allowReplay && group.size == 2 && scopes.size == 2) {
        scopes.find { p =>
          scopes.exists(b => b != p && broadcasts.get(b).exists { parent =>
            p == parent || (privateAggregates(p) && aggregateParents(p) == parent)
          })
        }.filter(_ => group.forall(site => canReplay(site._1)))
      } else None
      val sequential = probe.isDefined
      val key = group.head._1.canonicalized
      val materializedTag = group.exists { case (s, _) =>
        s.logicalLink.exists(_.getTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE)
          .contains(true))
      }
      val complete = !cached(key) && !materializedTag && occurrences(key) == group.size
      val multicast = scopes.size == 1 && !broadcasts.contains(scopes.head) &&
        (allowReplay || group.size == 2)
      if (complete && (sequential || multicast)) {
        probe.filter(privateAggregates).filter(p => !scopes.exists(b =>
          broadcasts.get(b).contains(p))).foreach(p => selected(p) = None)
        val replay = Option.when(sequential)(new StreamingReplayOwner)
        group.foreach { case (s, _) => selected(s.id) = replay }
      }
    }
    // Scalar AQE plans are leaves, already prepared by InsertAdaptiveSparkPlan. Only
    // pair a single, independent global aggregate with its enclosing result job.
    // Spark waits for the scalar before submitting that job, not before building its RDD.
    val scalar = if (!allowReplay) None else plan.subqueriesAll match {
      case Seq(sub @ SubqueryExec(_, aqe: AdaptiveSparkPlanExec, _)) if aqe.isSubquery &&
          !aqe.isFinalPlan && aqe.initialPlan.isInstanceOf[HashAggregateExec] &&
          aqe.initialPlan.outputPartitioning.numPartitions == 1 &&
          !aqe.initialPlan.exists(_.children.size > 1) &&
          aqe.initialPlan.subqueriesAll.isEmpty =>
        val inputs = aqe.initialPlan.collect {
          case s: ShuffleExchangeExec if s.outputPartitioning.numPartitions > 1 => s
        }
        inputs match {
          case Seq(input) if input.pipelined &&
              input.outputPartitioning.isInstanceOf[HashPartitioning] &&
              !aqe.context.stageCache.contains(input.canonicalized) =>
            sites.get(input.canonicalized)
              .filter(g => g.size == 1 && g.head._2 == root && canReplay(g.head._1))
              .map(g => (sub, aqe, input, g.head._1))
          case _ => None
        }
      case _ => None
    }
    val paired = scalar.fold(plan) { case (sub, aqe, input, outer) =>
      plan.transformAllExpressions {
        case expr: ScalarSubquery if expr.plan eq sub =>
          val replay = Some(new StreamingReplayOwner)
          val prepared = aqe.initialPlan.transformUp {
            case s: ShuffleExchangeExec if s eq input => deferred(s, replay)
          }
          selected(outer.id) = replay
          expr.withNewPlan(sub.copy(child = aqe.copy(inputPlan = prepared)))
      }
    }
    if (selected.isEmpty) plan else paired.transformDown {
      case s: ShuffleExchangeExec if selected.contains(s.id) =>
        deferred(s, selected(s.id))
    }
  }

  def restore(plan: SparkPlan): SparkPlan = {
    val direct = mutable.Map.empty[SparkPlan, ShuffleExchangeExec]
    plan.transformUp {
      case d: DeferredHashExchange =>
        val original = d.exchange
        val exchange = original.withPipelinedShuffle
        val target = direct.getOrElseUpdate(exchange.canonicalized, exchange)
        if (exchange eq target) {
          exchange
        } else {
          val reused = ReusedExchangeExec(original.output, target)
          reused.setTagValue(ReuseExchangeAndSubquery.ORIGINAL_EXCHANGE, original)
          reused
        }
    }
  }

  // Spark can also supply its own reuse leaves, without a DeferredHashExchange.
  // Do not mistake a separate map job for another input to the same reduce task.
  def sameStageKeys(plan: SparkPlan, pipelinedOnly: Boolean = true): Set[Int] = {
    val direct = mutable.Map.empty[Int, Int]
    val readers = mutable.ArrayBuffer.empty[(Int, Int)]
    def visit(node: SparkPlan, stage: Int): Unit = node match {
      case s: ShuffleExchangeExec =>
        if (!pipelinedOnly || s.pipelined) direct(s.pipelinedReuseKey) = stage
        visit(s.child, s.id)
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) if !pipelinedOnly || s.pipelined =>
        readers += ((s.pipelinedReuseKey, stage))
      case e: Exchange => visit(e.child, e.id)
      case other => other.children.foreach(visit(_, stage))
    }
    visit(plan, -1)
    readers.groupBy(_._1).collect {
      case (key, sites) if sites.forall(s => direct.get(key).contains(s._2)) => key
    }.toSet
  }
}
