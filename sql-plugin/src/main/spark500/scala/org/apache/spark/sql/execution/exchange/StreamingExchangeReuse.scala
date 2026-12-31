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
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, AQEEnablePipelinedShuffle, QueryStageExec}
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
private[spark] final class StreamingReplayOwner(
    @transient private val cpuCanonical: Option[SparkPlan] = None,
    val expectedNumPartitions: Int = -1) extends Serializable {
  @transient private var build: GpuShuffleExchangeExec = _
  @transient private var execution: String = _

  def matchesActiveReplay(site: ShuffleExchangeExec, execId: String): Boolean = synchronized {
    execId != null && build != null && execution == execId &&
      (expectedNumPartitions <= 0 ||
        site.outputPartitioning.numPartitions == expectedNumPartitions) &&
      cpuCanonical.contains(StreamingExchangeReuse.unpipelinedCanonical(site)) &&
      build.initializedShuffleId.exists(SparkEnv.get.pipelinedShuffleManager.holdsShuffle) &&
      (build.shuffleDependencyColumnar match {
        case d: PipelinedShuffleDependency[_, _, _] => d.isReplayLeaseAvailable
        case _ => false
      })
  }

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

  private[sql] def unpipelinedCanonical(s: ShuffleExchangeExec): SparkPlan =
    (if (s.pipelined) s.copy(pipelined = false) else s).canonicalized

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

  def maxClusterReplayBytes(plan: SparkPlan): BigInt = {
    val budget = StreamingStageGroupPlanning.budget(plan)
    val execs = math.max(1, budget.executors)
    val confBytesPerExec = Option(plan.session).map { sess =>
      val sc = sess.sparkContext.getConf
      val pageable = sc.getOption("spark.cudf.memory.pageablePool.size")
        .map(org.apache.spark.network.util.JavaUtils.byteStringAsBytes).getOrElse(0L)
      val hostSpill = sc.getOption("spark.cudf.memory.host.spillStorageSize")
        .map(org.apache.spark.network.util.JavaUtils.byteStringAsBytes).getOrElse(0L)
      math.max(budget.host, pageable + hostSpill)
    }.getOrElse(budget.host)
    val rawCap = math.max(512L << 20, (confBytesPerExec / 2L) * execs)
    BigInt(math.min(64L << 30, rawCap))
  }

  private def collectStageReplayOwners(
      plan: SparkPlan,
      execId: String): Seq[StreamingReplayOwner] = {
    if (execId == null) {
      Nil
    } else {
      val seenStages = new java.util.IdentityHashMap[SparkPlan, java.lang.Boolean]()
      val owners = mutable.ArrayBuffer.empty[StreamingReplayOwner]
      def walk(node: SparkPlan): Unit = {
        if (seenStages.put(node, java.lang.Boolean.TRUE) == null) {
          node match {
            case g: GpuShuffleExchangeExec if g.pipelined && g.replayOwner.isDefined =>
              owners += g.replayOwner.get
              walk(g.child)
            case q: QueryStageExec =>
              walk(q.plan)
            case ReusedExchangeExec(_, child) =>
              walk(child)
            case sub: org.apache.spark.sql.execution.SubqueryExec =>
              sub.child match {
                case aqe: AdaptiveSparkPlanExec => walk(aqe.executedPlan)
                case otherChild => walk(otherChild)
              }
            case rsub: org.apache.spark.sql.execution.ReusedSubqueryExec =>
              walk(rsub.child)
            case other =>
              other.children.foreach(walk)
              other.subqueries.foreach(walk)
          }
        }
      }
      walk(plan)
      owners.toSeq
    }
  }

  def deferrableCanonicalPlans(plan: SparkPlan): Set[SparkPlan] = {
    val out = defer(plan)
    if (out eq plan) {
      Set.empty
    } else {
      val canons = mutable.HashSet.empty[SparkPlan]
      (out +: out.subqueriesAll).foreach { scope =>
        scope.foreach {
          case d: DeferredHashExchange => canons += d.exchange.canonicalized
          case _ =>
        }
      }
      canons.toSet
    }
  }

  def defer(plan: SparkPlan): SparkPlan = {
    if (!RapidsConf.PIPELINED_SHUFFLE_MULTICAST_REUSE_ENABLED.get(plan.conf)) {
      return plan
    }
    val strictAllowReplay = !plan.conf.coalesceShufflePartitionsEnabled
    val replayCapBytes = maxClusterReplayBytes(plan)
    val isCluster = Option(plan.session).exists(!_.sparkContext.isLocal)
    val allowBoundedReplay = isCluster || Option(plan.session).exists { sess =>
      val sc = sess.sparkContext.getConf
      sc.contains("spark.cudf.memory.pageablePool.size") ||
        sc.contains("spark.cudf.memory.host.spillStorageSize")
    }
    // Even without coalescing, a regular exchange is already shared via stageCache.
    // Only an inline producer would be executed again in a later job. Consult Spark's
    // placement on a copy when running locally without coalescing; on a cluster,
    // EnablePipelinedShuffle marks duplicated exchanges non-pipelined before
    // DeferredHashExchange hides the duplicate, so check eligibility directly.
    lazy val inline = AQEEnablePipelinedShuffle(plan.clone()).collect {
      case s: ShuffleExchangeExec if s.pipelined => s.canonicalized
    }.toSet
    def fitsBoundedReplay(s: ShuffleExchangeExec): Boolean =
      strictAllowReplay ||
        (allowBoundedReplay &&
          RapidsPipelinedExchangeUtils.estimatedSubtreeBytes(s.child) <= replayCapBytes)
    def canReplay(s: ShuffleExchangeExec, allowBoundedCte: Boolean): Boolean =
      fitsBoundedReplay(s) &&
        (allowBoundedCte || !s.logicalLink.exists(_.getTagValue(
          EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE).contains(true))) &&
        ((allowBoundedReplay && PipelinedShuffleEligibility.enabled(plan, plan.conf)) ||
          inline(s.canonicalized))

    val sites = mutable.Map.empty[SparkPlan, mutable.ArrayBuffer[(ShuffleExchangeExec, Int)]]
    val deferredIds = mutable.Map.empty[Int, Int]
    val broadcasts = mutable.Map.empty[Int, Int]
    val aggregateParents = mutable.Map.empty[Int, Int]
    def visit(node: SparkPlan, scope: Int): Unit = node match {
      case d: DeferredHashExchange =>
        val s = d.exchange
        if (s.shuffleOrigin == ENSURE_REQUIREMENTS &&
            s.outputPartitioning.isInstanceOf[HashPartitioning] &&
            s.outputPartitioning.numPartitions > 1 && s.child.deterministic &&
            s.child.subqueriesAll.isEmpty &&
            !RapidsPipelinedExchangeUtils.hasIndeterminateAncestor(s.child)) {
          deferredIds(s.id) = d.id
          sites.getOrElseUpdate(s.canonicalized, mutable.ArrayBuffer.empty) += ((s, scope))
          if (s.child.isInstanceOf[HashAggregateExec]) aggregateParents(d.id) = scope
        }
        visit(d.child, d.id)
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
      case s: org.apache.spark.sql.execution.SortExec =>
        visit(s.child, s.id)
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
      case d: DeferredHashExchange =>
        val key = d.exchange.canonicalized
        occurrences(key) += 1
        if (window && !strictAllowReplay) cached += key
        count(d.child, window = false)
      case s: ShuffleExchangeExec =>
        val key = s.canonicalized
        occurrences(key) += 1
        if (window && !strictAllowReplay) cached += key
        count(s.child, window = false)
      case ReusedExchangeExec(_, s: ShuffleExchangeExec) => cached += s.canonicalized
      case other =>
        other.children.foreach(count(_, window || other.isInstanceOf[WindowExec]))
    }
    if (sites.valuesIterator.exists(_.size > 1)) count(plan, window = false)
    val selected = mutable.Map.empty[Int, Option[StreamingReplayOwner]]
    val execId = Option(plan.session)
      .map(_.sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY))
      .orNull
    val activeOwners = collectStageReplayOwners(plan, execId)
    if (activeOwners.nonEmpty) {
      sites.valuesIterator.filter(_.size == 1).foreach { group =>
        val (s, _) = group.head
        activeOwners.find(_.matchesActiveReplay(s, execId)).foreach { existing =>
          selected(s.id) = Some(existing)
        }
      }
    }
    val privateAggregates = sites.valuesIterator.filter(_.size == 1)
      .map(_.head._1.id).filter(aggregateParents.contains).toSet
    sites.valuesIterator.filter(_.size > 1).foreach { group =>
      val scopes = group.map(_._2).toSet
      val key = group.head._1.canonicalized
      val boundedPairCte = allowBoundedReplay && group.size == 2 && scopes.size == 2 &&
        !cached(key) && occurrences(key) == 2 && group.forall(site => fitsBoundedReplay(site._1))
      // A broadcast build completes before the result job. Never share between
      // two independently submitted AQE siblings: Spark forbids concurrent jobs.
      // When the probe aggregates again (HAVING with a scalar), keep its private
      // exchange inline too. Otherwise AQE can submit it concurrently with the build.
      val probe = if (group.size == 2 && scopes.size == 2 &&
          (strictAllowReplay || !group.exists(x => privateAggregates.contains(x._2)))) {
        scopes.find { p =>
          scopes.exists(b => b != p && broadcasts.get(b).exists { parent =>
            p == parent || (privateAggregates(p) && aggregateParents(p) == parent)
          })
        }.filter(_ => group.forall(site => canReplay(site._1, allowBoundedCte = boundedPairCte)))
      } else None
      val sequential = probe.isDefined
      val materializedTag = group.exists { case (s, _) =>
        s.logicalLink.exists(_.getTagValue(EnablePipelinedShuffle.MATERIALIZE_FOR_REUSE)
          .contains(true))
      }
      val complete = !cached(key) && (!materializedTag || (sequential && boundedPairCte)) &&
        occurrences(key) == group.size
      val multicast = scopes.size == 1 && !broadcasts.contains(scopes.head) &&
        (strictAllowReplay || group.size == 2)
      if (complete && (sequential || multicast)) {
        probe.filter(privateAggregates).filter(p => !scopes.exists(b =>
          broadcasts.get(b).contains(p))).foreach(p => selected(p) = None)
        val headSite = group.head._1
        val replay = Option.when(sequential)(
          new StreamingReplayOwner(
            Some(unpipelinedCanonical(headSite)), headSite.outputPartitioning.numPartitions))
        group.foreach { case (s, _) => selected(deferredIds.getOrElse(s.id, s.id)) = replay }
      }
    }
    // Scalar AQE plans are leaves, already prepared by InsertAdaptiveSparkPlan. Only
    // pair a single, independent global aggregate with its enclosing result job.
    // Spark waits for the scalar before submitting that job, not before building its RDD.
    val scalar = plan.subqueriesAll match {
      case Seq(sub @ SubqueryExec(_, aqe: AdaptiveSparkPlanExec, _)) if aqe.isSubquery &&
          !aqe.isFinalPlan && aqe.initialPlan.isInstanceOf[HashAggregateExec] &&
          aqe.initialPlan.outputPartitioning.numPartitions == 1 &&
          !aqe.initialPlan.exists(_.children.size > 1) &&
          aqe.initialPlan.subqueriesAll.isEmpty =>
        val inputs = aqe.initialPlan.collect {
          case d: DeferredHashExchange if d.outputPartitioning.numPartitions > 1 =>
            (d: SparkPlan, d.exchange, true)
          case s: ShuffleExchangeExec if s.outputPartitioning.numPartitions > 1 =>
            (s: SparkPlan, s, s.pipelined)
        }
        inputs match {
          case Seq((nodeInSub, input, wasPipe)) if wasPipe &&
              input.outputPartitioning.isInstanceOf[HashPartitioning] &&
              !aqe.context.stageCache.contains(input.canonicalized) =>
            sites.get(unpipelinedCanonical(input))
              .filter { g =>
                g.size == 1 && canReplay(g.head._1, allowBoundedCte = fitsBoundedReplay(g.head._1))
              }
              .map(g => (sub, aqe, nodeInSub, input, g.head._1))
          case _ => None
        }
      case _ => None
    }
    val paired = scalar.fold(plan) { case (sub, aqe, nodeInSub, input, outer) =>
      plan.transformAllExpressions {
        case expr: ScalarSubquery if expr.plan eq sub =>
          val replay = Some(
            new StreamingReplayOwner(
              Some(unpipelinedCanonical(outer)), outer.outputPartitioning.numPartitions))
          val prepared = aqe.initialPlan.transformUp {
            case p: SparkPlan if p eq nodeInSub => deferred(input, replay)
          }
          selected(deferredIds.getOrElse(outer.id, outer.id)) = replay
          expr.withNewPlan(sub.copy(child = aqe.copy(inputPlan = prepared)))
      }
    }
    if (selected.isEmpty) plan else paired.transformDown {
      case d: DeferredHashExchange if selected.contains(d.id) =>
        selected(d.id).foreach(d.setTagValue(owner, _))
        d
      case s: ShuffleExchangeExec if selected.contains(s.id) =>
        deferred(s, selected(s.id))
    }
  }

  def restore(plan: SparkPlan): SparkPlan = {
    val execId = Option(plan.session)
      .map(_.sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY))
      .orNull
    val activeOwners = collectStageReplayOwners(plan, execId)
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
      case s: ShuffleExchangeExec
          if activeOwners.nonEmpty &&
             replayOwner(s).isEmpty &&
             s.shuffleOrigin == ENSURE_REQUIREMENTS &&
             s.outputPartitioning.isInstanceOf[HashPartitioning] &&
             s.outputPartitioning.numPartitions > 1 =>
        activeOwners.find(_.matchesActiveReplay(s, execId)) match {
          case Some(existing) =>
            val piped = if (s.pipelined) s else s.withPipelinedShuffle
            piped.setTagValue(owner, existing)
            piped
          case None => s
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
