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

import com.nvidia.spark.rapids.GpuDeviceManager

import org.apache.spark.SparkContext
import org.apache.spark.sql.catalyst.expressions.{Attribute, SortOrder}
import org.apache.spark.sql.catalyst.optimizer.JoinSelectionHelper
import org.apache.spark.sql.catalyst.planning.ExtractEquiJoinKeys
import org.apache.spark.sql.catalyst.plans.logical._
import org.apache.spark.sql.catalyst.rules.Rule

/** AQE only. Use the smallest registered executor pool, never the sum across GPUs. */
private[shims] object GpuRuntimeBroadcast extends Rule[LogicalPlan] with JoinSelectionHelper {
  private val MaxBuild = 1536L << 20
  private val PoolDivisor = 32L

  private[shims] def fits(build: BigInt, probe: BigInt, pool: Long): Boolean =
    build > 0 && build <= math.min(MaxBuild, pool / PoolDivisor) &&
      probe < Long.MaxValue && build * 8 < probe

  // AQE may retain a logical repartition above the already shuffled build.
  // A broadcast consumes the entire input and supersedes that distribution.
  // Drop only a simple attribute repartition, never an expression that can
  // fail or a transformation that could change the measured size.
  private def broadcastInput(plan: LogicalPlan): LogicalPlan = plan match {
    case r: RepartitionByExpression if r.partitionExpressions.forall {
      case _: Attribute => true
      case order: SortOrder => order.child.isInstanceOf[Attribute]
      case _ => false
    } => r.child
    case _ => plan
  }

  private def eligible(
      build: LogicalPlan,
      probe: LogicalPlan,
      pool: Long,
      explicitCap: Option[Long]): Boolean =
    build match {
      case stage: LogicalQueryStage if stage.isDirectStage && stage.isMaterialized &&
          stage.stats.isRuntime &&
          explicitCap.forall(cap => stage.stats.sizeInBytes <= BigInt(cap)) =>
        val hasUnknownLeaf = probe.exists {
          case l: LeafNode => l.stats.sizeInBytes >= BigInt(Long.MaxValue)
          case _ => false
        }
        val probeBytes = if (hasUnknownLeaf || stage.stats.sizeInBytes > (384L << 20)) {
          probe.stats.sizeInBytes
        } else {
          probe.stats.sizeInBytes.min(BigInt(Long.MaxValue - 1L))
        }
        fits(stage.stats.sizeInBytes, probeBytes, pool)
      case _ => false
    }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    lazy val pool = RapidsPipelinedShuffleInternalManager.streamingStageGroupCapacity
      .map(_._1).getOrElse {
        // In-process shuffle has no remote executor registration. Use the local
        // executor pool only when the driver itself runs all tasks.
        if (SparkContext.getActive.exists(_.isLocal)) GpuDeviceManager.getMemorySize else 0L
      }
    withPool(plan, pool)
  }

  private[shims] def withPool(plan: LogicalPlan, pool: => Long): LogicalPlan = {
    val broadcast = Some(HintInfo(strategy = Some(BROADCAST)))
    val explicitAdaptiveThreshold =
      conf.getConf(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
    plan.transformUp {
      case j: Join if j.hint == JoinHint.NONE && !j.isStreaming &&
          explicitAdaptiveThreshold.getOrElse(conf.autoBroadcastJoinThreshold) >= 0 && pool > 0 &&
          ExtractEquiJoinKeys.unapply(j).isDefined =>
        val right = broadcastInput(j.right)
        val left = broadcastInput(j.left)
        if (canBuildBroadcastRight(j.joinType) &&
            eligible(right, j.left, pool, explicitAdaptiveThreshold)) {
          j.copy(right = right, hint = JoinHint(None, broadcast))
        } else if (canBuildBroadcastLeft(j.joinType) &&
            eligible(left, j.right, pool, explicitAdaptiveThreshold)) {
          j.copy(left = left, hint = JoinHint(broadcast, None))
        } else j
    }
  }
}
