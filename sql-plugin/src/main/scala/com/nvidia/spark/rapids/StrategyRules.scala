/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.delta.DeltaProvider

import org.apache.spark.sql.catalyst.expressions.{And, Attribute, EqualTo, Expression}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
import org.apache.spark.sql.catalyst.plans.logical.{Join, JoinHint, LogicalPlan, Project}
import org.apache.spark.sql.execution.{SparkPlan, SparkStrategy}
import org.apache.spark.sql.rapids.shims.PipelinedShuffleShims

/**
 * Provides a Strategy that can implement rules for translating
 * custom logical plan nodes to physical plan nodes.
 * @note This is instantiated via reflection from ShimLoader.
 */
class StrategyRules extends SparkStrategy {

  private def earlyMembership(plan: LogicalPlan, conf: => RapidsConf): Seq[SparkPlan] = {
    def equiKeys(e: Expression, join: Join): Boolean = e match {
      case And(l, r) => equiKeys(l, join) && equiKeys(r, join)
      case EqualTo(a: Attribute, b: Attribute) =>
        (join.left.outputSet.contains(a) && join.right.outputSet.contains(b)) ||
          (join.left.outputSet.contains(b) && join.right.outputSet.contains(a))
      case _ => false
    }

    plan match {
      case semi @ Join(p @ Project(cols, j @ Join(left, _, Inner, Some(keys: And), JoinHint.NONE)),
          dim, LeftSemi, Some(EqualTo(probe: Attribute, build: Attribute)), JoinHint.NONE)
          if cols.forall(_.isInstanceOf[Attribute]) && left.outputSet.contains(probe) &&
            dim.outputSet.contains(build) && left.outputSet.intersect(dim.outputSet).isEmpty &&
            equiKeys(keys, j) && keys.references.contains(probe) &&
            PipelinedShuffleShims.isUcxPipelinedShuffleAvailable(conf) &&
            plan.conf.adaptiveExecutionEnabled && !plan.isStreaming && plan.deterministic &&
            dim.stats.sizeInBytes <= plan.conf.autoBroadcastJoinThreshold =>
        // A late membership filter on a composite join key can reject rows before
        // the fact shuffle. Plan the new tree so AQE sees the filtered input.
        Seq(planLater(p.copy(child = j.copy(left = semi.copy(left = left)))))
      case _ => Nil
    }
  }

  private lazy val strategies: Seq[SparkStrategy] = {
    // Currently we only have custom plan nodes that originate from
    // DeltaLake, but if we add other custom plan nodes later
    // their strategies can be appended here.
    DeltaProvider().getStrategyRules
  }

  override def apply(plan: LogicalPlan): Seq[SparkPlan] = {
    // Spark tries this strategy on every logical node. Only the UCX checks on
    // matching joins need a snapshot of the full session configuration.
    val sqlConf = plan.conf
    if (RapidsConf.SQL_ENABLED.get(sqlConf) && RapidsConf.SQL_MODE.get(sqlConf) == "executeongpu") {
      lazy val rapidsConf = new RapidsConf(sqlConf)
      // Using view since the strategies are first fit.
      strategies.view.map(_(plan)).find(_.nonEmpty).getOrElse {
        PipelinedShuffleShims.compressSumJoin(plan, rapidsConf) match {
          case Some(weighted) => Seq(planLater(weighted))
          case None => earlyMembership(plan, rapidsConf)
        }
      }
    } else {
      Nil
    }
  }
}
