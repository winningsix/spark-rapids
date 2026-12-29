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
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.jni.Histogram.PercentileInterpolation

import org.apache.spark.sql.catalyst.expressions.{EvalMode, Expression, GetJsonObject, JsonToStructs,
  NamedLambdaVariable, RegExpExtract, RegExpExtractAll, StringTranslate}
import org.apache.spark.sql.catalyst.expressions.aggregate.Sum
import org.apache.spark.sql.execution.{EmptyRelationExec, SparkPlan}
import org.apache.spark.sql.execution.exchange.{GpuPipelinedShuffleResultExec, RapidsPipelinedExchangeUtils}

object SparkShimImpl extends Spark420PlusShims {
  override protected def isBridgeCloneSafeStatefulExpression(expr: Expression): Boolean =
    expr match {
      case _: GetJsonObject | _: JsonToStructs | _: RegExpExtract | _: RegExpExtractAll |
          _: StringTranslate => true
      case _ => super.isBridgeCloneSafeStatefulExpression(expr)
    }

  // A planned sum can have an explicit evaluation mode independent of the session.
  override def sumFailOnError(sum: Sum): Boolean = sum.evalContext.evalMode == EvalMode.ANSI

  override def canonicalizeArraySortComparator(expr: Expression): Expression = {
    // Spark 5 stores mutable evaluator state in NamedLambdaVariable's case-class value field.
    // Replace it with the stateless attribute before comparing comparator trees.
    expr.transformUp {
      case variable: NamedLambdaVariable => variable.toAttribute
    }.canonicalized
  }

  // SPARK-57982 changed exact percentile to scale the delta between adjacent endpoints.
  override def exactPercentileInterpolation: PercentileInterpolation =
    PercentileInterpolation.ENDPOINT_DELTA

  override def applyShimPlanRules(plan: SparkPlan, conf: RapidsConf): SparkPlan = {
    val base = super.applyShimPlanRules(plan, conf)
    RapidsPipelinedExchangeUtils.applyPreOverridePlanRules(base)
  }

  override def prepareBroadcastKeyDomains(
      mode: org.apache.spark.sql.catalyst.plans.physical.BroadcastMode,
      batch: org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch)
      : Unit = RapidsPipelinedExchangeUtils.prepareBroadcastKeyDomains(mode, batch)

  override def prepareAqeQueryStagePrep(plan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.prepareAqeQueryStagePrep(plan)
  }

  override def applyPostOverrideShimRules(
      originalPlan: SparkPlan,
      convertedPlan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.rewirePipelinedReusedExchanges(originalPlan, convertedPlan)
  }

  override def applyPostShimPlanRules(plan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.finalizePipelinedPlan(super.applyPostShimPlanRules(plan))
  }

  override def applyShimLogicalPlanMerging(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    RapidsPipelinedExchangeUtils.applySafeSubplanMerging(plan)
  }

  override def applyShimPostHocResolutionRule(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    val pruned = RapidsPipelinedExchangeUtils.pruneBoundedDistinctSets(plan)
    val grouped = RapidsPipelinedExchangeUtils.groupIndependentSets(pruned)
    RapidsPipelinedExchangeUtils.applySharedFactCTEMaterialization(grouped)
  }

  override def skipAssertIsOnTheGpu(plan: SparkPlan): Boolean = plan match {
    case _: GpuPipelinedShuffleResultExec | _: EmptyRelationExec => true
    case _ => super.skipAssertIsOnTheGpu(plan)
  }

  override def warmupDriverOverrides(): Unit = {
    RapidsPipelinedExchangeUtils.warmupDriverOverrides()
  }

  override def warmupSessionPlan(session: org.apache.spark.sql.SparkSession): Unit = {
    RapidsPipelinedExchangeUtils.warmupSessionPlan(session)
  }
}
