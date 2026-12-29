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

import com.nvidia.spark.rapids.ReassociateCoKeyedThreeWayInnerJoinRule
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, AttributeReference, EqualTo, Literal}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Count, Final, Partial}
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.{Join, JoinHint, LeafNode, LocalRelation, Project, Statistics}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, SinglePartition}
import org.apache.spark.sql.execution.LeafExecNode
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, RapidsPipelinedExchangeUtils, ShuffleExchangeExec}
import org.apache.spark.sql.types.LongType

class GpuWindowAndLeftOuterCountPlanSuite extends AnyFunSuite {
  private case class SizedDummyLogical(output: Seq[Attribute], bytes: Long) extends LeafNode {
    override def computeStats(): Statistics = Statistics(sizeInBytes = BigInt(bytes))
  }
  private case class SizedDummyExec(output: Seq[Attribute]) extends LeafExecNode {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException()
  }

  test("coalesceSmallAggregateStages bounds count-histogram shuffle width via triangular bound") {
    val custKey = AttributeReference("c_key", LongType, nullable = false)()
    val ordKey = AttributeReference("o_ckey", LongType, nullable = true)()
    val countFn = Count(Seq(ordKey))
    val finalCntExpr = AggregateExpression(countFn, Final, isDistinct = false)
    val cCountAlias = Alias(finalCntExpr, "c_count")()
    val cCountAttr = cCountAlias.toAttribute

    val leafExec = SizedDummyExec(Seq(custKey, ordKey))
    leafExec.setLogicalLink(SizedDummyLogical(Seq(custKey, ordKey), 256L << 20))
    val innerAgg = HashAggregateExec(
      requiredChildDistributionExpressions = Some(Seq(custKey)),
      isStreaming = false,
      numShufflePartitions = None,
      groupingExpressions = Seq(custKey),
      aggregateExpressions = Seq(finalCntExpr),
      aggregateAttributes = Seq(cCountAttr),
      initialInputBufferOffset = 0,
      resultExpressions = Seq(cCountAlias),
      child = leafExec)
    innerAgg.setLogicalLink(SizedDummyLogical(Seq(cCountAttr), 256L << 20))

    val freqFn = Count(Seq(Literal(1)))
    val partFreqExpr = AggregateExpression(freqFn, Partial, isDistinct = false)
    val finFreqExpr = AggregateExpression(freqFn, Final, isDistinct = false)
    val freqAlias = Alias(finFreqExpr, "custdist")()

    val partialHist = HashAggregateExec(
      requiredChildDistributionExpressions = None,
      isStreaming = false,
      numShufflePartitions = None,
      groupingExpressions = Seq(cCountAttr),
      aggregateExpressions = Seq(partFreqExpr),
      aggregateAttributes = freqFn.aggBufferAttributes,
      initialInputBufferOffset = 0,
      resultExpressions = cCountAttr +: freqFn.aggBufferAttributes,
      child = innerAgg)

    val histEx = ShuffleExchangeExec(
      HashPartitioning(Seq(cCountAttr), 28),
      partialHist,
      ENSURE_REQUIREMENTS,
      None,
      pipelined = true)

    val finalHist = HashAggregateExec(
      requiredChildDistributionExpressions = Some(Seq(cCountAttr)),
      isStreaming = false,
      numShufflePartitions = None,
      groupingExpressions = Seq(cCountAttr),
      aggregateExpressions = Seq(finFreqExpr),
      aggregateAttributes = Seq(freqAlias.toAttribute),
      initialInputBufferOffset = 1,
      resultExpressions = Seq(cCountAttr, freqAlias),
      child = histEx)

    val rootEx = ShuffleExchangeExec(
      SinglePartition, finalHist, ENSURE_REQUIREMENTS, None, pipelined = true)

    val resized = RapidsPipelinedExchangeUtils.coalesceSmallAggregateStages(rootEx)
    val innerWidths = resized.collect {
      case ShuffleExchangeExec(hp: HashPartitioning, _, _, _, _) => hp.numPartitions
    }
    assert(innerWidths == Seq(1))
  }

  test("ReassociateCoKeyedThreeWayInnerJoinRule skips single-key low-cardinality joins") {
    val ak = AttributeReference("ak", LongType, nullable = false)()
    val bk = AttributeReference("bk", LongType, nullable = false)()
    val ck = AttributeReference("ck", LongType, nullable = false)()
    val a = LocalRelation(ak)
    val b = LocalRelation(bk)
    val c = LocalRelation(ck)
    val singleKeyJoin = Join(
      Project(Seq(ak, bk), Join(a, b, Inner, Some(EqualTo(ak, bk)), JoinHint.NONE)),
      c,
      Inner,
      Some(EqualTo(ak, ck)),
      JoinHint.NONE)
    assert(ReassociateCoKeyedThreeWayInnerJoinRule(singleKeyJoin) eq singleKeyJoin)

    val a2 = AttributeReference("a2", LongType, nullable = false)()
    val b2 = AttributeReference("b2", LongType, nullable = false)()
    val c2 = AttributeReference("c2", LongType, nullable = false)()
    val twoKeyLocal = Join(
      Project(
        Seq(ak, a2, bk, b2),
        Join(
          LocalRelation(ak, a2),
          LocalRelation(bk, b2),
          Inner,
          Some(And(EqualTo(ak, bk), EqualTo(a2, b2))),
          JoinHint.NONE)),
      LocalRelation(ck, c2),
      Inner,
      Some(And(EqualTo(ak, ck), EqualTo(a2, c2))),
      JoinHint.NONE)
    assert(ReassociateCoKeyedThreeWayInnerJoinRule(twoKeyLocal) eq twoKeyLocal)
  }
}
