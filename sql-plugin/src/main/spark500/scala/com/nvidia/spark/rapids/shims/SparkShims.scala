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

import java.nio.ByteBuffer

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.jni.Histogram.PercentileInterpolation
import org.apache.parquet.ParquetReadOptions
import org.apache.parquet.bytes.{ByteBufferInputStream, BytesUtils}
import org.apache.parquet.format.Util
import org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.parquet.hadoop.metadata.ParquetMetadata
import org.apache.parquet.io.InputFile

import org.apache.spark.sql.catalyst.expressions.{Expression, GetJsonObject, JsonToStructs,
  NamedLambdaVariable, RegExpExtract, RegExpExtractAll, StringTranslate}
import org.apache.spark.sql.execution.{EmptyRelationExec, SparkPlan}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, GpuPipelinedShuffleResultExec, RapidsPipelinedExchangeUtils, StreamingStageGroupRecovery}

object SparkShimImpl extends Spark420PlusShims {
  // Native filtering already selected the row groups. Rebuilding these same defaults per
  // in-memory footer reparses Hadoop XML. Only share options, never streams or block metadata.
  private lazy val filteredFooterOptions = ParquetReadOptions.builder()
    .withMetadataFilter(ParquetMetadataConverter.NO_FILTER).build()

  override def readFilteredParquetFooter(file: InputFile): ParquetMetadata =
    withResource(file.newStream()) { stream =>
      def readFile(): ParquetMetadata =
        ParquetFileReader.readFooter(file, filteredFooterOptions, stream)

      val trailer = file.getLength - Integer.BYTES - MAGIC.length
      val length = trailer - MAGIC.length
      val footerOnly = length > 0 && length <= Int.MaxValue && {
        stream.seek(trailer)
        val encodedLength = BytesUtils.readIntLittleEndian(stream)
        val magic = new Array[Byte](MAGIC.length)
        stream.readFully(magic)
        encodedLength == length && java.util.Arrays.equals(magic, MAGIC)
      }
      if (!footerOnly) {
        readFile()
      } else {
        stream.seek(MAGIC.length)
        val bytes = new Array[Byte](length.toInt)
        stream.readFully(bytes)
        val metadata = Util.readFileMetaData(ByteBufferInputStream.wrap(ByteBuffer.wrap(bytes)))
        if (metadata.isSetEncryption_algorithm) {
          readFile()
        } else {
          new ParquetMetadataConverter(filteredFooterOptions).fromParquetMetadata(metadata)
        }
      }
    }

  override protected def isBridgeCloneSafeStatefulExpression(expr: Expression): Boolean =
    expr match {
      case _: GetJsonObject | _: JsonToStructs | _: RegExpExtract | _: RegExpExtractAll |
          _: StringTranslate => true
      case _ => super.isBridgeCloneSafeStatefulExpression(expr)
    }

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

  override def prepareAqeQueryStagePrep(plan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.prepareAqeQueryStagePrep(plan)
  }

  override def requiresBroadcastPayload(build: BroadcastExchangeExec): Boolean =
    RapidsPipelinedExchangeUtils.requiresBroadcastPayload(build)

  override def applyPostOverrideShimRules(
      originalPlan: SparkPlan,
      convertedPlan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.rewirePipelinedReusedExchanges(originalPlan, convertedPlan)
  }

  override def applyPostShimPlanRules(plan: SparkPlan): SparkPlan = {
    RapidsPipelinedExchangeUtils.finalizePipelinedPlan(super.applyPostShimPlanRules(plan))
  }

  override def collectBroadcastInput[T](plan: SparkPlan)(collect: SparkPlan => T): T =
    StreamingStageGroupRecovery.run(plan)(collect)

  override def runColumnarWriteWithRecovery[T](plan: SparkPlan)(write: SparkPlan => T): T = {
    def resolveFinal(p: SparkPlan): SparkPlan = p match {
      case aqe: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec =>
        resolveFinal(aqe.finalPhysicalPlan)
      case rqs: org.apache.spark.sql.execution.adaptive.ResultQueryStageExec =>
        rqs.plan
      case other => other
    }
    StreamingStageGroupRecovery.run(resolveFinal(plan))(write)
  }

  override def applyShimLogicalPlanMerging(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    RapidsPipelinedExchangeUtils.applySafeSubplanMerging(plan)
  }

  override def applyShimPostHocResolutionRule(
      plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan)
    : org.apache.spark.sql.catalyst.plans.logical.LogicalPlan = {
    RapidsPipelinedExchangeUtils.applySharedFactCTEMaterialization(plan)
  }

  override def skipAssertIsOnTheGpu(plan: SparkPlan): Boolean = plan match {
    case _: GpuPipelinedShuffleResultExec | _: EmptyRelationExec => true
    case _ => super.skipAssertIsOnTheGpu(plan)
  }
}
