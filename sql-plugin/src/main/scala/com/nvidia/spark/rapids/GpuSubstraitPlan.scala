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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.jni.{ExceptionWithRowIndex, NativeSubstraitExpr}

import org.apache.spark.TaskContext
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Serialize before tiering. Only the bytes and output types cross the task boundary. */
private[rapids] object GpuSubstraitPlan {
  def prepare(roots: Seq[Expression], input: Seq[Attribute], conf: SQLConf,
      filter: Boolean): Option[GpuSubstraitPlan] = {
    if (!RapidsConf.ENABLE_NATIVE_EXPRESSIONS.get(conf) ||
        roots.forall(_.isInstanceOf[Attribute])) {
      None
    } else {
      GpuSubstraitExpressionSerializer.serialize(roots, input).map { bytes =>
        val types = if (filter) input.map(_.dataType) else roots.map(_.dataType)
        new GpuSubstraitPlan(bytes, types.toArray, filter)
      }
    }
  }
}

private[rapids] class GpuSubstraitPlan(
    bytes: Array[Byte],
    types: Array[DataType],
    filter: Boolean) extends Serializable {

  // Instantiate inside mapPartitions. Delay compilation until a nonempty iterator
  // has acquired the GPU and entered the existing retry scope.
  def forPartition(fallback: GpuTieredProject): GpuTieredProject = {
    new GpuTieredProject(fallback.exprTiers) {
      private lazy val compiled = {
        if (NativeSubstraitExpr.checkSupported(bytes)) {
          Some(closeOnExcept(NativeSubstraitExpr.compile(bytes)) { plan =>
            onTaskCompletion(TaskContext.get()) { plan.close() }
            plan
          })
        } else {
          None
        }
      }

      private def evaluate(batch: ColumnarBatch)(original: => ColumnarBatch): ColumnarBatch =
        compiled match {
          case None => original
          case Some(plan) =>
            val columns = GpuColumnVector.extractBases(batch)
            try {
              val result = if (filter) plan.filter(columns: _*) else plan.execute(columns: _*)
              withResource(result)(GpuColumnVector.from(_, types))
            } catch {
              // Replay only a failing batch to produce Spark's precise error class,
              // expression context and message. All admitted expressions are deterministic.
              case _: ExceptionWithRowIndex => original
            }
        }

      override def project(batch: ColumnarBatch): ColumnarBatch =
        evaluate(batch)(fallback.project(batch))

      override def filterBatch(batch: ColumnarBatch): ColumnarBatch =
        evaluate(batch)(GpuFilter(batch, fallback))
    }
  }
}
