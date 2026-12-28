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

import scala.jdk.CollectionConverters._
import scala.language.existentials
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.ParquetFooterStatsRule
import org.apache.hadoop.fs.Path
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute}
import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, Final, Max, Min, Partial, Sum}
import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
import org.apache.spark.sql.execution.{FileSourceScanExec, FilterExec, ProjectExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.datasources.InMemoryFileIndex
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types.{IntegerType, LongType}

/** Apply HAVING before exchanging groups when no key can occur in two scan tasks. */
private[sql] object DisjointParquetAggregation {
  private def scanOf(node: SparkPlan): Option[FileSourceScanExec] = node match {
    case scan: FileSourceScanExec => Some(scan)
    case FilterExec(_, child) => scanOf(child)
    case ProjectExec(cols, child) if cols.forall(_.isInstanceOf[Attribute]) => scanOf(child)
    case _ => None
  }

  // Spark assigns an entire Parquet row group to one split. Check every footer, not
  // sampled statistics. Require the exact signed type and reject unknown null counts.
  private def disjoint(scan: FileSourceScanExec, key: Attribute): Boolean = {
    val fs = scan.relation
    if (fs.fileFormat.getClass != classOf[ParquetFileFormat] ||
        !fs.location.isInstanceOf[InMemoryFileIndex] || fs.partitionSchema.nonEmpty ||
        !scan.outputSet.contains(key) || scan.conf.parquetFieldIdReadEnabled ||
        (key.dataType != LongType && key.dataType != IntegerType)) {
      false
    } else {
      val roots = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
      val files = fs.location.inputFiles
      if (roots.isEmpty || files.isEmpty) {
        false
      } else {
        val rootKey =
          s"$roots#${fs.location.sizeInBytes}#${scala.util.hashing.MurmurHash3.arrayHash(files)}"
        ParquetFooterStatsRule.lookupOrComputeDisjoint((rootKey, key.name, key.dataType)) {
          try {
            val expected = if (key.dataType == LongType) PrimitiveTypeName.INT64
              else PrimitiveTypeName.INT32
            val conf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
            val ranges = new java.util.concurrent.ConcurrentLinkedQueue[(Long, Long)]()
            val valid = files.nonEmpty && files.forall(_.startsWith("file:")) &&
              java.util.Arrays.stream(files).parallel().allMatch { uri =>
                val footer = ParquetFooterStatsRule.getOrReadCachedFooter(new Path(uri), conf)
                val fields = footer.getFileMetaData.getSchema.getFields.asScala
                  .filter(_.getName.equalsIgnoreCase(key.name))
                fields.size == 1 && fields.head.getName == key.name && fields.head.isPrimitive &&
                  fields.head.asPrimitiveType().getPrimitiveTypeName == expected &&
                  fields.head.getLogicalTypeAnnotation == null &&
                  footer.getBlocks.asScala.forall { block =>
                    val col = block.getColumns.asScala.find(_.getPath.toArray.sameElements(
                      Array(key.name)))
                    col.exists { c =>
                      val stats = c.getStatistics
                      stats != null && stats.hasNonNullValue && stats.isNumNullsSet &&
                        stats.getNumNulls == 0L && c.getValueCount == block.getRowCount &&
                        ranges.add((stats.genericGetMin.asInstanceOf[Number].longValue(),
                          stats.genericGetMax.asInstanceOf[Number].longValue()))
                    }
                  }
              }
            valid && ranges.size() > 1 && {
              val sorted = ranges.asScala.toArray.sortBy(_._1)
              sorted.indices.forall { i =>
                sorted(i)._1 <= sorted(i)._2 && (i == 0 || sorted(i - 1)._2 < sorted(i)._1)
              }
            }
          } catch {
            case NonFatal(_) => false
          }
        }
      }
    }
  }

  private def moveExchange(root: SparkPlan, filter: FilterExec): SparkPlan = {
    filter.child match {
      case agg: HashAggregateExec if !agg.isStreaming && filter.condition.deterministic &&
          root.logicalLink.isDefined && agg.aggregateExpressions.nonEmpty &&
          agg.aggregateExpressions.forall { a =>
            a.mode == Final && !a.isDistinct && (a.aggregateFunction match {
              case _: Min | _: Max | _: Count | _: Sum => true
              case _ => false
            })
          } =>
        (agg.groupingExpressions, agg.child) match {
          case (Seq(key: Attribute), shuffle @ ShuffleExchangeExec(
              HashPartitioning(Seq(partitionKey), _), partial: HashAggregateExec,
              ENSURE_REQUIREMENTS, _, _))
              if key == partitionKey && root.outputSet.contains(key) &&
                partial.groupingExpressions == Seq(key) &&
                partial.aggregateExpressions.forall(_.mode == Partial) &&
                scanOf(partial.child).exists(disjoint(_, key)) =>
            // Retain the final merge since multiple batches in a task can contain
            // the same key. Preserve the original distribution for downstream joins.
            val local = agg.copy(requiredChildDistributionExpressions = None, child = partial)
            val filtered = filter.copy(child = local)
            val child = if (root eq filter) filtered else root.withNewChildren(Seq(filtered))
            val moved = shuffle.copy(child = child)
            root.logicalLink.foreach(moved.setLogicalLink)
            moved
          case _ => root
        }
      case _ => root
    }
  }

  def apply(plan: SparkPlan): SparkPlan = plan.transformDown {
    // Drop buffers used only by HAVING before the shuffle, if the key survives.
    case p @ ProjectExec(cols, filter: FilterExec) if cols.forall {
        case _: Attribute | Alias(_: Attribute, _) => true
        case _ => false
      } => moveExchange(p, filter)
    case filter: FilterExec => moveExchange(filter, filter)
  }
}
