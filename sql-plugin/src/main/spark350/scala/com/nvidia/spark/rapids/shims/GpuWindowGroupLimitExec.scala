/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import ai.rapids.cudf
import ai.rapids.cudf.GroupByOptions
import com.nvidia.spark.rapids.{BaseExprMeta, BatchesToCoalesce, CloseableHolder, ConcatAndConsumeAll, DataFromReplacementRule, GpuBindReferences, GpuBoundReference, GpuColumnVector, GpuExec, GpuExpression, GpuMetric, GpuOverrides, GpuProjectExec, GpuSorter, GpuSortExec, NoopMetric, OutOfCoreSort, RapidsConf, RapidsMeta, SortUtils, SparkPlanMeta, SpillableColumnarBatch, SpillPriorities}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, withRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM
import com.nvidia.spark.rapids.window.{GpuDenseRank, GpuRank, GpuRowNumber}

import org.apache.spark.internal.Logging
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Ascending, Attribute, AttributeReference, DenseRank, Descending, EqualTo, Expression, GreaterThan, GreaterThanOrEqual, LessThan, LessThanOrEqual, Literal, NamedExpression, NullsLast, Rank, RowNumber, SortOrder, WindowExpression, WindowSpecDefinition}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{FilterExec, SortExec, SparkPlan}
import org.apache.spark.sql.execution.window.{Final, Partial, WindowExec, WindowGroupLimitExec, WindowGroupLimitMode}
import org.apache.spark.sql.vectorized.ColumnarBatch

sealed trait RankFunctionType
case object RankFunction extends RankFunctionType
case object DenseRankFunction extends RankFunctionType
case object RowNumberFunction extends RankFunctionType

class GpuWindowGroupLimitExecMeta(limitExec: WindowGroupLimitExec,
                                  conf: RapidsConf,
                                  parent: Option[RapidsMeta[_, _, _]],
                                  rule: DataFromReplacementRule)
    extends SparkPlanMeta[WindowGroupLimitExec](limitExec, conf, parent, rule) {

  private val partitionSpec: Seq[BaseExprMeta[Expression]] =
    limitExec.partitionSpec.map(GpuOverrides.wrapExpr(_, conf, Some(this)))

  private val orderSpec: Seq[BaseExprMeta[SortOrder]] =
    limitExec.orderSpec.map(GpuOverrides.wrapExpr(_, conf, Some(this)))

  private val rankFunction = GpuOverrides.wrapExpr(limitExec.rankLikeFunction, conf, Some(this))

  private val optimizePartial = limitExec.mode == Partial && conf.isWindowGroupLimitOptEnabled
  private val windowOrder = limitExec.partitionSpec.map(SortOrder(_, Ascending)) ++
    limitExec.orderSpec

  // EnsureRequirements has already run. Only undo its matching local sort, not a global
  // sort (which also provides distribution) or a stronger user-specified ordering.
  private def inputPlan: SparkPlanMeta[SparkPlan] = wrapped.child match {
    case s: SortExec if optimizePartial && !s.global && s.sortOrder == windowOrder &&
        childPlans.head.canThisBeReplaced => childPlans.head.childPlans.head
    case _ => childPlans.head
  }

  override def tagPlanForGpu(): Unit = {
    wrapped.rankLikeFunction match {
      case DenseRank(_) =>
      case Rank(_) =>
      case RowNumber() =>
      case _ => willNotWorkOnGpu("Only rank, dense_rank and row_number are " +
                                 "currently supported for window group limits")
    }

    wrapped.mode match {
      case Partial if optimizePartial =>
        val child = inputPlan
        if (!windowOrder.forall(_.deterministic) ||
            child.wrapped.logicalLink.flatMap(_.stats.rowCount).exists(_ <= wrapped.limit)) {
          shouldBeRemoved("Partial WindowGroupLimit needs deterministic keys and more than K rows")
          if (child ne childPlans.head) {
            childPlans.head.shouldBeRemoved("Partial WindowGroupLimit was removed")
          }
        }
      case Partial =>
      case Final =>
        // Check if this Final limit is redundant because it will be followed by
        // a WindowExec + FilterExec that does the same work
        if (conf.isWindowGroupLimitOptEnabled && isFinalLimitRedundant) {
          shouldBeRemoved("redundant Final WindowGroupLimit: subsequent WindowExec and " +
            "FilterExec will perform the same rank computation and filtering")
        }
      case _ => willNotWorkOnGpu("Unsupported WindowGroupLimitMode: " +
                                 s"${wrapped.mode.getClass.getName}")
    }
  }

  /**
   * Helper method to check if two sequences of expressions are semantically equal.
   */
  private def specsMatchSemantically[T <: Expression](
      left: Seq[T],
      right: Seq[T]): Boolean = {
    left.length == right.length &&
    left.zip(right).forall { case (l, r) => l.semanticEquals(r) }
  }

  /**
   * Helper method to find a parent plan of a specific type in the plan hierarchy.
   */
  private def findParentOfType[T <: SparkPlan : Manifest]: Option[T] = {
    parent.flatMap { p =>
      p.wrapped match {
        case plan: T => Some(plan)
        case _ => None
      }
    }
  }

  /**
   * Helper method to find a grandparent plan of a specific type in the plan hierarchy.
   */
  private def findGrandparentOfType[T <: SparkPlan : Manifest]: Option[T] = {
    parent.flatMap(_.parent).flatMap { gp =>
      gp.wrapped match {
        case plan: T => Some(plan)
        case _ => None
      }
    }
  }

  /**
   * Checks if both partition and order specs match semantically.
   */
  private def specsMatchCompletely(windowExec: WindowExec): Boolean = {
    specsMatchSemantically(windowExec.partitionSpec, limitExec.partitionSpec) &&
    specsMatchSemantically(windowExec.orderSpec, limitExec.orderSpec)
  }

  /**
   * Checks if this Final WindowGroupLimitExec is redundant.
   *
   * The Final limit is redundant when:
   * 1. The parent is a WindowExec that computes the same rank function with same specs
   * 2. The grandparent is a FilterExec that filters on the rank result
   *
   * When both conditions are met, the WindowExec + FilterExec will do the same
   * rank computation and filtering that this Final limit would do, making this
   * operator a no-op that we can skip.
   */
  private def isFinalLimitRedundant: Boolean = {
    findParentOfType[WindowExec] match {
      case Some(windowExec) => checkWindowExecRedundancy(windowExec)
      case None => false
    }
  }

  /**
   * Checks if the given WindowExec makes this Final limit redundant.
   * This is broken out as a separate method for clarity and to allow early returns.
   */
  private def checkWindowExecRedundancy(windowExec: WindowExec): Boolean = {
    // Check if WindowExec has matching partition and order specs
    if (!specsMatchCompletely(windowExec)) {
      return false
    }

    // Find the matching rank expression once and cache it
    val matchingRankExprOpt = findMatchingRankExpression(windowExec)
    if (matchingRankExprOpt.isEmpty) {
      return false
    }

    // Check if grandparent is a FilterExec
    val grandparentFilterOpt = findGrandparentOfType[FilterExec]
    if (grandparentFilterOpt.isEmpty) {
      return false
    }

    // For the optimization to be safe, we need a FilterExec as grandparent
    // The filter should reference the rank output and enforce the limit
    val (rankExprId, _) = matchingRankExprOpt.get
    WindowGroupLimitFilterMatcher.filterIsAtLeastAsRestrictive(
      grandparentFilterOpt.get.condition, rankExprId, limitExec.limit)
  }

  /**
   * Finds a window expression in the WindowExec that matches the rank function
   * in this WindowGroupLimitExec.
   *
   * Uses reflection to access WindowExec's window expressions because different Spark
   * versions use different method names:
   * - Apache Spark versions (3.5.0, 4.0.0, etc.) use `windowExpression`
   * - Databricks runtimes use `projectList`
   *
   * This shim covers both Apache Spark and Databricks versions, so reflection is
   * necessary to handle both cases. This follows the same pattern as
   * GpuWindowExecMeta.getWindowExpression.
   *
   * @return Option of (expression id, rank function type) if found
   */
  private def findMatchingRankExpression(windowExec: WindowExec): 
      Option[(Long, Expression)] = {
    // Get window expressions from WindowExec via reflection
    val windowExprs = try {
      // Apache Spark versions use windowExpression
      val method = windowExec.getClass.getMethod("windowExpression")
      method.invoke(windowExec).asInstanceOf[Seq[NamedExpression]]
    } catch {
      case _: NoSuchMethodException =>
        try {
          // Databricks versions use projectList
          val method = windowExec.getClass.getMethod("projectList")
          method.invoke(windowExec).asInstanceOf[Seq[NamedExpression]]
        } catch {
          case _: NoSuchMethodException => return None
        }
    }

    // Find window expression with matching rank function
    windowExprs.collectFirst {
      case alias @ Alias(WindowExpression(rankFunc, spec: WindowSpecDefinition), _)
          if matchesRankFunction(rankFunc) && matchesWindowSpec(spec) =>
        (alias.exprId.id, rankFunc)
    }
  }

  /**
   * Checks if the given expression matches the rank function type in this limit.
   */
  private def matchesRankFunction(expr: Expression): Boolean = {
    (expr, limitExec.rankLikeFunction) match {
      case (_: Rank, _: Rank) => true
      case (_: DenseRank, _: DenseRank) => true
      case (_: RowNumber, _: RowNumber) => true
      case _ => false
    }
  }

  /**
   * Checks if the window spec matches the partition and order specs of this limit.
   */
  private def matchesWindowSpec(spec: WindowSpecDefinition): Boolean = {
    specsMatchSemantically(spec.partitionSpec, limitExec.partitionSpec) &&
    specsMatchSemantically(spec.orderSpec, limitExec.orderSpec)
  }

  override def convertToGpu(): GpuExec = {
    val gpuPartSpec = partitionSpec.map(_.convertToGpu())
    val gpuOrdSpec = orderSpec.map(_.convertToGpu().asInstanceOf[SortOrder])
    val rawChild = inputPlan.convertIfNeeded()
    // Spark 500 can plan a hash-based Partial without inserting a local sort.
    val child = if (!optimizePartial &&
        !SortOrder.orderingSatisfies(rawChild.outputOrdering, windowOrder)) {
      val order = gpuPartSpec.map(SortOrder(_, Ascending)) ++ gpuOrdSpec
      GpuSortExec(order, global = false, rawChild, OutOfCoreSort)(windowOrder)
    } else {
      rawChild
    }
    GpuWindowGroupLimitExec(gpuPartSpec, gpuOrdSpec, rankFunction.convertToGpu(),
      limitExec.limit, limitExec.mode, child)(windowOrder, optimizePartial)
  }
}

class GpuWindowGroupLimitingIterator(input: Iterator[ColumnarBatch],
                                     boundPartitionSpec: Seq[GpuExpression],
                                     boundOrderSpec: Seq[SortOrder],
                                     rankFunction: RankFunctionType,
                                     limit: Int,
                                     numOutputBatches: GpuMetric,
                                     numOutputRows: GpuMetric,
                                     partialBudget: Option[Long] = None,
                                     sorter: Option[GpuSorter] = None,
                                     rowsPruned: GpuMetric = NoopMetric,
                                     hashRank: Boolean = false)
  extends Iterator[ColumnarBatch]
  with Logging {

  private var pieces: Iterator[ColumnarBatch] = Iterator.empty
  private var inputRows = 0L
  private var emittedRows = 0L
  private var passThrough = false
  private val skipReductionRatio = 0.90

  override def hasNext: Boolean = pieces.hasNext || input.hasNext

  private val partByPositions: Array[Int] =
    boundPartitionSpec.map {
      _.asInstanceOf[GpuBoundReference].ordinal
    }.toArray
  private val sortColumns: Seq[Expression] = boundOrderSpec.map {
    _.child
  }

  private def spillable(cb: ColumnarBatch): SpillableColumnarBatch =
    closeOnExcept(cb)(SpillableColumnarBatch(_, SpillPriorities.ACTIVE_BATCHING_PRIORITY))

  // On a merge OOM, retry the two inputs independently before splitting either by rows.
  // Partial may emit extra candidates, but must never drop a winner or repeat a tie.
  private def splitInput(work: BatchesToCoalesce): Seq[BatchesToCoalesce] = {
    val parts = if (work.batches.length == 1) {
      splitSpillableInHalfByRows(work.batches.head)
    } else {
      work.batches.toSeq
    }
    parts.map(b => BatchesToCoalesce(Array(b)))
  }

  private def nextPiece(previous: Option[SpillableColumnarBatch]): ColumnarBatch = {
    if (!pieces.hasNext) {
      val incoming = spillable(input.next())
      inputRows += incoming.numRows()
      val work = BatchesToCoalesce(previous.map(_.incRefCount()).toArray :+ incoming)
      pieces = withRetry(work, splitInput _) { attempt =>
        if (attempt.batches.length > 1 &&
            attempt.batches.head.numRows().toLong + attempt.batches.last.numRows() > Int.MaxValue) {
          throw new GpuSplitAndRetryOOM("Too many rows to concatenate for WindowGroupLimit")
        }
        val types = attempt.batches.head.dataTypes
        val combined = ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(
          attempt.batches.safeMap(_.getColumnarBatch()), types)
        def filterSortedBatch(inputCB: ColumnarBatch): ColumnarBatch = {
          val filterMap = withResource(calculateRank(rankFunction, inputCB)) { ranks =>
            withResource(cudf.Scalar.fromInt(limit)) { limitScalar =>
              // For a query with `WHERE rank < n`, the limit passed to the exec
              // is `n - 1`.  The comparison should be `LESS_EQUAL`.
              ranks.binaryOp(cudf.BinaryOp.LESS_EQUAL, limitScalar, cudf.DType.BOOL8)
            }
          }
          withResource(filterMap) { _ =>
            withResource(GpuColumnVector.from(inputCB)) { inputTable =>
              withResource(inputTable.filter(filterMap)) {
                GpuColumnVector.from(_, types)
              }
            }
          }
        }
        withResource(combined) { cb =>
          if (cb.numRows() == 0) {
            GpuColumnVector.incRefCounts(cb)
          } else {
            sorter match {
              case Some(s) => filterUnsortedBatchNarrow(cb, s, filterSortedBatch)
              case None => filterSortedBatch(cb)
            }
          }
        }
      }
    }
    pieces.next()
  }

  private def nextPartial(budget: Long): ColumnarBatch = {
    // State never outlives next(). Only the retry iterator can retain split pieces
    // across calls, and it registers task-completion cleanup for early termination.
    withResource(new CloseableHolder(spillable(nextPiece(None)))) { state =>
      while (!pieces.hasNext && state.get.sizeInBytes < budget && input.hasNext) {
        state.setAndCloseOld(spillable(nextPiece(Some(state.get))))
      }
      emittedRows += state.get.numRows()
      passThrough = !pieces.hasNext && emittedRows > inputRows * skipReductionRatio
      withRetryNoSplit[ColumnarBatch](state.get.getColumnarBatch())
    }
  }

  override def next(): ColumnarBatch = {

    if (!hasNext) {
      throw new NoSuchElementException()
    }

    val result = if (passThrough) {
      input.next()
    } else {
      partialBudget.fold(nextPiece(None))(nextPartial)
    }
    // Count every piece, including the later pieces of a split batch
    numOutputBatches += 1
    numOutputRows += result.numRows()
    result
  }

  private def hasGroupingColumns: Boolean = partByPositions.nonEmpty

  private def rankMask(
      keys: cudf.ColumnVector,
      values: cudf.ColumnVector,
      cutoffs: cudf.Table): cudf.ColumnVector = {
    val matches = withResource(new cudf.Table(keys)) { inputKeys =>
      withResource(new cudf.Table(cutoffs.getColumn(0))) { groups =>
        inputKeys.leftDistinctJoinGatherMap(groups, true)
      }
    }
    val thresholds = withResource(matches) { map =>
      withResource(map.toColumnView(0, keys.getRowCount.toInt)) { offsets =>
        withResource(new cudf.Table(cutoffs.getColumn(1))) { limits =>
          limits.gather(offsets, cudf.OutOfBoundsPolicy.NULLIFY)
        }
      }
    }
    val keep = withResource(thresholds)(t => values.greaterOrEqualTo(t.getColumn(0)))
    // Keep ties, nulls and groups missing or too small in the prefix.
    withResource(keep) { mask =>
      withResource(cudf.Scalar.fromBool(true))(mask.replaceNulls(_))
    }
  }

  // K strictly greater values within any subset of the group rule out a RANK winner.
  // This proof does not hold for DENSE_RANK: the K values need not be distinct.
  private def narrowInput(
      cols: Array[cudf.ColumnVector],
      order: Seq[cudf.OrderByArg]): cudf.Table = {
    val rows = cols.head.getRowCount.toInt
    // Bound the extra sort to 64K rows and at most one eighth of a large batch.
    val prefix = 64 * 1024
    val eligible = rankFunction == RankFunction && cols.length == 2 && limit > 0 &&
      limit <= 1024 && rows >= prefix * 8 && cols.head.getType == cudf.DType.STRING &&
      cols.last.getType.isDecimalType && boundOrderSpec.head.direction == Descending &&
      boundOrderSpec.head.nullOrdering == NullsLast
    if (!eligible) {
      new cudf.Table(cols: _*)
    } else {
      val sorted = withResource(cols.safeMap(_.subVector(0, prefix))) { sample =>
        withResource(new cudf.Table(sample: _*))(_.orderBy(order: _*))
      }
      val thresholds = withResource(sorted) { batch =>
        val opts = GroupByOptions.builder().withIgnoreNullKeys(false).withKeysSorted(true).build()
        batch.groupBy(opts, 0).aggregate(
          cudf.GroupByAggregation.nth(limit - 1, cudf.NullPolicy.INCLUDE).onColumn(1))
      }
      val keep = withResource(thresholds) { cutoffs =>
        // Many small groups rarely amortize probing the whole batch.
        if (cutoffs.getRowCount * limit > prefix / 2) None
        else Some(rankMask(cols.head, cols.last, cutoffs))
      }
      withResource(keep) {
        case None => new cudf.Table(cols: _*)
        case Some(mask) =>
          // The final gather needs original batch positions, not positions in this subset.
          withResource(cudf.Scalar.fromInt(0)) { zero =>
            withResource(cudf.ColumnVector.sequence(zero, rows)) { ids =>
              withResource(new cudf.Table(cols.head, cols.last, ids))(_.filter(mask))
            }
          }
      }
    }
  }

  // Divide the sample into disjoint stripes. Each non-null stripe maximum witnesses
  // a different row. A score strictly below the minimum of K maxima cannot rank in
  // the top K. Ties must survive, and the proof does not apply to dense_rank.
  private def hashRankMask(cols: Array[cudf.ColumnVector]): Option[cudf.ColumnVector] = {
    // More witnesses tighten the cutoff on large partitions without sorting the batch.
    val sampleRows = math.min(1024 * 1024, cols.head.getRowCount.toInt)
    val opts = GroupByOptions.builder().withIgnoreNullKeys(false).build()
    val width = (sampleRows + limit - 1) / limit
    val stripes = withResource(cudf.Scalar.fromInt(0)) { zero =>
      withResource(cudf.ColumnVector.sequence(zero, sampleRows)) { positions =>
        withResource(cudf.Scalar.fromInt(width))(positions.div(_, cudf.DType.INT32))
      }
    }
    val maxima = withResource(stripes) { bins =>
      withResource(cols.safeMap(_.subVector(0, sampleRows))) { sample =>
        withResource(new cudf.Table(sample.head, bins, sample.last)) { table =>
          table.groupBy(opts, 0, 1).aggregate(cudf.GroupByAggregation.max().onColumn(2))
        }
      }
    }
    val groups = withResource(maxima) { table =>
      table.groupBy(opts, 0).aggregate(cudf.GroupByAggregation.min().onColumn(2),
        cudf.GroupByAggregation.count(cudf.NullPolicy.EXCLUDE).onColumn(2))
    }
    withResource(groups) { table =>
      if (table.getRowCount * limit > sampleRows / 2) {
        None
      } else {
        val full = withResource(cudf.Scalar.fromInt(limit))(table.getColumn(2).equalTo(_))
        val thresholds = withResource(full)(table.filter(_))
        withResource(thresholds) { cutoffs =>
          if (cutoffs.getRowCount == 0) None
          else Some(rankMask(cols.head, cols.last, cutoffs))
        }
      }
    }
  }

  private def trySingleGlobalExtremumWinner(workCB: ColumnarBatch): Option[ColumnarBatch] = {
    if (rankFunction != RowNumberFunction && partByPositions.isEmpty && limit == 1 &&
        boundOrderSpec.length == 1 && boundOrderSpec.head.nullOrdering == NullsLast &&
        boundOrderSpec.head.child.isInstanceOf[GpuBoundReference] &&
        workCB.numRows() > 1) {
      val ordPos = boundOrderSpec.head.child.asInstanceOf[GpuBoundReference].ordinal
      val ordCol = workCB.column(ordPos).asInstanceOf[GpuColumnVector].getBase
      if (ordCol.getNullCount == 0) {
        val extOpt = closeOnExcept(
          if (boundOrderSpec.head.direction == Descending) ordCol.max() else ordCol.min()
        ) { ext =>
          val okScalar = ext.isValid && (ordCol.getType match {
            case cudf.DType.FLOAT32 =>
              val f = ext.getFloat
              !java.lang.Float.isNaN(f) && f != 0.0f
            case cudf.DType.FLOAT64 =>
              val d = ext.getDouble
              !java.lang.Double.isNaN(d) && d != 0.0
            case _ =>
              true
          })
          if (okScalar) Some(ext) else { ext.close(); None }
        }
        extOpt.map { ext =>
          withResource(ext) { scalar =>
            withResource(ordCol.equalTo(scalar)) { keep =>
              withResource(GpuColumnVector.from(workCB)) { inputTbl =>
                withResource(inputTbl.filter(keep)) { winners =>
                  rowsPruned += workCB.numRows() - winners.getRowCount
                  GpuColumnVector.from(winners, GpuColumnVector.extractTypes(workCB))
                }
              }
            }
          }
        }
      } else {
        None
      }
    } else {
      None
    }
  }

  private def filterUnsortedBatchNarrow(
      workCB: ColumnarBatch,
      sorter: GpuSorter,
      fallback: ColumnarBatch => ColumnarBatch): ColumnarBatch = {
    // Row number scans a projected column of ones, not the order values themselves.
    trySingleGlobalExtremumWinner(workCB).getOrElse {
    if (rankFunction != RowNumberFunction && partByPositions.nonEmpty &&
        boundOrderSpec.length == 1 &&
        boundOrderSpec.head.child.isInstanceOf[GpuBoundReference]) {
      val ordPos = boundOrderSpec.head.child.asInstanceOf[GpuBoundReference].ordinal
      val pLen = partByPositions.length
      val narrowCols = (partByPositions :+ ordPos).map(
        i => workCB.column(i).asInstanceOf[GpuColumnVector].getBase)
      if (hashRank && partialBudget.isDefined && rankFunction == RankFunction &&
          pLen == 1 && limit > 0 && limit <= 1024 && workCB.numRows() >= 65536 &&
          narrowCols.head.getType == cudf.DType.STRING && narrowCols.last.getType.isDecimalType &&
          boundOrderSpec.head.direction == Descending &&
          boundOrderSpec.head.nullOrdering == NullsLast) {
        hashRankMask(narrowCols) match {
          case Some(mask) =>
            return withResource(mask) { keep =>
              withResource(GpuColumnVector.from(workCB)) { input =>
                withResource(input.filter(keep)) { winners =>
                  rowsPruned += workCB.numRows() - winners.getRowCount
                  GpuColumnVector.from(winners, GpuColumnVector.extractTypes(workCB))
                }
              }
            }
          case None => // Use exact batch ranks when too few groups have useful cutoffs.
        }
      }
      val narrowOrderArgs = (0 until pLen).map(i => cudf.OrderByArg.asc(i, true)) :+
        SortUtils.getOrder(boundOrderSpec.head, pLen)
      withResource(narrowInput(narrowCols, narrowOrderArgs)) { narrowTbl =>
        rowsPruned += workCB.numRows() - narrowTbl.getRowCount
        withResource(narrowTbl.sortOrder(narrowOrderArgs: _*)) { sortIndices =>
          val ranks = withResource(narrowTbl.gather(sortIndices)) { sortedNarrow =>
            val gbyAgg = getRankFunction(rankFunction)
              .groupByScanAggregation(isRunningBatched = false).head.agg
            val sortedOpts = GroupByOptions.builder().withKeysSorted(true).build()
            withResource(
              sortedNarrow.groupBy(sortedOpts, (0 until pLen): _*).scan(gbyAgg.onColumn(pLen))
            ) { scanOut =>
              scanOut.getColumn(scanOut.getNumberOfColumns - 1).incRefCount()
            }
          }
          val winnerIndices = withResource(ranks) { r =>
            withResource(cudf.Scalar.fromInt(limit)) { lim =>
              withResource(r.binaryOp(cudf.BinaryOp.LESS_EQUAL, lim, cudf.DType.BOOL8)) { fMap =>
                val indices = if (narrowTbl.getNumberOfColumns == pLen + 1) {
                  new cudf.Table(sortIndices)
                } else {
                  withResource(new cudf.Table(narrowTbl.getColumn(pLen + 1)))(_.gather(sortIndices))
                }
                withResource(indices) { idxTbl =>
                  withResource(idxTbl.filter(fMap)) { fIdxTbl =>
                    fIdxTbl.getColumn(0).incRefCount()
                  }
                }
              }
            }
          }
          withResource(winnerIndices) { wIdx =>
            withResource(GpuColumnVector.from(workCB)) { workTbl =>
              withResource(workTbl.gather(wIdx)) { winTbl =>
                GpuColumnVector.from(winTbl, GpuColumnVector.extractTypes(workCB))
              }
            }
          }
        }
      }
    } else {
      withResource(sorter.fullySortBatch(workCB, NoopMetric))(fallback)
    }
    }
  }

  private def getRankFunction(rankFunctionType: RankFunctionType) = {
    rankFunctionType match {
      case RankFunction => GpuRank(sortColumns)
      case DenseRankFunction => GpuDenseRank(sortColumns)
      case RowNumberFunction => GpuRowNumber
      case _ => throw new IllegalArgumentException("Unexpected ranking function")
    }
  }

  private def calculateRank(rankFunctionType: RankFunctionType,
                            inputCB: ColumnarBatch): cudf.ColumnVector = {
    if (hasGroupingColumns) {
      calculateRankWithGroupByScan(rankFunctionType, inputCB)
    }
    else {
      calculateRankWithScan(rankFunctionType, inputCB)
    }
  }

  private def extractSortColumn(inputCB: ColumnarBatch, sortColumnProjection: Seq[Expression]) =
    withResource(GpuProjectExec.project(inputCB, sortColumnProjection)) {
      sortColumnCB =>
        withResource(GpuColumnVector.from(sortColumnCB)) { sortColumnTable =>
          require(sortColumnTable.getNumberOfColumns == 1,
            "Expected single (consolidated) sort-by column.")
          sortColumnTable.getColumn(0).incRefCount()
        }
    }

  private def calculateRankWithGroupByScan(rankFunctionType: RankFunctionType,
                                           inputCB: ColumnarBatch): cudf.ColumnVector = {
    // For multiple order-by columns order-by columns, the group-scan's input projection
    // is a single STRUCT column (containing the order-by columns as members).
    val rankFunction = getRankFunction(rankFunctionType)
    val sortColumnProjection = rankFunction.groupByScanInputProjection(isRunningBatched = false)

    // Append the projected sort-column to the end of the input table.
    val gbyScanInputTable = withResource(GpuColumnVector.from(inputCB)) { inputTable =>
      withResource(extractSortColumn(inputCB, sortColumnProjection)) { sortColumn =>
        val columnsWithSortByAdded = Range(0, inputTable.getNumberOfColumns).map {
          inputTable.getColumn
        }.toArray :+ sortColumn
        new cudf.Table(columnsWithSortByAdded: _*)
      }
    }

    // Now, perform groupBy-scan:
    val sortColumnIndex = gbyScanInputTable.getNumberOfColumns - 1 // Last column.
    val gbyScanAggregation = rankFunction.groupByScanAggregation(isRunningBatched = false).head.agg
    val sortedGroupByOptions = GroupByOptions.builder().withKeysSorted(true).build
    withResource(gbyScanInputTable) { _ =>
      withResource(gbyScanInputTable.groupBy(sortedGroupByOptions, partByPositions: _*)
        .scan(gbyScanAggregation.onColumn(sortColumnIndex))) { gbyScanOutput =>
        // The last column should be the grouped ranks.
        gbyScanOutput.getColumn(gbyScanOutput.getNumberOfColumns - 1).incRefCount()
      }
    }
  }

  private def calculateRankWithScan(rankFunctionType: RankFunctionType,
                                    inputCB: ColumnarBatch): cudf.ColumnVector = {

    // For multiple order-by columns order-by columns, the group-scan's input projection
    // is a single STRUCT column (containing the order-by columns as members).
    val rankFunction = getRankFunction(rankFunctionType)
    val sortColumnProjection = rankFunction.scanInputProjection(isRunningBatched = false)
    val scanAggregation = rankFunction.scanAggregation(isRunningBatched = false).head.agg
    withResource(extractSortColumn(inputCB, sortColumnProjection)) { sortColumn =>
      sortColumn.scan(scanAggregation, cudf.ScanType.INCLUSIVE,
                      cudf.NullPolicy.INCLUDE)
    }
  }
}

/**
 * Analog of o.a.s.s.e.window.WindowGroupLimitExec.  Responsible for top-k limit push-down,
 * for queries that contain boolean filter predicates on the result of ranking window functions
 * such as `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()`.
 *
 * @see <a href="https://issues.apache.org/jira/browse/SPARK-37099">SPARK-37099</a>
 *
 * Consider this query:
 * <pre>{@code
 * SELECT * FROM (
 *   SELECT *, RANK() OVER (PARTITION BY a ORDER BY b) rnk
 *   FROM input_table
 * ) WHERE rnk < 5;
 * }</pre>
 *
 * This translates to the following plan:
 * <pre>
 * == Physical Plan ==
 * *(3) Filter (rnk#22 < 5)
 *      +- Window [rank(b#1) windowspecdefinition(a#0L, b#1 ASC NULLS FIRST,
 *                                                specifiedwindowframe(RowFrame,
                                                    unboundedpreceding$(),
 *                                                  currentrow$())) AS rnk#22],
 *                [a#0L],
 *                [b#1 ASC NULLS FIRST]
 *         +- WindowGroupLimit [a#0L], [b#1 ASC NULLS FIRST], rank(b#1), 4, Final
 *            +- *(2) Sort [a#0L ASC NULLS FIRST, b#1 ASC NULLS FIRST], false, 0
 *               +- Exchange hashpartitioning(a#0L, 1), ENSURE_REQUIREMENTS, [plan_id=113]
 *                  +- WindowGroupLimit [a#0L], [b#1 ASC NULLS FIRST], rank(b#1), 4, Partial
 *                     +- *(1) Sort [a#0L ASC NULLS FIRST, b#1 ASC NULLS FIRST], false, 0
 *                        +- *(1) ColumnarToRow
 *                           +- FileScan parquet [a#0L,b#1,c#2L] ...
 * </pre>
 *
 * WindowGroupLimitExec works by using an appropriate row-wise iterator to go row-by-row, keeping
 * track of the current rank, and skipping over the rows that do not satisfy the rank predicate
 * (i.e. "< 5").
 *
 * GpuWindowGroupLimitExec differs slightly from Apache Spark in that it cannot go row-by-row.
 * Instead, it calculates the ranks for all the rows in the column, together, and then filters out
 * any that do not satisfy the predicate.
 *
 * The performance speedup comes from two sources:
 * 1. Preventing `WindowGroupLimit` from falling off the GPU, thereby eliminating *two*
 *    row-column-row transpose operations.
 * 2. Basic rank computations via cudf.ColumnVector scan operations, which tend to be fast.
 *
 * Partial can discard rows outside the first K ranks in any subset: adding more rows cannot
 * improve their rank. Keep all ties for rank and dense_rank, even if that exceeds K rows.
 * The downstream window and filter enforce the exact limit across flushes and partitions.
 */
case class GpuWindowGroupLimitExec(
    gpuPartitionSpec: Seq[Expression],
    gpuOrderSpec: Seq[SortOrder],
    rankLikeFunction: Expression,
    limit: Int,
    mode: WindowGroupLimitMode,
    child: SparkPlan)(
    windowOrder: Seq[SortOrder],
    optimizePartial: Boolean) extends ShimUnaryExecNode with GpuExec {

  override def otherCopyArgs: Seq[AnyRef] = Seq(windowOrder, Boolean.box(optimizePartial))

  override def output: Seq[Attribute] = child.output

  override def requiredChildOrdering: Seq[Seq[SortOrder]] =
    if (optimizePartial) Seq(Nil) else Seq(windowOrder)

  override def outputOrdering: Seq[SortOrder] =
    if (optimizePartial) Nil else child.outputOrdering

  override def outputPartitioning: Partitioning = child.outputPartitioning

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    "rankRowsPruned" -> createMetric(GpuMetric.DEBUG_LEVEL, "rows pruned before rank sort"))

  private[rapids] def partialSorter: Option[GpuSorter] = {
    val alreadySorted = SortOrder.orderingSatisfies(child.outputOrdering, windowOrder)
    if (optimizePartial && !alreadySorted) {
      val order = gpuPartitionSpec.map(SortOrder(_, Ascending)) ++ gpuOrderSpec
      Some(new GpuSorter(order, child.output, allMetrics))
    } else {
      None
    }
  }

  private def getRankFunctionType(expr: Expression): RankFunctionType = expr match {
    case GpuRank(_) => RankFunction
    case GpuDenseRank(_) => DenseRankFunction
    case GpuRowNumber => RowNumberFunction
    case _ =>
      throw new UnsupportedOperationException("Only rank, dense_rank and row_number are " +
                                              "currently supported for group limits")
  }

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputBatches = gpuLongMetric(GpuMetric.NUM_OUTPUT_BATCHES)
    val numOutputRows = gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val rowsPruned = gpuLongMetric("rankRowsPruned")

    val boundPartitionSpec = GpuBindReferences.bindGpuReferences(gpuPartitionSpec, child.output,
      allMetrics)
    val boundOrderSpec = GpuBindReferences.bindReferences(gpuOrderSpec, child.output, allMetrics)
    val budget = if (optimizePartial) Some(RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)) else None
    val sorter = partialSorter
    val hashRank = optimizePartial && RapidsConf.ENABLE_PARTIAL_RANK_HASH.get(conf)

    child.executeColumnar().mapPartitions { input =>
      new GpuWindowGroupLimitingIterator(input,
                                         boundPartitionSpec,
                                         boundOrderSpec,
                                         getRankFunctionType(rankLikeFunction),
                                         limit,
                                         numOutputBatches,
                                         numOutputRows,
                                         budget,
                                         sorter,
                                         rowsPruned,
                                         hashRank)
    }
  }

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException("Row-wise execution unsupported!")
}

/**
 * Utility object for checking if a filter condition on a rank column is at least
 * as restrictive as a WindowGroupLimit. This is extracted to allow unit testing.
 *
 * For the optimization to be safe, the filter must keep the same or fewer rows
 * than the WindowGroupLimit. The WindowGroupLimit keeps rows where rank <= limit.
 *
 * Supports patterns matching Spark's InferWindowGroupLimit.extractLimits:
 * - rank <= n, rank < n, rank = n
 * - n >= rank, n > rank, n = rank
 * - AND conditions (extracts minimum limit)
 */
object WindowGroupLimitFilterMatcher {

  /**
   * Checks if the given filter condition limits the rank column to at most `limit` rows.
   *
   * @param condition The filter condition expression
   * @param rankExprId The expression ID of the rank column
   * @param limit The WindowGroupLimit's limit value
   * @return true if the filter is at least as restrictive as rank <= limit
   */
  def filterIsAtLeastAsRestrictive(
      condition: Expression,
      rankExprId: Long,
      limit: Int): Boolean = {

    // Check if expr IS the rank column directly (not just contains it).
    // Spark's InferWindowGroupLimit uses semanticEquals(attr), which checks identity.
    // Using references.exists would incorrectly match COALESCE(rank, 0) or CAST(rank).
    def isRankColumn(expr: Expression): Boolean = expr match {
      case attr: AttributeReference => attr.exprId.id == rankExprId
      case _ => false
    }

    def extractLiteralInt(expr: Expression): Option[Int] = expr match {
      case Literal(value: Int, _) => Some(value)
      case Literal(value: Long, _) if value.isValidInt => Some(value.toInt)
      case _ => None
    }

    /**
     * Extract the effective limit from a single predicate.
     * Returns Some(effectiveLimit) if this predicate limits the rank, None otherwise.
     *
     * Following Spark's InferWindowGroupLimit.extractLimits logic:
     * - EqualTo: limit = value (keeps only that rank)
     * - LessThan: limit = value - 1 (rank < n means rank <= n-1)
     * - LessThanOrEqual: limit = value
     * - GreaterThan (reversed): limit = value - 1
     * - GreaterThanOrEqual (reversed): limit = value
     */
    def extractLimit(predicate: Expression): Option[Int] = predicate match {
      // rank = n: keeps only rank n. Effective limit is n.
      case EqualTo(left, right) if isRankColumn(left) =>
        extractLiteralInt(right)
      case EqualTo(left, right) if isRankColumn(right) =>
        extractLiteralInt(left)

      // rank <= n: keeps ranks 1..n. Effective limit is n.
      case LessThanOrEqual(left, right) if isRankColumn(left) =>
        extractLiteralInt(right)

      // rank < n: equivalent to rank <= n-1. Effective limit is n-1.
      case LessThan(left, right) if isRankColumn(left) =>
        extractLiteralInt(right).map(_ - 1)

      // n >= rank: same as rank <= n. Effective limit is n.
      case GreaterThanOrEqual(left, right) if isRankColumn(right) =>
        extractLiteralInt(left)

      // n > rank: same as rank < n, equivalent to rank <= n-1. Effective limit is n-1.
      case GreaterThan(left, right) if isRankColumn(right) =>
        extractLiteralInt(left).map(_ - 1)

      case _ => None
    }

    /**
     * Split a condition into conjunctive predicates (AND conditions).
     * For example: "a AND b AND c" becomes Seq(a, b, c)
     * A simple condition "a" becomes Seq(a)
     */
    def splitConjunctivePredicates(cond: Expression): Seq[Expression] = {
      cond match {
        case And(left, right) =>
          splitConjunctivePredicates(left) ++ splitConjunctivePredicates(right)
        case other => Seq(other)
      }
    }

    // Split the filter condition into conjunctive predicates and extract limits
    val predicates = splitConjunctivePredicates(condition)
    val limits = predicates.flatMap(extractLimit)

    // If we found any rank-limiting predicates, use the minimum (most restrictive)
    // The filter is safe if this minimum limit is <= the WindowGroupLimit's limit
    if (limits.nonEmpty) {
      limits.min <= limit
    } else {
      false
    }
  }
}
