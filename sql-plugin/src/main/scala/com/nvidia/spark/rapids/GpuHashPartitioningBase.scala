/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

import java.lang.reflect.InvocationTargetException

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, Cuda, DType, PartitionedTable, Scalar, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{Expression, HiveHash, Murmur3Hash}
import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuHashExpression, GpuHiveHash, GpuMurmur3Hash, GpuPmod, GpuShuffleEnv}
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Trait requiring a hash function to provide the partitioning functionality for its children.
 */
trait GpuHashPartitioner extends Serializable {
  protected def hashFunc: GpuHashExpression

  protected final def hashPartitionAndClose(batch: ColumnarBatch, numPartitions: Int,
      nvtxId: NvtxId): PartitionedTable = {
    withResource(batch) { cb =>
      withResource(partitionIds(cb, numPartitions, nvtxId)) { parts =>
        withResource(GpuColumnVector.from(cb)) { table =>
          table.partition(parts, numPartitions)
        }
      }
    }
  }

  /** Returns the partition ID of each row in `cb`. The caller closes the result. */
  protected final def partitionIds(cb: ColumnarBatch, numPartitions: Int,
      nvtxId: NvtxId): ColumnVector = nvtxId {
    if (hashFunc.children.isEmpty) {
      // Spark permits HashPartitioning with no expressions. The hash is the initial seed for
      // every row, so preserve the CPU partition ID and partition count without asking cuDF
      // to hash zero input columns.
      val emptyHash = hashFunc match {
        case GpuMurmur3Hash(_, seed) => seed
        case GpuHiveHash(_) => 0
        case other => throw new IllegalStateException(
          s"Unsupported empty hash expression: ${other.getClass.getSimpleName}")
      }
      val partitionId = Math.floorMod(emptyHash, numPartitions)
      withResource(GpuScalar.from(partitionId, IntegerType)) { partLit =>
        ColumnVector.fromScalar(partLit, cb.numRows)
      }
    } else {
      hashFunc match {
        case GpuMurmur3Hash(keys, seed) =>
          GpuMurmur3Hash.computePartitionIds(cb, keys, seed, numPartitions)
        case other =>
          withResource(other.columnarEval(cb)) { hash =>
            withResource(GpuScalar.from(numPartitions, IntegerType)) { partsLit =>
              hash.getBase.pmod(partsLit, DType.INT32)
            }
          }
      }
    }
  }
}

abstract class GpuHashPartitioningBase(expressions: Seq[Expression], numPartitions: Int,
    hashMode: HashMode)
  extends GpuExpression with ShimExpression with GpuPartitioning with GpuHashPartitioner {

  override def children: Seq[Expression] = expressions
  override def nullable: Boolean = false
  override def dataType: DataType = IntegerType

  override lazy val hashFunc: GpuHashExpression =
    GpuHashPartitioningBase.toHashExpr(hashMode, expressions)

  /** Hash partitions and closes `batch`. Returns each partition's start row and the columns. */
  def partitionInternalAndClose(batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    if (batch.numCols() == 0) {
      partitionRowsOnlyAndClose(batch)
    } else {
      partitionColumnsAndClose(batch)
    }
  }

  private def partitionColumnsAndClose(
      batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    val types = GpuColumnVector.extractTypes(batch)
    val partedTable = hashPartitionAndClose(batch, numPartitions, NvtxRegistry.CALCULATE_PART)
    withResource(partedTable) { partedTable =>
      // Table.partition() returns numPartitions + 1 elements (last is total row count),
      // but downstream code expects numPartitions elements, so drop the last one
      val parts = partedTable.getPartitions.dropRight(1)
      val tp = partedTable.getTable
      val columns = (0 until partedTable.getNumberOfColumns.toInt).zip(types).map {
        case (index, sparkType) =>
          GpuColumnVector.from(tp.getColumn(index).incRefCount(), sparkType)
      }
      (parts, columns.toArray)
    }
  }

  private def partitionRowsOnlyAndClose(
      batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    val offsets = withResource(batch) { cb =>
      withResource(partitionIds(cb, numPartitions, NvtxRegistry.CALCULATE_PART)) { ids =>
        // cuDF needs a column to make a Table, so partition the partition IDs themselves.
        withResource(new Table(ids)) { idTable =>
          withResource(idTable.partition(ids, numPartitions))(_.getPartitions)
        }
      }
    }
    // Drop the last offset, which is the total row count.
    (offsets.dropRight(1), Array.empty)
  }

  private val gatherTarget = RapidsConf.SHUFFLE_GATHER_TARGET_SIZE.get(SQLConf.get)

  private val nativeRoute = RapidsConf.SHUFFLE_NATIVE_HASH_ROUTE.get(SQLConf.get)

  private lazy val canNativeRoute: Boolean =
    nativeRoute && GpuHashPartitioningBase.canNativePermute(hashFunc, numPartitions)

  private def rowPermutation(cb: ColumnarBatch, input: Table): (Array[Int], ColumnVector) = {
    val routed = if (nativeRoute) {
      GpuHashPartitioningBase.nativePermutation(hashFunc, numPartitions, input)
    } else {
      None
    }
    routed.getOrElse {
      withResource(partitionIds(cb, numPartitions, NvtxRegistry.CALCULATE_PART)) { ids =>
        withResource(Scalar.fromInt(0)) { zero =>
          withResource(ColumnVector.sequence(zero, cb.numRows())) { rows =>
            withResource(new Table(rows)) { table =>
              withResource(table.partition(ids, numPartitions)) { part =>
                (part.getPartitions, part.getTable.getColumn(0).incRefCount())
              }
            }
          }
        }
      }
    }
  }

  // Keep only the permutation and one group of gathered rows live alongside the input
  // and packed outputs. Never split a partition across batches or renumber empty partitions.
  private[rapids] def gatherAndClose(
      batch: ColumnarBatch,
      targetRows: Int): Array[(ColumnarBatch, Int)] = {
    closeOnExcept(new ArrayBuffer[ColumnarBatch](numPartitions)) { packed =>
      withResource(batch) { cb =>
        withResource(GpuColumnVector.from(cb)) { input =>
          val (offsets, permutation) = rowPermutation(cb, input)
          withResource(permutation) { indices =>
            var first = 0
            while (first < numPartitions) {
              val start = offsets(first)
              var end = first + 1
              while (end < numPartitions && offsets(end + 1) - start <= targetRows) {
                end += 1
              }
              val splits = offsets.slice(first + 1, end).map(_ - start)
              val tables = if (start == 0 && offsets(end) == cb.numRows()) {
                withResource(input.gather(indices))(_.contiguousSplit(splits: _*))
              } else {
                withResource(indices.subVector(start, offsets(end))) { map =>
                  withResource(input.gather(map))(_.contiguousSplit(splits: _*))
                }
              }
              // Append in permutation order. Finish each group before gathering the
              // next so the compressor never retains an entire uncompressed shuffle.
              GpuShuffleEnv.rapidsShuffleCodec match {
                case Some(codec) => compressSplits(packed, codec, tables)
                case None =>
                  closeOnExcept(tables) { group =>
                    packed ++= group.map(GpuPackedTableColumn.from)
                  }
              }
              first = end
            }
          }
        }
        Cuda.DEFAULT_STREAM.sync()
      }
      GpuSemaphore.releaseIfNecessary(TaskContext.get())
      packed.toArray.zipWithIndex
    }
  }

  override def columnarEvalAny(batch: ColumnarBatch): Any = {
    //  We are doing this here because the cudf partition command is at this level
    NvtxRegistry.HASH_PARTITION {
      val numRows = batch.numRows
      val canGather = numRows > 0 && batch.numCols() > 0 &&
        numPartitions > 1 && usesGPUShuffle && !usesKudoGPUSlicing
      val bytes = if (canGather && gatherTarget > 0) {
        GpuColumnVector.getTotalDeviceMemoryUsed(batch)
      } else {
        0L
      }
      if (bytes > gatherTarget && gatherTarget > 0) {
        val targetRows = math.max(1, (numRows.toDouble * gatherTarget / bytes).toInt)
        NvtxRegistry.HASH_PARTITION_SLICE {
          gatherAndClose(batch, targetRows)
        }
      } else if (canGather && canNativeRoute && numRows >= 4096) {
        NvtxRegistry.HASH_PARTITION_SLICE {
          gatherAndClose(batch, numRows)
        }
      } else {
        val (partitionIndexes, partitionColumns) = NvtxRegistry.HASH_PARTITION_SLICE {
          partitionInternalAndClose(batch)
        }
        sliceInternalGpuOrCpuAndClose(numRows, partitionIndexes, partitionColumns)
      }
    }
  }

  def partitionIdExpression: GpuExpression = GpuPmod(hashFunc, GpuLiteral(numPartitions))
}

object GpuHashPartitioningBase extends Logging {

  val DEFAULT_HASH_SEED: Int = 42

  // Keep the plugin usable with JNI releases predating the optional routing API.
  private lazy val hashRouter = try {
    Some(Class.forName("com.nvidia.spark.rapids.jni.NativePipelineOps")
      .getMethod("hashPartition", classOf[Table], classOf[Array[Int]], classOf[Array[Int]]))
  } catch {
    case _: ClassNotFoundException | _: NoSuchMethodException =>
      logWarning("Native hash router unavailable, using cuDF partitioning")
      None
  }

  private[rapids] def canNativePermute(hash: GpuHashExpression, count: Int): Boolean = hash match {
    case GpuMurmur3Hash(keys, DEFAULT_HASH_SEED)
        if keys.nonEmpty && keys.size <= 16 && count > 1 && count <= 4096 && hashRouter.isDefined =>
      keys.forall {
        case ref: GpuBoundReference => ref.dataType == IntegerType || ref.dataType == LongType
        case _ => false
      }
    case _ => false
  }

  // This router implements Spark's seed-42 Murmur3 and returns a permutation, not
  // partition IDs. Rows within a partition have no ordering guarantee.
  private[rapids] def nativePermutation(hash: GpuHashExpression, count: Int,
      input: Table): Option[(Array[Int], ColumnVector)] = hash match {
    case GpuMurmur3Hash(keys, DEFAULT_HASH_SEED) if keys.nonEmpty && keys.size <= 16 &&
        count > 0 && count <= 4096 && input.getRowCount > 0 =>
      val ordinals = keys.collect {
        case ref: GpuBoundReference if ref.dataType == IntegerType || ref.dataType == LongType =>
          ref.ordinal
      }
      if (ordinals.size != keys.size) {
        None
      } else {
        hashRouter.map { method =>
          val offsets = new Array[Int](count + 1)
          val indices = try {
            method.invoke(null, input, ordinals.toArray, offsets).asInstanceOf[ColumnVector]
          } catch {
            // Preserve retryable GPU allocation failures for the shuffle writer.
            case e: InvocationTargetException => throw e.getCause
          }
          (offsets, indices)
        }
      }
    case _ => None
  }

  private[rapids] def toHashExpr(hashMode: HashMode, keys: Seq[Expression],
      seed: Int = DEFAULT_HASH_SEED): GpuHashExpression = hashMode match {
    case Murmur3Mode => GpuMurmur3Hash(keys, seed)
    case HiveMode => GpuHiveHash(keys)
    case _ => throw new UnsupportedOperationException(s"Unsupported hash mode: $hashMode")
  }

  private[rapids] def hashModeFromCpu(cpuHp: HashPartitioning, conf: RapidsConf): HashMode = {
    var hashMode: HashMode = Murmur3Mode // default to murmur3
    if (conf.isHashFuncPartitioningEnabled && conf.isIncompatEnabled) {
      // One Spark distribution introduces a new field to define the hash function
      // used by HashPartitioning. Since there is no shim for it, so here leverages
      // Java reflection to access it.
      try {
        val hashModeMethod = cpuHp.getClass.getMethod("hashingFunctionClass")
        hashMode = hashModeMethod.invoke(cpuHp) match {
          case m if m == classOf[Murmur3Hash] => Murmur3Mode
          case h if h == classOf[HiveHash] => HiveMode
          case o => UnsupportedMode(o.asInstanceOf[Class[_]].getSimpleName)
        }
        logDebug(s"Found hash function '$hashMode' from CPU hash partitioning.")
      } catch {
        case _: NoSuchMethodException => // not the customized spark distributions, noop
          logDebug("Use murmur3 for GPU hash partitioning.")
      }
    }
    hashMode
  }

}
