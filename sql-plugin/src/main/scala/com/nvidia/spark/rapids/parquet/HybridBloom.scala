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

package com.nvidia.spark.rapids.parquet

import ai.rapids.cudf.{ColumnVector, Cuda, DType, HostMemoryBuffer, Scalar, Table}
import com.nvidia.spark.rapids.{Arm, GpuBloomFilter, GpuBloomFilterMightContain,
  GpuBoundReference, GpuColumnVector}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{BloomFilter, PackedPages => JniPackedPages}
import com.nvidia.spark.rapids.shims.BloomFilterConstantsShims

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.catalyst.expressions.{Attribute, ExprId}
import org.apache.spark.sql.rapids.GpuXxHash64
import org.apache.spark.sql.rapids.execution.GpuBroadcastHelper
import org.apache.spark.sql.types.{DataType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Reuse the GPU predicate's hash seed, serialized scalar and task-scoped bitmap. */
sealed trait HybridBloom extends Serializable {
  def key: String
  def dataType: DataType
  def probe(column: ColumnVector): ColumnVector
}

final case class ExpressionHybridBloom(
    key: String,
    dataType: DataType,
    predicate: GpuBloomFilterMightContain) extends HybridBloom {
  override def probe(column: ColumnVector): ColumnVector = {
    if (column.getNullCount == 0 && HybridBloom.supportsFusedKeyType(column.getType)) {
      predicate.right match {
        case hash: GpuXxHash64 if hash.children.length == 1 =>
          predicate.probeNonNullColumnDirect(column, hash.seed) match {
            case Some(hits) => return hits
            case None =>
          }
        case _ =>
      }
    }
    val input = GpuColumnVector.from(column.incRefCount(), dataType)
    withResource(new ColumnarBatch(Array(input), column.getRowCount.toInt)) { batch =>
      withResource(predicate.columnarEval(batch))(_.getBase.incRefCount())
    }
  }
}

final case class BroadcastHybridBloom(
    key: String,
    dataType: DataType,
    broadcastRelation: Broadcast[Any],
    buildSchema: StructType,
    keyOrdinal: Int) extends HybridBloom {
  override def probe(column: ColumnVector): ColumnVector = {
    val rowCount = column.getRowCount.toInt
    if (rowCount == 0) {
      withResource(Scalar.fromBool(false))(ColumnVector.fromScalar(_, 0))
    } else {
      val resolved =
        HybridBloom.resolveBroadcastBloom(broadcastRelation, buildSchema, keyOrdinal, dataType)
      resolved match {
        case Some(bytes) if bytes.isEmpty =>
          withResource(Scalar.fromBool(false))(ColumnVector.fromScalar(_, rowCount))
        case None =>
          withResource(Scalar.fromBool(true))(ColumnVector.fromScalar(_, rowCount))
        case Some(bytes) =>
          if (HybridBloom.supportsFusedKeyType(column.getType)) {
            HybridBloom.tryFusedProbe(bytes, column).foreach(return _)
          }
          val ref = GpuBoundReference(0, dataType, nullable = true)(ExprId(0), key)
          val hashExpr = GpuXxHash64(Seq(ref), 42L)
          val hashes = withResource(new ColumnarBatch(
              Array(GpuColumnVector.from(column.incRefCount(), dataType)), rowCount)) { batch =>
            withResource(hashExpr.columnarEval(batch))(_.getBase.incRefCount())
          }
          val rawHits = withResource(hashes) { hCol =>
            withResource(GpuBloomFilter.fromHost(bytes)) { bf =>
              bf.mightContainLong(hCol)
            }
          }
          if (column.getNullCount > 0) {
            withResource(rawHits) { rh =>
              withResource(column.isNotNull)(nn => rh.and(nn))
            }
          } else {
            rawHits
          }
      }
    }
  }
}

object HybridBloom {
  private val MaxBroadcastBloomRows = 200000000
  private val broadcastCache =
    new java.util.LinkedHashMap[(Long, Int), Option[Array[Byte]]](16, 0.75f, true) {
      override def removeEldestEntry(
          e: java.util.Map.Entry[(Long, Int), Option[Array[Byte]]]): Boolean = size() > 8
    }

  def bind(b: GpuBloomFilterMightContain): HybridBloom = {
    val hash = b.right.asInstanceOf[GpuXxHash64]
    val attr = hash.children.head.asInstanceOf[Attribute]
    val ref = GpuBoundReference(0, attr.dataType, attr.nullable)(attr.exprId, attr.name)
    ExpressionHybridBloom(
      attr.name, attr.dataType, b.copy(valueExpression = hash.copy(children = Seq(ref))))
  }

  def fromBroadcast(
      key: String,
      dataType: DataType,
      broadcastRelation: Broadcast[Any],
      buildSchema: StructType,
      keyOrdinal: Int): HybridBloom =
    BroadcastHybridBloom(key, dataType, broadcastRelation, buildSchema, keyOrdinal)

  private[parquet] def resolveBroadcastBloom(
      broadcastRelation: Broadcast[Any],
      buildSchema: StructType,
      keyOrdinal: Int,
      dataType: DataType): Option[Array[Byte]] = {
    val cacheKey = (broadcastRelation.id, keyOrdinal)
    val cached = broadcastCache.synchronized {
      if (broadcastCache.containsKey(cacheKey)) Some(broadcastCache.get(cacheKey)) else None
    }
    cached.getOrElse {
      val computed = buildBroadcastBloom(broadcastRelation, buildSchema, keyOrdinal, dataType)
      broadcastCache.synchronized {
        broadcastCache.put(cacheKey, computed)
      }
      computed
    }
  }

  private def buildBroadcastBloom(
      broadcastRelation: Broadcast[Any],
      buildSchema: StructType,
      keyOrdinal: Int,
      dataType: DataType): Option[Array[Byte]] = {
    val numRows = GpuBroadcastHelper.getBroadcastBatchNumRows(broadcastRelation)
    if (numRows <= 0) {
      Some(Array.emptyByteArray)
    } else if (numRows > MaxBroadcastBloomRows) {
      None
    } else {
      val nonNullOpt =
        withResource(GpuBroadcastHelper.getBroadcastBatch(broadcastRelation, buildSchema)) { cb =>
          val rawCol = cb.column(keyOrdinal).asInstanceOf[GpuColumnVector].getBase
          if (rawCol.getNullCount == rawCol.getRowCount) {
            None
          } else if (rawCol.getNullCount > 0) {
            withResource(rawCol.isNotNull) { nn =>
              withResource(new Table(rawCol)) { tbl =>
                Some(withResource(tbl.filter(nn))(_.getColumn(0).incRefCount()))
              }
            }
          } else {
            Some(rawCol.incRefCount())
          }
        }
      nonNullOpt match {
        case None => Some(Array.emptyByteArray)
        case Some(nonNull) =>
          withResource(nonNull) { cleanCol =>
            val cnt = cleanCol.getRowCount
            if (cnt <= 0L) {
              Some(Array.emptyByteArray)
            } else {
              val maxBits =
                if (Cuda.memGetInfo().total >= (60L << 30)) 536870912L else 134217728L
              val targetBits = math.min(maxBits, math.max(65536L, ((cnt * 10L + 63L) & ~63L)))
              val numHashes = math.min(16, Math.max(1,
                Math.round(targetBits.toDouble / cnt * Math.log(2.0)).toInt))
              if (supportsFusedKeyType(cleanCol.getType)) {
                tryFusedBuild(cleanCol, numHashes, targetBits).foreach(return _)
              }
              val ref = GpuBoundReference(0, dataType, nullable = false)(ExprId(0), "k")
              val hashExpr = GpuXxHash64(Seq(ref), 42L)
              val hashes = withResource(new ColumnarBatch(
                  Array(GpuColumnVector.from(cleanCol.incRefCount(), dataType)),
                  cnt.toInt)) { b =>
                withResource(hashExpr.columnarEval(b))(_.getBase.incRefCount())
              }
              val scalar = withResource(hashes) { hCol =>
                val created = BloomFilter.create(
                  BloomFilterConstantsShims.BLOOM_FILTER_FORMAT_VERSION,
                  numHashes, targetBits, BloomFilter.DEFAULT_SEED)
                Arm.closeOnExcept(created) { bf =>
                  BloomFilter.put(bf, hCol)
                  bf
                }
              }
              withResource(scalar) { bfScalar =>
                withResource(bfScalar.getListAsColumnView) { view =>
                  val devData = view.getData
                  val len = Math.toIntExact(devData.getLength)
                  withResource(HostMemoryBuffer.allocate(len, false)) { hmb =>
                    hmb.copyFromDeviceBuffer(devData)
                    val arr = new Array[Byte](len)
                    hmb.getBytes(arr, 0, 0, len)
                    Some(arr)
                  }
                }
              }
            }
          }
      }
    }
  }

  private[parquet] def supportsFusedKeyType(dtype: DType): Boolean = {
    !dtype.isNestedType && dtype.getTypeId != DType.DTypeEnum.DECIMAL128 &&
      dtype.getTypeId != DType.DTypeEnum.EMPTY
  }

  private def tryFusedBuild(
      cleanCol: ColumnVector,
      numHashes: Int,
      targetBits: Long): Option[Option[Array[Byte]]] = {
    try {
      withResource(JniPackedPages.buildHybridBloom(
        cleanCol,
        BloomFilterConstantsShims.BLOOM_FILTER_FORMAT_VERSION,
        numHashes,
        targetBits,
        BloomFilter.DEFAULT_SEED,
        42L,
        false)) { devBuf =>
        val len = Math.toIntExact(devBuf.getLength)
        withResource(HostMemoryBuffer.allocate(len, false)) { hmb =>
          hmb.copyFromDeviceBuffer(devBuf)
          val arr = new Array[Byte](len)
          hmb.getBytes(arr, 0, 0, len)
          Some(Some(arr))
        }
      }
    } catch {
      case _: LinkageError | _: IllegalArgumentException => None
    }
  }

  private[parquet] def tryFusedProbe(
      bytes: Array[Byte],
      column: ColumnVector): Option[ColumnVector] = {
    try {
      withResource(GpuBloomFilter.fromHost(bytes)) { bf =>
        Some(bf.mightContainColumn(column, 42L))
      }
    } catch {
      case _: LinkageError | _: IllegalArgumentException => None
    }
  }

  // The AST has already compacted the key table. Scatter its Bloom decisions
  // back to original row ordinals before splitting the mask at row-group boundaries.
  def expand(mask: ColumnVector, hits: ColumnVector): ColumnVector = {
    if (hits.getRowCount == mask.getRowCount) {
      hits.incRefCount()
    } else {
      try {
        JniPackedPages.expandHybridBloomMask(mask, hits)
      } catch {
        case _: LinkageError =>
          val ids = withResource(Scalar.fromInt(0)) { zero =>
            ColumnVector.sequence(zero, mask.getRowCount.toInt)
          }
          val live = withResource(ids) { idCol =>
            withResource(new Table(idCol))(_.filter(mask))
          }
          withResource(live) { liveTbl =>
            require(liveTbl.getRowCount == hits.getRowCount)
            withResource(new Table(hits)) { src =>
              withResource(new Table(mask)) { dest =>
                withResource(src.scatter(liveTbl.getColumn(0), dest))(
                  _.getColumn(0).incRefCount())
              }
            }
          }
      }
    }
  }
}
