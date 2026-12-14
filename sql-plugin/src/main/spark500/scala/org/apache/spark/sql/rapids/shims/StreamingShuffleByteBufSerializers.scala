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

import java.io.{DataInputStream, DataOutputStream}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{Cuda, HostColumnVector, HostMemoryBuffer, JCudfSerialization}
import ai.rapids.cudf.JCudfSerialization.SerializedTableHeader
import com.nvidia.spark.rapids.{GpuColumnarBatchSerializerInstance, GpuColumnVector, GpuMetric, KudoGpuSerializerInstance, KudoSerializedTableColumn, KudoSerializerInstance, NvtxRegistry, RapidsHostColumnVector, SerializedTableColumn, SlicedGpuColumnVector, SlicedSerializedColumnVector}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.KudoSerializedTableColumn.SER_CHECK_SCHEMA
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.jni.kudo.{KudoSerializer, KudoTableHeader, WriteInput}
import io.netty.buffer.{ByteBuf, ByteBufInputStream, ByteBufOutputStream}

import org.apache.spark.TaskContext
import org.apache.spark.shuffle.streaming.StreamingShuffleSerializerInstance
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase.{METRIC_DATA_SIZE, METRIC_SHUFFLE_DESER_STREAM_TIME, METRIC_SHUFFLE_SER_COPY_BUFFER_TIME, METRIC_SHUFFLE_SER_STREAM_TIME}
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Shared Kudo reader state across DataMessages within one `SerializerInstance` so streaming
 * shuffle avoids per-message `BufferedInputStream` copies, `TaskCompletionListener` accumulation,
 * and repeated host staging allocations.
 */
private[shims] final class StreamingKudoByteBufReader(deserTime: GpuMetric) {
  private val firstBatchesSizes = new ArrayBuffer[Long](5)
  private val sharedBufferSampleCount: Int = 5
  private val sharedBufferTriggerSize: Int = 1 << 20
  private val sharedBufferMinSize: Int = 1 << 20
  private val sharedBufferMaxSize: Int = 20 << 20
  private var sharedBuffer: Option[HostMemoryBuffer] = None
  private var sharedBufferAllocatedSize: Int = 0
  private var sharedBufferCurrentUse: Int = 0
  private var completionRegistered: Boolean = false

  private def registerCompletionIfNeeded(): Unit = {
    if (!completionRegistered) {
      completionRegistered = true
      Option(TaskContext.get()).foreach { tc =>
        onTaskCompletion(tc) {
          sharedBuffer.foreach(_.close())
          sharedBuffer = None
        }
      }
    }
  }

  private def allocateHostWithRetry(size: Int): HostMemoryBuffer = {
    withRetryNoSplit[HostMemoryBuffer] {
      HostMemoryBuffer.allocate(size, false)
    }
  }

  private def acquireHostBuffer(totalDataLen: Int): HostMemoryBuffer = {
    if (sharedBuffer.isEmpty) {
      closeOnExcept(allocateHostWithRetry(totalDataLen)) { allocated =>
        if (firstBatchesSizes.length < sharedBufferSampleCount) {
          firstBatchesSizes += totalDataLen
          if (firstBatchesSizes.length == sharedBufferSampleCount) {
            val maxSize = firstBatchesSizes.max
            if (maxSize < sharedBufferTriggerSize) {
              val avgSize = firstBatchesSizes.sum / firstBatchesSizes.length
              sharedBufferAllocatedSize = math.min(
                sharedBufferMaxSize,
                math.max(sharedBufferMinSize, (avgSize * 10).toInt))
              registerCompletionIfNeeded()
              sharedBuffer = Some(allocateHostWithRetry(sharedBufferAllocatedSize))
              sharedBufferCurrentUse = 0
            }
          }
        }
        allocated
      }
    } else if (totalDataLen > sharedBufferAllocatedSize / 2) {
      allocateHostWithRetry(totalDataLen)
    } else {
      if (sharedBufferCurrentUse + totalDataLen > sharedBufferAllocatedSize) {
        sharedBuffer.get.close()
        sharedBufferCurrentUse = 0
        sharedBuffer = Some(allocateHostWithRetry(sharedBufferAllocatedSize))
      }
      val slice = sharedBuffer.get.slice(sharedBufferCurrentUse, totalDataLen)
      sharedBufferCurrentUse += totalDataLen
      slice
    }
  }

  def iteratorFromByteBuf(input: ByteBuf): Iterator[(Any, Any)] = {
    val dIn = new DataInputStream(new ByteBufInputStream(input))
    new Iterator[(Any, Any)] {
      private var nextHeader: Option[KudoTableHeader] = None
      private var exhausted: Boolean = false

      private def ensureHeader(): Unit = {
        if (!exhausted && nextHeader.isEmpty) {
          if (!input.isReadable) {
            exhausted = true
          } else {
            deserTime.ns {
              NvtxRegistry.READ_HEADER {
                val hdr = Option(KudoTableHeader.readFrom(dIn).orElse(null))
                if (hdr.isDefined) {
                  nextHeader = hdr
                } else {
                  exhausted = true
                }
              }
            }
          }
        }
      }

      override def hasNext: Boolean = {
        ensureHeader()
        nextHeader.isDefined
      }

      override def next(): (Any, Any) = {
        if (!hasNext) {
          throw new NoSuchElementException("Walked off of the end...")
        }
        val batch = deserTime.ns {
          NvtxRegistry.READ_BATCH {
            val header = nextHeader.get
            nextHeader = None
            val totalLen = header.getTotalDataLen
            if (header.getNumColumns > 0) {
              val buffer = acquireHostBuffer(totalLen)
              closeOnExcept(buffer) { _ =>
                if (totalLen > 0) {
                  input.readBytes(buffer.asByteBuffer(0, totalLen))
                }
                KudoSerializedTableColumn.from(header, buffer)
              }
            } else {
              KudoSerializedTableColumn.from(header, null)
            }
          }
        }
        (0, batch)
      }
    }
  }
}

private[shims] final class KudoGpuStreamingSerializerInstance(
    metrics: Map[String, GpuMetric],
    dataTypes: Array[DataType])
  extends KudoGpuSerializerInstance(metrics, dataTypes)
  with StreamingShuffleSerializerInstance {

  private val streamDataSize = metrics(METRIC_DATA_SIZE)
  private val streamSerTime = metrics(METRIC_SHUFFLE_SER_STREAM_TIME)
  private val streamDeserTime = metrics(METRIC_SHUFFLE_DESER_STREAM_TIME)
  private lazy val byteBufReader = new StreamingKudoByteBufReader(streamDeserTime)

  override def writeValueToByteBuf(value: Any, output: ByteBuf): Unit = streamSerTime.ns {
    NvtxRegistry.GPU_KUDO_WRITE_BUFFERS {
      val batch = value.asInstanceOf[ColumnarBatch]
      if (batch.numCols() > 0) {
        batch.column(0) match {
          case vector: SlicedSerializedColumnVector =>
            val data = vector.getWrap
            val dataLen = data.getLength.toInt
            streamDataSize += dataLen
            if (dataLen > 0) {
              output.ensureWritable(dataLen)
              output.writeBytes(data.asByteBuffer(0, dataLen))
            }
          case _ =>
        }
      } else {
        val out = new ByteBufOutputStream(output)
        streamDataSize += KudoSerializer.writeRowCountToStream(out, batch.numRows())
      }
    }
  }

  override def keyValueIteratorFromByteBuf(input: ByteBuf): Iterator[(Any, Any)] =
    byteBufReader.iteratorFromByteBuf(input)
}

private[shims] final class KudoHostStreamingSerializerInstance(
    metrics: Map[String, GpuMetric],
    dataTypes: Array[DataType],
    measureBufferCopyTime: Boolean)
  extends KudoSerializerInstance(metrics, dataTypes, measureBufferCopyTime)
  with StreamingShuffleSerializerInstance {

  private val streamDataSize = metrics(METRIC_DATA_SIZE)
  private val streamSerTime = metrics(METRIC_SHUFFLE_SER_STREAM_TIME)
  private val streamSerCopyBufferTime = metrics(METRIC_SHUFFLE_SER_COPY_BUFFER_TIME)
  private val streamDeserTime = metrics(METRIC_SHUFFLE_DESER_STREAM_TIME)
  private lazy val streamKudo = if (dataTypes.nonEmpty) {
    Some(new KudoSerializer(GpuColumnVector.from(dataTypes)))
  } else {
    None
  }
  private lazy val byteBufReader = new StreamingKudoByteBufReader(streamDeserTime)

  override def writeValueToByteBuf(value: Any, output: ByteBuf): Unit = streamSerTime.ns {
    val batch = value.asInstanceOf[ColumnarBatch]
    if (SER_CHECK_SCHEMA) {
      val actualTypes = GpuColumnVector.extractTypes(batch)
      if (!dataTypes.sameElements(actualTypes)) {
        throw new IllegalStateException(
          s"Kudo writer got a mismatched batch, types: [${actualTypes.mkString("; ")}], " +
            s"but expected types: [${dataTypes.mkString("; ")}].")
      }
    }
    val out = new ByteBufOutputStream(output)
    val numColumns = batch.numCols()
    val columns: Array[HostColumnVector] = new Array(numColumns)
    withResource(new ArrayBuffer[AutoCloseable](numColumns)) { toClose =>
      var startRow = 0
      val numRows = batch.numRows()
      if (numColumns > 0) {
        val firstCol = batch.column(0)
        if (firstCol.isInstanceOf[SlicedGpuColumnVector]) {
          startRow = firstCol.asInstanceOf[SlicedGpuColumnVector].getStart
          for (i <- 0 until numColumns) {
            columns(i) = batch.column(i).asInstanceOf[SlicedGpuColumnVector].getBase
          }
        } else {
          for (i <- 0 until numColumns) {
            batch.column(i) match {
              case gpu: GpuColumnVector =>
                val cpu = gpu.copyToHostAsync(Cuda.DEFAULT_STREAM)
                toClose += cpu
                columns(i) = cpu.getBase
              case cpu: RapidsHostColumnVector =>
                columns(i) = cpu.getBase
            }
          }
          Cuda.DEFAULT_STREAM.sync()
        }
        NvtxRegistry.SERIALIZE_BATCH {
          val writeInput = WriteInput.builder
            .setColumns(columns)
            .setOutputStream(out)
            .setNumRows(numRows)
            .setRowOffset(startRow)
            .setMeasureCopyBufferTime(measureBufferCopyTime)
            .build
          val writeMetric = streamKudo
            .getOrElse(throw new IllegalStateException("Kudo serializer not initialized."))
            .writeToStreamWithMetrics(writeInput)
          streamDataSize += writeMetric.getWrittenBytes
          if (measureBufferCopyTime) {
            streamSerCopyBufferTime += writeMetric.getCopyBufferTime
          }
        }
      } else {
        NvtxRegistry.SERIALIZE_ROW_ONLY_BATCH {
          streamDataSize += KudoSerializer.writeRowCountToStream(out, numRows)
        }
      }
    }
  }

  override def keyValueIteratorFromByteBuf(input: ByteBuf): Iterator[(Any, Any)] =
    byteBufReader.iteratorFromByteBuf(input)
}

private[shims] final class JCudfStreamingSerializerInstance(
    metrics: Map[String, GpuMetric])
  extends GpuColumnarBatchSerializerInstance(metrics)
  with StreamingShuffleSerializerInstance {

  private val streamDataSize = metrics(METRIC_DATA_SIZE)
  private val streamSerTime = metrics(METRIC_SHUFFLE_SER_STREAM_TIME)
  private val streamDeserTime = metrics(METRIC_SHUFFLE_DESER_STREAM_TIME)

  override def writeValueToByteBuf(value: Any, output: ByteBuf): Unit = streamSerTime.ns {
    val batch = value.asInstanceOf[ColumnarBatch]
    val dOut = new DataOutputStream(new ByteBufOutputStream(output))
    val numColumns = batch.numCols()
    val columns: Array[HostColumnVector] = new Array(numColumns)
    val toClose = new ArrayBuffer[AutoCloseable](numColumns)
    try {
      var startRow = 0
      val numRows = batch.numRows()
      if (numColumns > 0) {
        val firstCol = batch.column(0)
        if (firstCol.isInstanceOf[SlicedGpuColumnVector]) {
          startRow = firstCol.asInstanceOf[SlicedGpuColumnVector].getStart
          for (i <- 0 until numColumns) {
            columns(i) = batch.column(i).asInstanceOf[SlicedGpuColumnVector].getBase
          }
        } else {
          for (i <- 0 until numColumns) {
            batch.column(i) match {
              case gpu: GpuColumnVector =>
                val cpu = gpu.copyToHost()
                toClose += cpu
                columns(i) = cpu.getBase
              case cpu: RapidsHostColumnVector =>
                columns(i) = cpu.getBase
            }
          }
        }
        streamDataSize += JCudfSerialization.getSerializedSizeInBytes(columns, startRow, numRows)
        NvtxRegistry.COLUMNAR_BATCH_SERIALIZE {
          JCudfSerialization.writeToStream(columns, dOut, startRow, numRows)
        }
      } else {
        NvtxRegistry.COLUMNAR_BATCH_SERIALIZE_ROW_ONLY {
          JCudfSerialization.writeRowsToStream(dOut, numRows)
        }
      }
      dOut.flush()
    } finally {
      toClose.safeClose()
    }
  }

  override def keyValueIteratorFromByteBuf(input: ByteBuf): Iterator[(Any, Any)] = {
    val dIn = new DataInputStream(new ByteBufInputStream(input))
    new Iterator[(Any, Any)] {
      private var nextHeader: Option[SerializedTableHeader] = None
      private var exhausted: Boolean = false

      private def ensureHeader(): Unit = {
        if (!exhausted && nextHeader.isEmpty) {
          if (!input.isReadable) {
            exhausted = true
          } else {
            streamDeserTime.ns {
              NvtxRegistry.READ_HEADER {
                val hdr = new SerializedTableHeader(dIn)
                if (hdr.wasInitialized) {
                  nextHeader = Some(hdr)
                } else {
                  exhausted = true
                }
              }
            }
          }
        }
      }

      override def hasNext: Boolean = {
        ensureHeader()
        nextHeader.isDefined
      }

      override def next(): (Any, Any) = {
        if (!hasNext) {
          throw new NoSuchElementException("Walked off of the end...")
        }
        val batch = streamDeserTime.ns {
          NvtxRegistry.READ_BATCH {
            val header = nextHeader.get
            nextHeader = None
            val dataLen = header.getDataLen
            if (header.getNumColumns > 0) {
              closeOnExcept(HostMemoryBuffer.allocate(dataLen, false)) { hostBuffer =>
                if (dataLen > 0 && dataLen <= Int.MaxValue) {
                  input.readBytes(hostBuffer.asByteBuffer(0, dataLen.toInt))
                } else if (dataLen > 0) {
                  JCudfSerialization.readTableIntoBuffer(dIn, header, hostBuffer)
                }
                SerializedTableColumn.from(header, hostBuffer)
              }
            } else {
              SerializedTableColumn.from(header)
            }
          }
        }
        (0, batch)
      }
    }
  }
}
