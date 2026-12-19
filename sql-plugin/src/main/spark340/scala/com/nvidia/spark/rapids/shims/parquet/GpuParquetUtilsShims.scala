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
{"spark":["340"],"carryForward":"sameMinor"}
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims.parquet

import java.nio.ByteBuffer

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.parquet.HMBInputFile
import org.apache.parquet.ParquetReadOptions
import org.apache.parquet.bytes.{ByteBufferInputStream, BytesUtils}
import org.apache.parquet.format.Util
import org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ParquetMetadata}
import org.apache.parquet.io.InputFile

object GpuParquetUtilsShims {
  // Building default options reloads Hadoop XML resources on newer Parquet. Share them
  // only for metadata reads. Page readers need their own codec factory and lifecycle.
  private lazy val footerOptions = ParquetReadOptions.builder()
    .withMetadataFilter(ParquetMetadataConverter.NO_FILTER).build()

  @scala.annotation.nowarn
  def readUnfilteredFooter(file: InputFile): ParquetMetadata =
    withResource(file.newStream()) { stream =>
      ParquetFileReader.readFooter(file, footerOptions, stream)
    }

  @scala.annotation.nowarn
  def readFilteredFooter(file: HMBInputFile): ParquetMetadata =
    withResource(file.newStream()) { stream =>
      // serializeThriftFile emits only PAR1, Thrift metadata, length and PAR1.
      // parquet-mr otherwise hashes every row group (including column statistics)
      // to reconstruct offsets that the native reader replaces with file-global ones.
      def readFile(): ParquetMetadata =
        ParquetFileReader.readFooter(file, footerOptions, stream)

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
          new ParquetMetadataConverter(footerOptions).fromParquetMetadata(metadata)
        }
      }
    }

  /**
   * Sets the given row index offset on the BlockMetaData.
   */
  def setRowIndexOffset(block: BlockMetaData, offset: Long): Unit = {
    block.setRowIndexOffset(offset)
  }

  /**
   * Gets the row index offset from the BlockMetaData.
   */
  def getRowIndexOffset(block: BlockMetaData): Long = block.getRowIndexOffset

  /**
   * Build a new BlockMetaData from an existing one, but with a new set of column chunks metadata.
   *
   * @param existingMetadata the existing BlockMetaData to copy row count and row index offset from
   * @param columns the new column chunks to reference in the new BlockMetaData
   * @return the new BlockMetaData
   */
  def newBlockMeta(
      existingMetadata: BlockMetaData,
      columns: Seq[ColumnChunkMetaData]): BlockMetaData = {
    val block = new BlockMetaData
    block.setRowCount(existingMetadata.getRowCount)
    block.setRowIndexOffset(existingMetadata.getRowIndexOffset)

    var totalSize: Long = 0
    columns.foreach { column =>
      block.addColumn(column)
      totalSize += column.getTotalUncompressedSize
    }
    block.setTotalByteSize(totalSize)

    block
  }
}
