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
{"spark":["330"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims.parquet

import com.nvidia.spark.rapids.parquet.HMBInputFile
import org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ParquetMetadata}
import org.apache.parquet.io.InputFile

object GpuParquetUtilsShims {
  // Parquet 1.12.2 does not expose the overload that accepts prebuilt read options.
  @scala.annotation.nowarn
  def readUnfilteredFooter(file: InputFile): ParquetMetadata =
    ParquetFileReader.readFooter(file, ParquetMetadataConverter.NO_FILTER)

  def readFilteredFooter(file: HMBInputFile): ParquetMetadata = readUnfilteredFooter(file)

  /**
   * Sets the given row index offset on the BlockMetaData. No-op for Spark 3.3.x.
   */
  def setRowIndexOffset(block: BlockMetaData, offset: Long): Unit = {
    // Row index offsets are not available in Spark 3.3.x.
  }

  /**
   * Gets the row index offset from the BlockMetaData. Not available in Spark 3.3.x.
   */
  def getRowIndexOffset(block: BlockMetaData): Long = {
    throw new UnsupportedOperationException("Row index offsets are not available in Spark 3.3.x")
  }

  /**
   * Build a new BlockMetaData from an existing one, but with a new set of column chunks metadata.
   *
   * @param existingMetadata the existing BlockMetaData to copy row index offset from
   * @param columns the new column chunks to reference in the new BlockMetaData
   * @return the new BlockMetaData
   */
  def newBlockMeta(
      existingMetadata: BlockMetaData,
      columns: Seq[ColumnChunkMetaData]): BlockMetaData = {
    val block = new BlockMetaData
    block.setRowCount(existingMetadata.getRowCount)

    var totalSize: Long = 0
    columns.foreach { column =>
      block.addColumn(column)
      totalSize += column.getTotalUncompressedSize
    }
    block.setTotalByteSize(totalSize)

    block
  }
}
