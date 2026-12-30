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

package com.nvidia.spark.rapids.shims.parquet

import java.nio.file.Paths

import com.nvidia.spark.rapids.Arm
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.ParquetReadOptions
import org.apache.parquet.conf.HadoopParquetConfiguration
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.metadata.ParquetMetadata
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.io.{InputFile, LocalInputFile}

// Scope the default Hadoop configuration once per JVM. Each reader closes its
// codec factory, so workers still build independent ParquetReadOptions instances.
private[rapids] object ParquetKeyReaderFactory {
  private lazy val sharedDefaults = new HadoopParquetConfiguration()

  def warmup(): Unit = {
    val _ = sharedDefaults
  }

  def toInputFile(p: Path, hadoopConf: Configuration): InputFile = {
    val uri = p.toUri
    if (uri.getScheme == "file" && (uri.getAuthority == null || uri.getAuthority.isEmpty)) {
      new LocalInputFile(Paths.get(uri))
    } else {
      HadoopInputFile.fromPath(p, hadoopConf)
    }
  }
}

private[rapids] final class ParquetKeyReaderFactory {
  def open(file: InputFile): ParquetFileReader =
    ParquetFileReader.open(
      file, ParquetReadOptions.builder(ParquetKeyReaderFactory.sharedDefaults).build())

  def open(file: InputFile, meta: ParquetMetadata): ParquetFileReader = {
    val opts = ParquetReadOptions.builder(ParquetKeyReaderFactory.sharedDefaults).build()
    Arm.closeOnExcept(file.newStream()) { stream =>
      ParquetFileReader.open(file, meta, opts, stream)
    }
  }
}
