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

package com.nvidia.spark.rapids.fileio.hadoop

import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

import com.nvidia.spark.rapids.RapidsConf
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.SparkEnv
import org.apache.spark.network.util.ByteUnit
import org.apache.spark.network.util.JavaUtils
import org.apache.spark.sql.internal.SQLConf

/**
 * Classloader-safe availability and configuration helpers for S3 CRT I/O.
 *
 * Avoids importing `software.amazon.awssdk.*` directly so non-S3 runtimes without AWS SDK JARs
 * on the classpath never trigger `NoClassDefFoundError`.
 */
trait S3CrtPrefetchHandle extends AutoCloseable {
  def bindCurrentThread(): Unit
  def onFileFinished(pathStr: String): Unit
}

object S3CrtAvailability {
  private val STANDARD_S3A_FS_CLASS = "org.apache.hadoop.fs.s3a.S3AFileSystem"
  private val S3_ASYNC_CLIENT_CLASS = "software.amazon.awssdk.services.s3.S3AsyncClient"
  private val CRT_S3_CLIENT_CLASS = "software.amazon.awssdk.crt.s3.S3Client"

  private[hadoop] val managerLoaded = new AtomicBoolean(false)
  @volatile private[hadoop] var hasTestClientOverride: Boolean = false

  private lazy val sdkAndCrtOnClasspath: Boolean = {
    val loader = Option(Thread.currentThread().getContextClassLoader)
      .getOrElse(getClass.getClassLoader)
    try {
      Class.forName(S3_ASYNC_CLIENT_CLASS, false, loader)
      Class.forName(CRT_S3_CLIENT_CLASS, false, loader)
      true
    } catch {
      case _: ClassNotFoundException | _: LinkageError => false
    }
  }

  private lazy val sdkOnlyOnClasspath: Boolean = {
    val loader = Option(Thread.currentThread().getContextClassLoader)
      .getOrElse(getClass.getClassLoader)
    try {
      Class.forName(S3_ASYNC_CLIENT_CLASS, false, loader)
      true
    } catch {
      case _: ClassNotFoundException | _: LinkageError => false
    }
  }

  def isRuntimeAvailable: Boolean = {
    if (hasTestClientOverride) {
      sdkOnlyOnClasspath
    } else {
      sdkAndCrtOnClasspath
    }
  }

  def isS3Scheme(scheme: String): Boolean = {
    if (scheme == null) {
      false
    } else {
      val lower = scheme.toLowerCase(Locale.ROOT)
      lower == "s3" || lower == "s3a" || lower == "s3n"
    }
  }

  def isS3Path(path: Path): Boolean = {
    path != null && isS3Scheme(path.toUri.getScheme)
  }

  /**
   * Returns false when a test or custom connector overrides `fs.<scheme>.impl` to a non-S3A
   * FileSystem (such as local-disk credential test filesystems).
   */
  def usesStandardS3FileSystem(scheme: String, conf: Configuration): Boolean = {
    if (!isS3Scheme(scheme) || conf == null) {
      false
    } else if (conf.getBoolean("spark.cudf.io.s3.testAllowCustomFsImpl", false)) {
      true
    } else {
      val lower = scheme.toLowerCase(Locale.ROOT)
      val impl = conf.get(s"fs.$lower.impl")
      impl == null || impl == STANDARD_S3A_FS_CLASS
    }
  }

  def getRawConf(key: String, hadoopConf: Configuration): Option[String] = {
    val fromHadoop = if (hadoopConf != null) Option(hadoopConf.get(key)) else None
    fromHadoop.orElse {
      val sqlConfOpt = SQLConf.get
      if (sqlConfOpt != null && sqlConfOpt.contains(key)) {
        Some(sqlConfOpt.getConfString(key))
      } else {
        Option(SparkEnv.get).flatMap(_.conf.getOption(key))
      }
    }
  }

  def getBooleanConf(key: String, defaultVal: Boolean, hadoopConf: Configuration): Boolean = {
    getRawConf(key, hadoopConf)
      .map(_.trim.toBoolean)
      .getOrElse(defaultVal)
  }

  def getBytesConf(key: String, defaultBytes: Long, hadoopConf: Configuration): Long = {
    getRawConf(key, hadoopConf)
      .map(raw => JavaUtils.byteStringAs(raw.trim, ByteUnit.BYTE))
      .getOrElse(defaultBytes)
  }

  def getIntConf(key: String, defaultVal: Int, hadoopConf: Configuration): Int = {
    getRawConf(key, hadoopConf)
      .map(_.trim.toInt)
      .getOrElse(defaultVal)
  }

  def getDoubleConf(key: String, defaultVal: Double, hadoopConf: Configuration): Double = {
    getRawConf(key, hadoopConf)
      .map(_.trim.toDouble)
      .getOrElse(defaultVal)
  }

  def isWriteEnabled(scheme: String, conf: Configuration): Boolean = {
    usesStandardS3FileSystem(scheme, conf) &&
      getBooleanConf(RapidsConf.S3_CRT_WRITE_ENABLED.key, defaultVal = true, conf) &&
      isRuntimeAvailable
  }

  def isReadEnabled(scheme: String, conf: Configuration): Boolean = {
    usesStandardS3FileSystem(scheme, conf) &&
      getBooleanConf(RapidsConf.S3_CRT_READ_ENABLED.key, defaultVal = true, conf) &&
      isRuntimeAvailable
  }

  def isDirectCommitEnabled(scheme: String, conf: Configuration): Boolean = {
    isWriteEnabled(scheme, conf) &&
      getBooleanConf(RapidsConf.S3_DIRECT_COMMIT_ENABLED.key, defaultVal = true, conf)
  }

  def usesMagicCommitterStagingPath(path: Path): Boolean = {
    if (path == null) {
      false
    } else {
      val raw = Option(path.toUri.getPath).getOrElse(path.toString)
      raw.contains("/__magic")
    }
  }

  def openSmallFilePrefetchSessionIfAvailable(
      tc: org.apache.spark.TaskContext,
      files: Array[org.apache.spark.sql.execution.datasources.PartitionedFile],
      conf: Configuration): Option[S3CrtPrefetchHandle] = {
    if (tc == null || files == null || files.isEmpty || !isRuntimeAvailable) {
      None
    } else {
      val hasS3Small = files.exists { pf =>
        pf.fileSize > 0L && {
          val p = pf.filePath.toString()
          p.startsWith("s3:") || p.startsWith("s3a:") || p.startsWith("s3n:")
        }
      }
      if (!hasS3Small) None else S3CrtBatchPrefetcher.openSession(tc, files, conf)
    }
  }

  def openJavaLocationSessionIfAvailable(
      tc: org.apache.spark.TaskContext,
      buckets: Array[String],
      keys: Array[String],
      lengths: Array[Long],
      conf: Configuration): AutoCloseable = {
    if (tc == null || buckets == null || keys == null || lengths == null ||
        buckets.isEmpty || !isRuntimeAvailable) {
      () => ()
    } else {
      S3CrtBatchPrefetcher.openJavaLocationSession(tc, buckets, keys, lengths, conf)
    }
  }

  def shutdownIfLoaded(): Unit = {
    if (managerLoaded.get()) {
      S3CrtBatchPrefetcher.clearAll()
      S3CrtClientManager.shutdown()
    }
  }
}
