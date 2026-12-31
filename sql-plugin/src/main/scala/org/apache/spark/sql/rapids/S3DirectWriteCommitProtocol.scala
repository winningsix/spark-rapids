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

package org.apache.spark.sql.rapids

import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.fileio.ResolvingRapidsFileIO
import com.nvidia.spark.rapids.fileio.hadoop.{HadoopFileIO, S3CrtAvailability, S3CrtClientManager, S3Location}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.hadoop.mapreduce.{JobContext, TaskAttemptContext}
import software.amazon.awssdk.core.async.AsyncRequestBody
import software.amazon.awssdk.services.s3.model.PutObjectRequest

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.internal.io.{FileCommitProtocol, FileNameSpec}
import org.apache.spark.internal.io.FileCommitProtocol.TaskCommitMessage

private[rapids] final case class S3DirectTaskCommit(
    bucket: String,
    keys: Seq[String]) extends Serializable

/**
 * Direct-write `FileCommitProtocol` paired with `S3CrtOutputFile`.
 *
 * Tasks stream Parquet/ORC files directly to their final S3 object keys using unique attempt
 * filenames, coalesce per-file `PutObject` / `CompleteMultipartUpload` completion futures at
 * `commitTask()`, and batch-delete any objects created by a failed attempt in `abortTask()`.
 * Eliminates `_temporary` server-side S3 copy-renames and `.pending` marker storms.
 */
class S3DirectWriteCommitProtocol(
    jobId: String,
    outputPath: String,
    dynamicPartitionOverwrite: Boolean = false)
  extends FileCommitProtocol
  with Serializable
  with Logging {

  def this(jobId: String, outputPath: String) = this(jobId, outputPath, false)

  require(!dynamicPartitionOverwrite,
    "S3DirectWriteCommitProtocol does not support dynamicPartitionOverwrite=true")

  @transient private var committedOnDriver: ConcurrentHashMap[String, java.util.Set[String]] = _

  private def currentAttemptKey(taskContext: TaskAttemptContext): Long = {
    Option(TaskContext.get())
      .map(_.taskAttemptId())
      .getOrElse {
        val tid = taskContext.getTaskAttemptID
        (tid.getTaskID.getId.toLong << 16) ^ tid.getId.toLong
      }
  }

  override def setupJob(jobContext: JobContext): Unit = {
    committedOnDriver = new ConcurrentHashMap[String, java.util.Set[String]]()
  }

  override def onTaskCommit(taskCommit: TaskCommitMessage): Unit = {
    if (committedOnDriver != null && taskCommit != null) {
      taskCommit.obj match {
        case S3DirectTaskCommit(bucket, keys) if keys.nonEmpty =>
          val set = committedOnDriver.computeIfAbsent(
            bucket, _ => ConcurrentHashMap.newKeySet[String]())
          keys.foreach(set.add)
        case _ =>
      }
    }
  }

  override def commitJob(
      jobContext: JobContext,
      taskCommits: Seq[TaskCommitMessage]): Unit = {
    val conf = jobContext.getConfiguration
    val markSuccess = conf.getBoolean(
      "mapreduce.fileoutputcommitter.marksuccessfuljobs", true)
    if (markSuccess) {
      val successPath = new Path(outputPath, "_SUCCESS")
      val loc = S3CrtClientManager.parseS3Uri(successPath.toUri)
      val client = S3CrtClientManager.getClient(loc.bucket, conf)
      val req = PutObjectRequest.builder()
        .bucket(loc.bucket)
        .key(loc.key)
        .contentLength(0L)
        .build()
      try {
        client.putObject(req, AsyncRequestBody.empty()).get()
      } catch {
        case e: Exception =>
          throw S3CrtClientManager.toIOException(
            s"Failed writing _SUCCESS marker to $successPath", e)
      }
    }
    if (committedOnDriver != null) {
      committedOnDriver.clear()
    }
  }

  override def abortJob(jobContext: JobContext): Unit = {
    if (committedOnDriver != null) {
      val conf = jobContext.getConfiguration
      committedOnDriver.asScala.foreach { case (bucket, keySet) =>
        val keys = keySet.asScala.toSeq
        S3CrtClientManager.deleteKeysBestEffort(bucket, keys, conf)
      }
      committedOnDriver.clear()
    }
  }

  override def setupTask(taskContext: TaskAttemptContext): Unit = {
    S3CrtClientManager.beginTaskAttempt(currentAttemptKey(taskContext))
  }

  private def buildTaskFilePath(
      taskContext: TaskAttemptContext,
      dir: Option[String],
      prefix: String,
      suffix: String): String = {
    val split = taskContext.getTaskAttemptID.getTaskID.getId
    val attempt = Option(TaskContext.get())
      .map(_.attemptNumber())
      .getOrElse(taskContext.getTaskAttemptID.getId)
    val basename = taskContext.getConfiguration.get("mapreduce.output.basename", "part")
    val fileName = if (attempt > 0) {
      f"$prefix$basename-$split%05d-$jobId-a$attempt%d$suffix"
    } else {
      f"$prefix$basename-$split%05d-$jobId$suffix"
    }
    val base = new Path(outputPath)
    val parent = dir.map(d => new Path(base, d)).getOrElse(base)
    new Path(parent, fileName).toString
  }

  override def newTaskTempFile(
      taskContext: TaskAttemptContext,
      dir: Option[String],
      spec: FileNameSpec): String = {
    buildTaskFilePath(taskContext, dir, spec.prefix, spec.suffix)
  }

  @scala.annotation.nowarn(
    "msg=method newTaskTempFile in class FileCommitProtocol is deprecated"
  )
  override def newTaskTempFile(
      taskContext: TaskAttemptContext,
      dir: Option[String],
      ext: String): String = {
    buildTaskFilePath(taskContext, dir, "", ext)
  }

  override def newTaskTempFileAbsPath(
      taskContext: TaskAttemptContext,
      absoluteDir: String,
      spec: FileNameSpec): String = {
    val split = taskContext.getTaskAttemptID.getTaskID.getId
    val attempt = Option(TaskContext.get())
      .map(_.attemptNumber())
      .getOrElse(taskContext.getTaskAttemptID.getId)
    val basename = taskContext.getConfiguration.get("mapreduce.output.basename", "part")
    val fileName = f"${spec.prefix}$basename-$split%05d-$jobId-a$attempt%d${spec.suffix}"
    new Path(new Path(absoluteDir), fileName).toString
  }

  @scala.annotation.nowarn(
    "msg=method newTaskTempFileAbsPath in class FileCommitProtocol is deprecated"
  )
  override def newTaskTempFileAbsPath(
      taskContext: TaskAttemptContext,
      absoluteDir: String,
      ext: String): String = {
    newTaskTempFileAbsPath(taskContext, absoluteDir, FileNameSpec("", ext))
  }

  override def commitTask(taskContext: TaskAttemptContext): TaskCommitMessage = {
    val key = currentAttemptKey(taskContext)
    S3CrtClientManager.finishTaskAttempt(key) match {
      case Some(state) =>
        val locs: Seq[S3Location] = state.awaitAllPendingCloses()
        if (locs.isEmpty) {
          new TaskCommitMessage(S3DirectTaskCommit("", Seq.empty))
        } else {
          new TaskCommitMessage(
            S3DirectTaskCommit(locs.head.bucket, locs.map(_.key).distinct))
        }
      case None =>
        new TaskCommitMessage(S3DirectTaskCommit("", Seq.empty))
    }
  }

  override def abortTask(taskContext: TaskAttemptContext): Unit = {
    val key = currentAttemptKey(taskContext)
    S3CrtClientManager.finishTaskAttempt(key).foreach(_.abortAndCleanup())
  }
}

object S3DirectWriteCommitProtocol {
  private def usesDefaultHadoopRoute(
      rapidsConf: RapidsConf,
      hadoopConf: Configuration,
      targetPath: Path): Boolean = {
    val io = rapidsConf.fileIOConfig.load(hadoopConf)
    try {
      io match {
        case _: HadoopFileIO => true
        case r: ResolvingRapidsFileIO => r.usesHadoop(targetPath)
        case _ => false
      }
    } finally {
      try {
        io.close()
      } catch {
        case _: Exception =>
      }
    }
  }

  def instantiateOrDefault(
      defaultClassName: String,
      jobId: String,
      outputPath: String,
      dynamicPartitionOverwrite: Boolean,
      hasCustomPartitionLocations: Boolean,
      rapidsConf: RapidsConf,
      hadoopConf: Configuration): FileCommitProtocol = {
    val targetPath = new Path(outputPath)
    val scheme = targetPath.toUri.getScheme
    if (!dynamicPartitionOverwrite &&
        !hasCustomPartitionLocations &&
        S3CrtAvailability.isDirectCommitEnabled(scheme, hadoopConf) &&
        usesDefaultHadoopRoute(rapidsConf, hadoopConf, targetPath)) {
      new S3DirectWriteCommitProtocol(jobId, outputPath, dynamicPartitionOverwrite = false)
    } else {
      FileCommitProtocol.instantiate(
        defaultClassName,
        jobId = jobId,
        outputPath = outputPath,
        dynamicPartitionOverwrite = dynamicPartitionOverwrite)
    }
  }
}
