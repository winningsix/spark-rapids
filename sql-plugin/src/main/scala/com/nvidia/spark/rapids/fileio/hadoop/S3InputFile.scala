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

import java.io.IOException
import java.net.URI
import java.util.OptionalLong

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{Arm, HostAlloc, IntRangeWithOffset, PerfIO, RangeWithOffset, SuffixRangeWithOffset}
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.SparkEnv
import org.apache.spark.network.util.JavaUtils
import org.apache.spark.sql.rapids.GpuTaskMetrics

/**
 * S3-backed `RapidsInputFile` for Hadoop-conf-driven (non-iceberg) reads.
 * {@code readVectored} issues batched byte-range GETs through the optimized
 * vectored-read path; the other operations delegate to the standard
 * `HadoopInputFile`.
 */
class S3InputFile private (
    delegate: HadoopInputFile,
    fileUri: URI,
    hadoopConf: Configuration)
  extends RapidsInputFile {

  private val taskMetrics = GpuTaskMetrics.get

  override def path(): String = delegate.path()

  @throws[IOException]
  override def getLength(): Long = delegate.getLength()

  @throws[IOException]
  override def getLastModificationTime(): OptionalLong = delegate.getLastModificationTime()

  @throws[IOException]
  override def open(): SeekableInputStream = delegate.open()

  @throws[IOException]
  override def readVectored(
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
    if (copyRanges.isEmpty) {
      return
    }
    val sliceBytes = S3InputFile.rangeSliceBytes
    val maxGapBytes = S3InputFile.maxGapCoalesceBytes
    val maxMergedBytes = math.max(sliceBytes, S3InputFile.maxMergedRangeBytes)
    if (maxGapBytes > 0L && copyRanges.size() > 1 &&
        S3InputFile.hasCoalesceableSmallGap(copyRanges, maxGapBytes, maxMergedBytes)) {
      S3InputFile.readWithSmallGapCoalescing(
        hadoopConf, fileUri, output, copyRanges, sliceBytes, maxGapBytes, maxMergedBytes,
        taskMetrics)
      return
    }
    val ranges = S3InputFile.sliceCopyRanges(copyRanges, sliceBytes)
    require(
      PerfIO.readToHostMemory(
        hadoopConf, output, fileUri, ranges,
        taskMetrics.perfioS3RequestLimiterMetricsRecorder).isDefined,
      "expected to use PerfIO to read")
    taskMetrics.recordPerfioS3BackendOnce()
  }

  /**
   * Issue a single suffix-range {@code GetObject} ({@code Range: bytes=-N}) for
   * the last {@code length} bytes. Avoids the {@code getLength()} round-trip the
   * default `RapidsInputFile#readTail` would make.
   */
  @throws[IOException]
  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    if (length == 0) {
      return
    }
    if (length < 0) {
      throw new IllegalArgumentException("length must be non-negative")
    }
    val ranges = Seq[RangeWithOffset](SuffixRangeWithOffset(length, /*destOffset*/ 0L))
    require(
      PerfIO.readToHostMemory(
        hadoopConf, output, fileUri, ranges,
        taskMetrics.perfioS3RequestLimiterMetricsRecorder).isDefined,
      "expected to use PerfIO to read")
    taskMetrics.recordPerfioS3BackendOnce()
  }
}

object S3InputFile {
  private val DEFAULT_S3_RANGE_SLICE_BYTES: Long = 8L * 1024L * 1024L
  private val DEFAULT_S3_MAX_GAP_COALESCE_BYTES: Long = 64L * 1024L
  private val DEFAULT_S3_MAX_MERGED_BYTES: Long = 16L * 1024L * 1024L

  private[hadoop] def rangeSliceBytes: Long = {
    Option(SparkEnv.get)
      .flatMap(e => e.conf.getOption("spark.cudf.perfio.s3.sliceBytes"))
      .map(JavaUtils.byteStringAsBytes)
      .filter(_ >= (256L << 10))
      .getOrElse(DEFAULT_S3_RANGE_SLICE_BYTES)
  }

  private[hadoop] def maxGapCoalesceBytes: Long = {
    Option(SparkEnv.get)
      .flatMap(e => e.conf.getOption("spark.cudf.perfio.s3.maxGapBytes"))
      .map(JavaUtils.byteStringAsBytes)
      .filter(_ >= 0L)
      .getOrElse(DEFAULT_S3_MAX_GAP_COALESCE_BYTES)
  }

  private[hadoop] def maxMergedRangeBytes: Long = {
    Option(SparkEnv.get)
      .flatMap(e => e.conf.getOption("spark.cudf.perfio.s3.maxMergedBytes"))
      .map(JavaUtils.byteStringAsBytes)
      .filter(_ >= (1L << 20))
      .getOrElse(DEFAULT_S3_MAX_MERGED_BYTES)
  }

  def sliceCopyRanges(
      copyRanges: java.util.List[RapidsInputFile.CopyRange],
      sliceBytes: Long): Seq[RangeWithOffset] = {
    val step = math.max(256L << 10, sliceBytes)
    val out = new scala.collection.mutable.ArrayBuffer[RangeWithOffset](copyRanges.size() * 2)
    val it = copyRanges.iterator()
    while (it.hasNext) {
      val r = it.next()
      var rem = r.getLength
      var inOff = r.getInputOffset
      var outOff = r.getOutputOffset
      while (rem > 0L) {
        val chunk = math.min(rem, step)
        out += IntRangeWithOffset(inOff, chunk, outOff)
        inOff += chunk
        outOff += chunk
        rem -= chunk
      }
    }
    out.toSeq
  }

  private def hasCoalesceableSmallGap(
      copyRanges: java.util.List[RapidsInputFile.CopyRange],
      maxGapBytes: Long,
      maxMergedBytes: Long): Boolean = {
    var i = 1
    while (i < copyRanges.size()) {
      val prev = copyRanges.get(i - 1)
      val curr = copyRanges.get(i)
      val gap = curr.getInputOffset - (prev.getInputOffset + prev.getLength)
      if (gap > 0L && gap <= maxGapBytes &&
          prev.getLength + gap + curr.getLength <= maxMergedBytes) {
        return true
      }
      i += 1
    }
    false
  }

  private def readWithSmallGapCoalescing(
      hadoopConf: Configuration,
      fileUri: URI,
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange],
      sliceBytes: Long,
      maxGapBytes: Long,
      maxMergedBytes: Long,
      taskMetrics: GpuTaskMetrics): Unit = {
    val sorted = new java.util.ArrayList[RapidsInputFile.CopyRange](copyRanges)
    sorted.sort(java.util.Comparator.comparingLong[RapidsInputFile.CopyRange](_.getInputOffset))
    val directRanges = new java.util.ArrayList[RapidsInputFile.CopyRange](sorted.size())
    val mergedGroups = new scala.collection.mutable.ArrayBuffer[(Long, Long, Int, Int)]()
    var scratchBytes = 0L
    var idx = 0
    while (idx < sorted.size()) {
      val first = sorted.get(idx)
      val spanStart = first.getInputOffset
      var spanEnd = spanStart + first.getLength
      var endIdx = idx + 1
      var stopGroup = false
      while (endIdx < sorted.size() && !stopGroup) {
        val nxt = sorted.get(endIdx)
        val gap = nxt.getInputOffset - spanEnd
        val candLen = (nxt.getInputOffset + nxt.getLength) - spanStart
        if (gap >= 0L && gap <= maxGapBytes && candLen <= maxMergedBytes) {
          spanEnd = math.max(spanEnd, nxt.getInputOffset + nxt.getLength)
          endIdx += 1
        } else {
          stopGroup = true
        }
      }
      if (endIdx - idx == 1) {
        directRanges.add(first)
      } else {
        val spanLen = spanEnd - spanStart
        mergedGroups += ((spanStart, spanLen, idx, endIdx))
        scratchBytes += spanLen
      }
      idx = endIdx
    }

    if (scratchBytes <= 0L) {
      val ranges = sliceCopyRanges(directRanges, sliceBytes)
      require(
        PerfIO.readToHostMemory(
          hadoopConf, output, fileUri, ranges,
          taskMetrics.perfioS3RequestLimiterMetricsRecorder).isDefined,
        "expected to use PerfIO to read")
      taskMetrics.recordPerfioS3BackendOnce()
      return
    }

    Arm.withResource(HostAlloc.alloc(scratchBytes, preferPinned = false)) { scratch =>
      val scratchCopies = new java.util.ArrayList[RapidsInputFile.CopyRange](mergedGroups.size)
      var scratchOff = 0L
      mergedGroups.foreach { case (spanStart, spanLen, _, _) =>
        scratchCopies.add(new RapidsInputFile.CopyRange(spanStart, spanLen, scratchOff))
        scratchOff += spanLen
      }
      if (!directRanges.isEmpty) {
        val dSlices = sliceCopyRanges(directRanges, sliceBytes)
        require(
          PerfIO.readToHostMemory(
            hadoopConf, output, fileUri, dSlices,
            taskMetrics.perfioS3RequestLimiterMetricsRecorder).isDefined,
          "expected to use PerfIO to read")
      }
      val sSlices = sliceCopyRanges(scratchCopies, sliceBytes)
      require(
        PerfIO.readToHostMemory(
          hadoopConf, scratch, fileUri, sSlices,
          taskMetrics.perfioS3RequestLimiterMetricsRecorder).isDefined,
        "expected to use PerfIO to read")
      taskMetrics.recordPerfioS3BackendOnce()

      var readScratchOff = 0L
      mergedGroups.foreach { case (spanStart, spanLen, gStart, gEnd) =>
        var k = gStart
        while (k < gEnd) {
          val r = sorted.get(k)
          output.copyFromHostBuffer(
            r.getOutputOffset,
            scratch,
            readScratchOff + (r.getInputOffset - spanStart),
            r.getLength)
          k += 1
        }
        readScratchOff += spanLen
      }
    }
  }

  @throws[IOException]
  def create(filePath: Path, conf: Configuration): S3InputFile = {
    new S3InputFile(HadoopInputFile.create(filePath, conf), filePath.toUri, conf)
  }

  @throws[IOException]
  def create(filePath: Path, conf: Configuration, length: Long): S3InputFile = {
    new S3InputFile(HadoopInputFile.create(filePath, conf, length), filePath.toUri, conf)
  }
}
