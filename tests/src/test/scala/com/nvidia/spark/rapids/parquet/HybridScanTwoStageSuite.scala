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

import java.util.{List => JList, Map => JMap}
import java.util.concurrent.ConcurrentLinkedQueue

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, RapidsConf, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO
import com.nvidia.spark.rapids.jni.fileio.{RapidsFileIO, RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.rapids.GpuFileSourceScanExec

object HybridCountingIO {
  val reads = new ConcurrentLinkedQueue[(Long, Long)]()
}

/** Observe the final coalesced ranges passed to FileIO, excluding footer reads. */
class HybridCountingIO(options: JMap[String, String]) extends RapidsFileIO {
  private val local = new HadoopFileIO(new Configuration())
  override def newInputFile(location: String): RapidsInputFile = {
    val file = local.newInputFile(location)
    new RapidsInputFile {
      override def path(): String = location
      override def getLength: Long = file.getLength
      override def open(): SeekableInputStream = file.open()
      override def readTail(n: Long, out: HostMemoryBuffer): Unit = file.readTail(n, out)
      override def readVectored(out: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
        file.readVectored(out, ranges)
        ranges.asScala.foreach(r => HybridCountingIO.reads.add((r.getInputOffset, r.getLength)))
      }
    }
  }
}

class HybridScanTwoStageSuite extends SparkQueryCompareTestSuite {
  test("only unindexed local files and unindexed FileCache reads keep payload in parallel fetch") {
    import HybridScanPipeline.stageParallelRead
    val local = new java.net.URI("file:///data.parquet")
    val remote = new java.net.URI("s3a://bucket/data.parquet")
    assert(!stageParallelRead(local, 0L))
    assert(stageParallelRead(local, 128L))
    assert(stageParallelRead(remote, 0L))
    assert(!stageParallelRead(remote, 0L, fileCacheEnabled = true))
    assert(stageParallelRead(remote, 128L, fileCacheEnabled = true))
    assert(stageParallelRead(new java.net.URI("/data.parquet"), 0L))
    assert(!stageParallelRead(new java.net.URI("/data.parquet"), 0L, fileCacheEnabled = true))
  }

  for (mode <- Seq("PERFILE", "MULTITHREADED"); clustered <- Seq(true, false)) {
    test(s"$mode selective reads clustered=$clustered") {
      withTempPath { dir =>
        withCpuSparkSession { spark =>
          // Outliers keep min/max inconclusive even for a key absent from a group.
          val key = if (clustered) "id" else "(id * 7919) % 20000"
          spark.range(0, 20000, 1, 1).selectExpr(
            "sha2(cast(id as string), 256) AS payload",
            s"IF(id % 100 = 0, -1L, IF(id % 100 = 1, 30000L, $key)) AS k",
            "IF(id % 2 = 0, null, id) AS nullable_id", "id")
            .write.option("parquet.block.size", 65536).option("parquet.page.size", 4096)
            .option("parquet.enable.dictionary", false).parquet(dir.getPath)
        }
        val path = new Path(dir.listFiles().find(_.getName.endsWith(".parquet")).get.toURI)
        val payloadRanges = withResource(ParquetFileReader.open(
            HadoopInputFile.fromPath(path, new Configuration()))) { reader =>
          reader.getFooter.getBlocks.asScala.map { group =>
            val col = group.getColumns.get(0)
            assert(col.getOffsetIndexReference != null)
            (col.getStartingPos, col.getTotalSize)
          }.toList
        }
        assert(payloadRanges.size > 5)

        def run(twoStage: Boolean, where: String): (List[Row], Long, Long, Int) = {
          val conf = new SparkConf()
            .set(RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key, "true")
            .set(RapidsConf.PARQUET_HYBRID_SCAN_TWO_STAGE_ENABLED.key, twoStage.toString)
            .set(RapidsConf.TEST_PARQUET_HYBRID_SCAN_FAIL_ON_FALLBACK.key, "true")
            .set(RapidsConf.PARQUET_READER_TYPE.key, mode)
            .set(RapidsConf.FILE_IO_IMPL.key, classOf[HybridCountingIO].getName)
            .set(RapidsConf.METRICS_LEVEL.key, "DEBUG")
            .set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "6000")
            .set(RapidsConf.CHUNKED_READER.key, "false")
            .set("spark.sql.adaptive.enabled", "false")
          withGpuSparkSession({ spark =>
            spark.read.parquet(dir.getPath).createOrReplaceTempView("hybrid_probe")
            val df = spark.sql(s"SELECT * FROM hybrid_probe WHERE $where")
            HybridCountingIO.reads.clear()
            val rows = df.collect().toList.sortBy(_.getLong(3))
            val scan = df.queryExecution.executedPlan.collectFirst {
              case s: GpuFileSourceScanExec => s
            }.get
            val requested = scan.metrics(GpuMetric.HYBRID_SCAN_BYTES_REQUESTED).value
            val reads = HybridCountingIO.reads.iterator().asScala.toList
            val bytes = reads.map(_._2).sum
            val touched = payloadRanges.count { case (start, size) =>
              reads.exists { case (pos, n) => pos < start + size && start < pos + n }
            }
            info(s"$mode clustered=$clustered staged=$twoStage where=$where " +
              s"rows=${rows.size} requested=$requested fetched=$bytes payloadGroups=$touched")
            assert(requested > 0 && bytes > 0)
            (rows, requested, bytes, touched)
          }, conf)
        }

        for (where <- Seq("k = 1234", "k >= 1234 AND k <= 1234", "k = 25000")) {
          val baseline = run(false, where)
          val staged = run(true, where)
          assert(baseline._1 == staged._1)
          assert(staged._2 < baseline._2 / 2 && staged._3 < baseline._3 / 2)
          if (where == "k = 25000") {
            assert(staged._1.isEmpty && staged._4 == 0)
          } else {
            assert(staged._1.size == 1 && staged._4 == 1)
            assert(staged._1.head.getLong(1) == 1234L)
            assert(staged._1.head.isNullAt(2))
          }
        }
        val all = run(true, "k >= -1")
        assert(all._1.size == 20000 && all._4 == payloadRanges.size)
      }
    }
  }

  test("MULTITHREADED FileCache HybridScan preserves CPU parity") {
    withTempPath { dir =>
      var expected: List[Row] = Nil
      withCpuSparkSession { spark =>
        spark.range(0, 8000, 1, 2).selectExpr(
          "sha2(cast(id as string), 256) AS payload",
          "id AS k")
          .write.option("parquet.block.size", 65536).option("parquet.page.size", 4096)
          .option("parquet.enable.dictionary", false).parquet(dir.getPath)
        expected = spark.read.parquet(dir.getPath)
          .filter("k >= 100 AND k < 500").select("k", "payload")
          .collect().toList.sortBy(_.getLong(0))
      }
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key, "true")
        .set(RapidsConf.PARQUET_HYBRID_SCAN_TWO_STAGE_ENABLED.key, "true")
        .set(RapidsConf.TEST_PARQUET_HYBRID_SCAN_FAIL_ON_FALLBACK.key, "true")
        .set(RapidsConf.PARQUET_READER_TYPE.key, "MULTITHREADED")
        .set(RapidsConf.CHUNKED_READER.key, "false")
        .set("spark.cudf.filecache.enabled", "true")
      withGpuSparkSession({ spark =>
        val actual = spark.read.parquet(dir.getPath)
          .filter("k >= 100 AND k < 500").select("k", "payload")
          .collect().toList.sortBy(_.getLong(0))
        assert(actual == expected && actual.size == 400)
      }, conf)
    }
  }
}
