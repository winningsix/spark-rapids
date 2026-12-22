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

import java.nio.file.Files
import java.util.Properties
import java.util.concurrent.{ConcurrentHashMap, CyclicBarrier, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.concurrent.{Await, ExecutionContext, Future}
import scala.concurrent.duration._

import org.scalatest.funsuite.AnyFunSuite
import org.slf4j.LoggerFactory

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.scheduler.{SparkListener, SparkListenerStageCompleted, SparkListenerStageSubmitted}
import org.apache.spark.shuffle.streaming.StreamingShuffleHandle
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.expressions.ScalaUDF
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.exchange.{ShuffleExchangeExec, StreamingGroupCapacity, StreamingStageGroupPlanning}
import org.apache.spark.util.Utils

class MultiTenantHybridRtmSuite extends AnyFunSuite {
  test("siblings share a root watermark but hold slots until each action finishes") {
    val capacity = new StreamingGroupCapacity(2)
    val properties = new Properties()
    assert(StreamingStageGroupPlanning.executionId(properties.getProperty).isEmpty)
    properties.setProperty(SQLExecution.EXECUTION_ID_KEY, "11")
    assert(StreamingStageGroupPlanning.executionId(properties.getProperty).contains("11"))
    properties.setProperty(SQLExecution.EXECUTION_ROOT_ID_KEY, "10")
    val root = StreamingStageGroupPlanning.executionId(properties.getProperty)
    assert(root.contains("10"))

    val first = capacity.acquire(3, 5, 12, root).get
    val sibling = capacity.acquire(1, 4, 12, root).get
    assert(capacity.acquire(1, 4, 12, Some("10")).isEmpty)
    val other = capacity.acquire(1, 3, 12, Some("20")).get
    first()
    assert(capacity.acquire(1, 5, 12, Some("30")).isEmpty)
    sibling()
    capacity.acquire(1, 9, 12, Some("30")).get.apply()
    other()
  }

  test("reserve consumers plus producer progress atomically, without charging rejected work") {
    val capacity = new StreamingGroupCapacity(2)
    assert(capacity.acquire(1, 5, 4).isEmpty)
    val release = capacity.acquire(1, 5, 10).get
    assert(capacity.acquire(1, 6, 10).isEmpty)
    assert(capacity.acquire(2, 4, 10).isEmpty)
    val second = capacity.acquire(1, 5, 10).get
    assert(capacity.acquire(1, 1, 100).isEmpty)
    second()
    release()
    capacity.acquire(2, 10, 10).get.apply()
  }

  test("eight concurrent tenants cannot race past the watermark") {
    val capacity = new StreamingGroupCapacity(2)
    val pool = Executors.newFixedThreadPool(8)
    implicit val ec: ExecutionContext = ExecutionContext.fromExecutor(pool)
    val barrier = new CyclicBarrier(8)
    try {
      val tenants = Future.sequence((1 to 8).map { _ =>
        Future {
          barrier.await(10, TimeUnit.SECONDS)
          val lease = capacity.acquire(1, 3, 32)
          try {
            barrier.await(10, TimeUnit.SECONDS)
            lease.isDefined
          } finally {
            lease.foreach(_())
          }
        }
      })
      assert(Await.result(tenants, 30.seconds).count(identity) == 2)
      capacity.acquire(2, 32, 32).get.apply()
    } finally {
      pool.shutdownNow()
    }
  }

  Seq("FIFO", "FAIR").foreach { mode =>
    test(s"$mode concurrent GPU RTM, BSP and CPU UDF join return exact CPU rows") {
      val conf = new SparkConf().setMaster("local[8]").setAppName(getClass.getSimpleName)
        .set("spark.scheduler.mode", mode)
        .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .set("spark.shuffle.manager", "com.nvidia.spark.rapids.spark500.RapidsShuffleManager")
        .set("spark.shuffle.manager.incremental",
          "com.nvidia.spark.rapids.spark500.RapidsPipelinedShuffleManager")
        .set("spark.rapids.shuffle.mode", "UCX")
        .set("spark.rapids.memory.gpu.allocFraction", "0.3")
        .set("spark.rapids.memory.gpu.maxAllocFraction", "0.5")
        .set("spark.rapids.sql.batchSizeBytes", "4194304")
        .set("spark.sql.shuffle.partitions", "2")
        .set("spark.ui.enabled", "false")
      val dir = Files.createTempDirectory("hybrid-rtm")
      val builder = SparkSession.builder().config(conf)
      // Exercise placement before GPU conversion: Parquet scans report unknown width.
      if (mode == "FAIR") builder.withExtensions(new RapidsSparkSqlExtensionPolicies)
      val spark = builder.getOrCreate()
      try {
        HybridRtmWorkload.run(spark, dir.toString, generate = true, baseline = false)
      } finally {
        spark.stop()
        Utils.deleteRecursively(dir.toFile)
      }
    }
  }
}

// The same workload runs under spark-submit against a real four-executor cluster.
object HybridRtmWorkload {
  private val log = LoggerFactory.getLogger(getClass)
  private val Pipelined = "spark.sql.shuffle.distributedPipelined.enabled"
  private val Grouped = "spark.cudf.sql.streamingStageGroup.enabled"
  private val Enabled = "spark.rapids.sql.enabled"

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder().appName("MultiTenantHybridRtm").getOrCreate()
    try {
      run(spark, args.head, generate = false, baseline = args.contains("baseline"))
    } finally {
      spark.stop()
    }
  }

  def run(spark: SparkSession, path: String, generate: Boolean, baseline: Boolean): Unit = {
    val sc = spark.sparkContext
    if (generate) {
      spark.range(0, 200000, 1, 4).selectExpr("id o_orderkey", "id % 2000 o_custkey")
        .write.parquet(s"$path/orders")
      spark.range(0, 2000, 1, 2).selectExpr("id c_custkey", "id % 25 c_nationkey")
        .write.parquet(s"$path/customer")
    } else {
      require(sc.getExecutorIds().size == 4, "Expected four registered executors")
    }
    def tenant(gpu: Boolean, pipe: Boolean): SparkSession = {
      val s = spark.newSession()
      s.conf.set(Enabled, gpu.toString)
      s.conf.set(Pipelined, pipe.toString)
      s.conf.set(Grouped, pipe.toString)
      s.conf.set("spark.sql.adaptive.enabled", "false")
      s.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
      s.conf.set("spark.rapids.sql.rowBasedUDF.enabled", "false")
      s.udf.register("cpu_tag", (v: Long) => java.lang.Long.reverseBytes(v))
      s.read.parquet(s"$path/orders").createOrReplaceTempView("orders")
      s.read.parquet(s"$path/customer").createOrReplaceTempView("customer")
      s
    }
    def query(s: SparkSession, kind: Int): DataFrame = kind match {
      case 0 => s.sql("SELECT o_custkey % 97 k, count(*) n FROM orders GROUP BY 1")
      case 1 => s.sql("SELECT o_custkey % 43 k, sum(o_orderkey) n FROM orders GROUP BY 1")
      case _ => s.sql(
        """SELECT /*+ SHUFFLE_HASH(c) */ c_nationkey k, cpu_tag(sum(o_orderkey)) n
          |FROM orders JOIN customer c ON o_custkey = c_custkey
          |WHERE o_orderkey % 16 = 0 GROUP BY c_nationkey""".stripMargin)
    }
    def rows(result: Array[Row]): Seq[Row] = result.toList.sortBy(_.getAs[Number](0).longValue())
    val cpu = tenant(gpu = false, pipe = false)
    val expected = (0 to 2).map(i => rows(query(cpu, i).collect()))
    if (!baseline) {
      // Force one legitimate CPU dependency even when Spark's batch rule would
      // decline the custom manager. This exercises the native writer and reader.
      // Fill every local slot with writers so readers have to start in a later wave.
      val qe = cpu.sql("SELECT id % 7 k, count(*) FROM range(0, 10000, 1, 8) GROUP BY 1")
        .queryExecution
      val native = qe.executedPlan.transformUp {
        case e: ShuffleExchangeExec => e.withPipelinedShuffle
      }
      SQLExecution.withNewExecutionId(qe) {
        val handles = native.collect { case e: ShuffleExchangeExec =>
          e.shuffleDependency.shuffleHandle
        }
        require(SparkEnv.get.streamingShuffleOutputTracker.nonEmpty)
        require(handles.nonEmpty && handles.forall(_.isInstanceOf[StreamingShuffleHandle[_, _, _]]))
        val actual = rows(native.executeCollectPublic())
        require(actual == (0L until 7L).map(k => Row(k, if (k < 4) 1429L else 1428L)))
      }
    }

    val streams = ConcurrentHashMap.newKeySet[String]()
    val failures = new AtomicInteger()
    val listener = new SparkListener {
      override def onStageSubmitted(event: SparkListenerStageSubmitted): Unit = {
        if (event.stageInfo.rddInfos.exists(_.name.contains("StreamingStageGroupRDD"))) {
          Option(event.properties.getProperty("spark.scheduler.pool")).foreach(streams.add)
        }
      }
      override def onStageCompleted(event: SparkListenerStageCompleted): Unit = {
        if (event.stageInfo.failureReason.isDefined) failures.incrementAndGet()
      }
    }
    sc.addSparkListener(listener)
    val pool = Executors.newFixedThreadPool(8)
    implicit val ec: ExecutionContext = ExecutionContext.fromExecutor(pool)
    try {
      val sessions = (0 until 8).map(i => tenant(gpu = true, pipe = i != 7))
      require(rows(query(sessions.head, 0).collect()) == expected.head)
      val sizes = if (generate) Seq(4, 8) else Seq(4)
      for (size <- sizes) {
        val gate = new CyclicBarrier(size)
        val jobs = sessions.take(size).zipWithIndex.map { case (s, i) =>
          val kind = if (i == 3) 2 else i % 2
          val df = query(s, kind)
          val plan = df.queryExecution.executedPlan
          require(plan.exists(_.nodeName.startsWith("Gpu")), plan)
          if (kind == 2) {
            require(plan.exists(p => p.nodeName.startsWith("Gpu") &&
              p.nodeName.contains("HashJoin")), plan)
            require(plan.exists(_.expressions.exists(_.exists(_.isInstanceOf[ScalaUDF]))), plan)
            log.info(s"Hybrid CPU UDF and GPU join:\n$plan")
          }
          (df, kind)
        }
        streams.clear()
        val start = System.nanoTime()
        val tenants = jobs.zipWithIndex.map { case ((df, kind), i) =>
          Future {
            sc.setLocalProperty("spark.scheduler.pool", s"tenant-$i")
            try {
              gate.await(30, TimeUnit.SECONDS)
              require(rows(df.collect()) == expected(kind), s"row mismatch tenant-$i")
            } finally {
              sc.setLocalProperty("spark.scheduler.pool", null)
            }
          }
        }
        Await.result(Future.sequence(tenants), 3.minutes)
        val millis = (System.nanoTime() - start) / 1000000
        sc.listenerBus.waitUntilEmpty(10000)
        log.info(s"HYBRID tenants=$size ms=$millis exact=$size streams=$streams " +
          s"failedStages=${failures.get()}")
        require(failures.get() == 0 && !streams.contains("tenant-7"))
        require(!streams.isEmpty, "Expected at least one executed streaming stage")
        if (!baseline) require(streams.size() < math.min(size, 7), "Expected BSP shedding")
      }
    } finally {
      sc.removeSparkListener(listener)
      pool.shutdownNow()
    }
  }
}
