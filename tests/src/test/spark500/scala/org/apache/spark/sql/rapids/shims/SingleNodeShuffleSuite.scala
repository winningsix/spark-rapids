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

import java.util.concurrent.{CompletableFuture, ConcurrentLinkedQueue, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.jdk.CollectionConverters._

import com.nvidia.spark.rapids.{JustRowsColumnarBatch, SpillableColumnarBatch}
import com.nvidia.spark.rapids.shuffle.{RapidsPacketBatch, RapidsUcxOutputQueue, RapidsUcxPacket}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.execution.exchange.StreamingStageGroupBudget
import org.apache.spark.sql.rapids.RapidsShuffleInternalManagerBase
import org.apache.spark.sql.rapids.execution.LocalGpuBroadcast

class SingleNodeShuffleSuite extends AnyFunSuite {
  test("only local or a hard standalone core cap permits in-process shuffle") {
    val conf = new SparkConf(false).setMaster("local[32]")
    def local: Boolean = RapidsShuffleInternalManagerBase.inProcess(conf)
    assert(local)
    conf.setMaster("local-cluster[2,1,1024]")
    assert(!local)
    conf.setMaster("spark://master:7077").set("spark.executor.instances", "1")
    assert(!local)
    conf.set("spark.cores.max", "32").set("spark.executor.cores", "32")
    assert(local)
    conf.set("spark.dynamicAllocation.enabled", "true")
    assert(!local)
    conf.set("spark.dynamicAllocation.enabled", "false").set("spark.cores.max", "64")
    assert(!local)
  }

  test("queue overflow preserves a spillable reference without host staging or wire data") {
    val refs = new AtomicInteger(1)
    val held = new JustRowsColumnarBatch(7) {
      override val sizeInBytes: Long = 1024
      override def incRefCount(): SpillableColumnarBatch = {
        refs.incrementAndGet()
        this
      }
      override def close(): Unit = { refs.decrementAndGet() }
    }
    val q = new RapidsUcxOutputQueue(42, 2, 1L)
    val received = new ConcurrentLinkedQueue[RapidsUcxPacket]()
    try {
      q.enqueueBatch(Array(1), Array(RapidsUcxPacket.fromLocal(held)), false, 0L)
      q.markGlobalAllMappersDone(2)
      for (_ <- 1 to 2) {
        q.requestBatch(1, false, 0, b => received.addAll(b.packets.toSeq.asJava))
      }
      assert(received.size() == 2 && refs.get() == 3)
      received.asScala.foreach { packet =>
        assert(packet.isInProcess && packet.serializedMeta.isEmpty)
        assert(packet.currentHostBuf == null && packet.currentDevBuf == null)
      }
    } finally {
      q.closeAndRelease()
      received.asScala.foreach { p => p.close(); p.close() }
    }
    assert(refs.get() == 0)
  }

  test("concurrent producers hand off each packet once and wake a waiting reader") {
    val q = new RapidsUcxOutputQueue(12, 1, 1024L)
    val pool = Executors.newFixedThreadPool(4)
    val received = new ConcurrentLinkedQueue[RapidsUcxPacket]()
    val latch = new CountDownLatch(1)
    def accept(b: RapidsPacketBatch): Unit = {
      received.addAll(b.packets.toSeq.asJava)
      latch.countDown()
    }
    val sent = Array.fill(64)(RapidsUcxPacket.fromLocal(new JustRowsColumnarBatch(3)))
    try {
      q.requestBatch(0, true, 0, accept)
      val jobs = sent.map(p => pool.submit(new Runnable {
        override def run(): Unit = q.enqueueBatch(Array(0), Array(p), true)
      }))
      assert(latch.await(5, TimeUnit.SECONDS))
      jobs.foreach(_.get(5, TimeUnit.SECONDS))
      q.markGlobalAllMappersDone(1)
      q.requestBatch(0, true, received.size(), accept)
      assert(received.size() == sent.length && received.asScala.toSet == sent.toSet)
    } finally {
      pool.shutdownNow()
      q.closeAndRelease()
      received.asScala.foreach(_.close())
    }
  }

  test("single executor stage group rejects an undersized host or device budget") {
    val budget = StreamingStageGroupBudget(700, 300, 100, 1)
    assert(budget.fits(2, 1, Seq(0), 100))
    assert(!budget.copy(device = 699).fits(2, 1, Seq(0), 100))
    assert(!budget.copy(host = 299).fits(2, 1, Seq(0), 100))
  }

  test("cancellation discards only an unpublished local broadcast") {
    val cancelled = new CompletableFuture[Broadcast[Any]]()
    assert(cancelled.cancel(true))
    val discarded = LocalGpuBroadcast(new Object)
    LocalGpuBroadcast.publish(cancelled, discarded)
    assert(!discarded.isValid)

    val completed = new CompletableFuture[Broadcast[Any]]()
    val shared = LocalGpuBroadcast(new Object)
    try {
      LocalGpuBroadcast.publish(completed, shared)
      assert(!completed.cancel(true))
      assert(completed.get() eq shared)
      assert(shared.isValid)
    } finally {
      shared.destroy()
    }
  }

  test("local[32] tasks share a nonserializable broadcast payload") {
    val sc = new SparkContext(new SparkConf(false).setMaster("local[32]")
      .setAppName("single-node-broadcast").set("spark.ui.enabled", "false"))
    try {
      val shared = LocalGpuBroadcast(new Object)
      val ids = sc.parallelize(1 to 64, 32).map(_ =>
        System.identityHashCode(shared.value)).collect()
      assert(ids.length == 64 && ids.forall(_ == System.identityHashCode(shared.value)))
      shared.destroy()
    } finally {
      sc.stop()
    }
  }
}
