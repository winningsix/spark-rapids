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

package com.nvidia.spark.rapids

import java.io.{ByteArrayOutputStream, IOException, OutputStream}
import java.util.concurrent.{CountDownLatch, TimeUnit}

import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.{HostMemoryOutputStream => DirectHostMemoryOutputStream}
import com.nvidia.spark.rapids.io.async.{AsyncOutputStream, HostMemoryThrottle, ThrottlingExecutor, TrafficController}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.rapids.execution.TrampolineUtil

class ColumnarOutputWriterHostBufferSuite extends AnyFunSuite {

  private class DirectRecordingStream(failOnSecondWrite: Boolean = false)
      extends OutputStream with DirectHostMemoryOutputStream {
    val out = new ByteArrayOutputStream()
    var directWriteCalls: Int = 0
    var heapWriteCalls: Int = 0

    override def write(b: Int): Unit = {
      heapWriteCalls += 1
      throw new AssertionError("Expected zero-heap-copy writeFromHostBuffer path")
    }

    override def write(b: Array[Byte], off: Int, len: Int): Unit = {
      heapWriteCalls += 1
      throw new AssertionError("Expected zero-heap-copy writeFromHostBuffer path")
    }

    override def writeFromHostBuffer(
        buffer: HostMemoryBuffer,
        offset: Long,
        length: Long): Unit = {
      directWriteCalls += 1
      if (failOnSecondWrite && directWriteCalls == 2) {
        throw new IOException("injected direct write failure")
      }
      val dst = new Array[Byte](length.toInt)
      buffer.getBytes(dst, 0, offset, length)
      out.write(dst)
    }
  }

  test("writeBufferedData bypasses heap tempBuffer when stream implements HostMemoryOutputStream") {
    val payload1 = Array.tabulate[Byte](200000)(i => (i * 31 + 7).toByte)
    val payload2 = Array.tabulate[Byte](95000)(i => (i * 17 + 3).toByte)

    val hmb1 = HostMemoryBuffer.allocate(payload1.length, false)
    hmb1.setBytes(0L, payload1, 0L, payload1.length)
    val hmbEmpty = HostMemoryBuffer.allocate(16L, false)
    val hmb2 = HostMemoryBuffer.allocate(payload2.length, false)
    hmb2.setBytes(0L, payload2, 0L, payload2.length)

    val queue = mutable.Queue[(HostMemoryBuffer, Long)](
      (hmb1, payload1.length.toLong),
      (hmbEmpty, 0L),
      (hmb2, payload2.length.toLong))

    val stream = new DirectRecordingStream()
    ColumnarOutputWriter.writeBufferedData(queue, null, stream)

    assert(queue.isEmpty)
    assertResult(0)(stream.heapWriteCalls)
    assertResult(2)(stream.directWriteCalls)
    assert(java.util.Arrays.equals(payload1 ++ payload2, stream.out.toByteArray))
  }

  test("writeBufferedData closes all HostMemoryBuffers when direct stream throws") {
    val hmb1 = HostMemoryBuffer.allocate(1024L, false)
    val hmb2 = HostMemoryBuffer.allocate(1024L, false)
    val hmb3 = HostMemoryBuffer.allocate(1024L, false)
    val queue = mutable.Queue[(HostMemoryBuffer, Long)](
      (hmb1, 1024L), (hmb2, 1024L), (hmb3, 1024L))

    val stream = new DirectRecordingStream(failOnSecondWrite = true)
    val ex = intercept[IOException] {
      ColumnarOutputWriter.writeBufferedData(queue, null, stream)
    }
    assert(ex.getMessage.contains("injected direct write failure"))
    assert(queue.isEmpty)
  }

  test("writeBufferedData falls back to tempBuffer chunking for plain OutputStream") {
    val payload = Array.tabulate[Byte](300000)(i => (i ^ 0x5A).toByte)
    val hmb = HostMemoryBuffer.allocate(payload.length, false)
    hmb.setBytes(0L, payload, 0L, payload.length)
    val queue = mutable.Queue[(HostMemoryBuffer, Long)]((hmb, payload.length.toLong))

    val plainOut = new ByteArrayOutputStream()
    val tempBuf = new Array[Byte](64 * 1024)
    ColumnarOutputWriter.writeBufferedData(queue, tempBuf, plainOut)

    assert(queue.isEmpty)
    assert(java.util.Arrays.equals(payload, plainOut.toByteArray))
  }

  test("AsyncOutputStream supports writeFromHostBuffer and leak-free abortStream") {
    val tc = new TrafficController(new HostMemoryThrottle(16L * 1024L * 1024L))
    val directDelegate = new DirectRecordingStream()
    val payload = Array.tabulate[Byte](180000)(i => (i * 13 + 1).toByte)

    withResource(AsyncOutputStream(() => directDelegate, tc, Seq.empty)) { asyncOut =>
      withResource(HostMemoryBuffer.allocate(payload.length, false)) { src =>
        src.setBytes(0L, payload, 0L, payload.length)
        asyncOut.writeFromHostBuffer(src, 0L, payload.length)
      }
    }
    assertResult(1)(directDelegate.directWriteCalls)
    assert(java.util.Arrays.equals(payload, directDelegate.out.toByteArray))

    // Verify abortStream releases queued HostMemoryBuffer slices when background thread is blocked
    val blockOpen = new CountDownLatch(1)
    val openStarted = new CountDownLatch(1)
    val pool = TrampolineUtil.newDaemonSingleThreadExecutor("AsyncAbortLeakTest")
    val exec = new ThrottlingExecutor(pool, tc, _ => ())
    val abortStream = new AsyncOutputStream(() => {
      openStarted.countDown()
      blockOpen.await(5, TimeUnit.SECONDS)
      new ByteArrayOutputStream()
    }, exec)

    assert(openStarted.await(5, TimeUnit.SECONDS))
    withResource(HostMemoryBuffer.allocate(8192L, false)) { src =>
      abortStream.writeFromHostBuffer(src, 0L, 8192L)
    }
    abortStream.abortStream()
    blockOpen.countDown()
  }
}
