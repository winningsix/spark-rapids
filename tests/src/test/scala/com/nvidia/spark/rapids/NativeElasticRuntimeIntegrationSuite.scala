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

import java.io.{BufferedReader, InputStreamReader}
import java.net.{HttpURLConnection, URL}
import java.nio.charset.StandardCharsets
import java.util.concurrent.{CompletableFuture, TimeUnit}

import com.nvidia.spark.rapids.jni.NativeElasticRuntime
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf

class NativeElasticRuntimeIntegrationSuite extends AnyFunSuite {

  private def httpRequest(method: String, port: Int, path: String): (Int, String) = {
    val conn = new URL(s"http://127.0.0.1:$port$path")
      .openConnection().asInstanceOf[HttpURLConnection]
    conn.setRequestMethod(method)
    conn.setConnectTimeout(2000)
    conn.setReadTimeout(5000)
    try {
      val code = conn.getResponseCode
      val in = if (code >= 400) conn.getErrorStream else conn.getInputStream
      val body = if (in != null) {
        val reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))
        try {
          val sb = new StringBuilder
          var line = reader.readLine()
          while (line != null) {
            sb.append(line).append('\n')
            line = reader.readLine()
          }
          sb.toString()
        } finally {
          reader.close()
        }
      } else {
        ""
      }
      (code, body)
    } finally {
      conn.disconnect()
    }
  }

  test("Zero-Config calibration populates unconfigured SparkConf and honors overrides") {
    val calOpt = NativeElasticRuntimeManager.calibrateIfNeeded(0)
    assume(calOpt.isDefined, "NativeElasticRuntime JNI calibration requires a CUDA GPU")

    val unconfigured = new SparkConf().setMaster("local[4]")
    NativeElasticRuntimeManager.applyZeroConfigDefaults(unconfigured, 0)
    assert(unconfigured.get(RapidsConf.RMM_POOL.key) == "ASYNC")
    assert(unconfigured.getInt(RapidsConf.CONCURRENT_GPU_TASKS.key, 0) >= 2)
    val batchBytes = unconfigured.getLong(RapidsConf.GPU_BATCH_SIZE_BYTES.key, 0L)
    assert(batchBytes >= 64L * 1048576L && batchBytes <= 549L * 1048576L)
    assert(unconfigured.getLong(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, 0L) == batchBytes)

    val overridden = new SparkConf()
      .setMaster("local[4]")
      .set(RapidsConf.CONCURRENT_GPU_TASKS.key, "3")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "134217728")
    NativeElasticRuntimeManager.applyZeroConfigDefaults(overridden, 0)
    assert(overridden.get(RapidsConf.CONCURRENT_GPU_TASKS.key) == "3")
    assert(overridden.get(RapidsConf.GPU_BATCH_SIZE_BYTES.key) == "134217728")
  }

  test("OffloadCostModel stage routing, FPM telemetry, and /metrics + /readyz + /preStop") {
    assume(NativeElasticRuntimeManager.calibrateIfNeeded(0).isDefined)
    NativeElasticRuntimeManager.shutdown()
    try {
      val conf = new RapidsConf(Map(
        RapidsConf.ELASTIC_HTTP_ENABLED.key -> "true",
        RapidsConf.ELASTIC_HTTP_PORT.key -> "0"))
      NativeElasticRuntimeManager.initializeRuntime(0, conf)
      val port = NativeElasticRuntimeManager.boundHttpPort
      assert(port > 0)
      assert(NativeElasticRuntimeManager.isReady)

      val heavyMask =
        NativeElasticRuntime.OP_MASK_HASH_JOIN | NativeElasticRuntime.OP_MASK_HASH_AGGREGATE
      val tinyDecision = NativeElasticRuntimeManager.evaluateStage(
        inputBytes = 2L * 1048576L,
        buildBytes = 0L,
        estimatedOutputBytes = 1048576L,
        rowCount = 25000L,
        opBitmask = heavyMask,
        totalColumns = 6)
      assert(tinyDecision.isDefined)
      assert(tinyDecision.get.route == NativeElasticRuntime.ROUTE_CPU_SHORT_CIRCUIT)

      val gpuDecision = NativeElasticRuntimeManager.evaluateStage(
        inputBytes = 512L * 1048576L,
        buildBytes = 128L * 1048576L,
        estimatedOutputBytes = 128L * 1048576L,
        rowCount = 8000000L,
        opBitmask = heavyMask,
        totalColumns = 12)
      assert(gpuDecision.isDefined)
      assert(gpuDecision.get.route == NativeElasticRuntime.ROUTE_GPU_OFFLOAD)

      NativeElasticRuntimeManager.onTaskStart()
      NativeElasticRuntimeManager.onTaskEnd(1L, TimeUnit.MILLISECONDS.toNanos(15L))

      val (healthCode, healthBody) = httpRequest("GET", port, "/healthz")
      assert(healthCode == 200 && healthBody.contains("ok"))

      val (readyCode, readyBody) = httpRequest("GET", port, "/readyz")
      assert(readyCode == 200 && readyBody.contains("\"ready\":true"))

      val (metricsCode, metricsBody) = httpRequest("GET", port, "/metrics")
      assert(metricsCode == 200 && metricsBody.contains("cudf_spark_fpm_samples_total"))

      val (fpmCode, fpmBody) = httpRequest("GET", port, "/fpm")
      assert(fpmCode == 200 && fpmBody.nonEmpty)

      NativeElasticRuntimeManager.addEphemeralBytes(8L * 1048576L)
      assert(NativeElasticRuntimeManager.deletionCost >= 8)

      val drainFuture = CompletableFuture.supplyAsync(() =>
        httpRequest("POST", port, "/preStop?mode=drain&timeout_ms=3000"))

      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2L)
      var sawDraining = false
      while (!sawDraining && System.nanoTime() < deadline) {
        if (httpRequest("GET", port, "/readyz")._1 == 503) {
          sawDraining = true
        } else {
          Thread.sleep(10L)
        }
      }
      assert(sawDraining)
      NativeElasticRuntimeManager.releaseEphemeralBytes(8L * 1048576L)
      val (drainCode, drainBody) = drainFuture.get(3L, TimeUnit.SECONDS)
      assert(drainCode == 200 && drainBody.contains("\"drained\":true"))

      assert(NativeElasticRuntimeManager.setDrain(false))
      assert(httpRequest("GET", port, "/readyz")._1 == 200)
    } finally {
      NativeElasticRuntimeManager.shutdown()
    }
  }
}
