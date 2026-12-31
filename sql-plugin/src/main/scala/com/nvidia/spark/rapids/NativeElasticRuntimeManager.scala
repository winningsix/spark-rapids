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

import java.util.concurrent.ConcurrentHashMap

import scala.util.control.NonFatal

import ai.rapids.cudf.Rmm
import com.nvidia.spark.rapids.jni.NativeElasticRuntime
import com.nvidia.spark.rapids.window.GpuWindowExec

import org.apache.spark.SparkConf
import org.apache.spark.internal.Logging
import org.apache.spark.sql.execution.{ExpandExec, FileSourceScanExec, FilterExec, ProjectExec,
  SortExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
import org.apache.spark.sql.execution.exchange.ShuffleExchangeLike
import org.apache.spark.sql.execution.joins.{HashJoin, ShuffledJoin}
import org.apache.spark.sql.execution.window.WindowExec
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.GpuHashJoin

/**
 * Snapshot of Zero-Config GPU calibration parameters applied to a Spark session or executor.
 */
case class ZeroConfigCalibrationSummary(
    deviceId: Int,
    totalVramBytes: Long,
    freeVramBytes: Long,
    smCount: Int,
    asyncEngineCount: Int,
    hbmBandwidthGbps: Double,
    pcieH2dGbps: Double,
    pcieD2hGbps: Double,
    recommendedPoolBytes: Long,
    configuredStreams: Int,
    configuredBatchBytes: Long,
    rmmPool: String)

/**
 * Thread-safe bridge between the Spark RAPIDS plugin and unified `cudf_spark_lib`
 * `NativeElasticRuntime` (`calibrateDevice` Zero-Config auto-tuning, `OffloadCostModel`
 * Roofline + online FPM stage routing, and `WorkerLifecycle` + `CloudNativeHttpEndpoint`
 * exposing `/metrics`, `/fpm`, `/healthz`, `/readyz`, `/deletion-cost`, and `/preStop`).
 */
object NativeElasticRuntimeManager extends Logging {
  private val OneMiB = 1048576L
  private val OneGiB = 1073741824L
  private val CalibrationProbeBytes = 8L * OneMiB
  private val SaturatedBatchBytes = 549L * OneMiB

  private val calibrationCache =
    new ConcurrentHashMap[Int, NativeElasticRuntime.DeviceCalibration]()

  @volatile private var activeCostModel: NativeElasticRuntime.CostModel = _
  @volatile private var activeLifecycle: NativeElasticRuntime.WorkerLifecycle = _
  @volatile private var activeHttpPort: Int = 0
  @volatile private var lastZeroConfigSummary: Option[ZeroConfigCalibrationSummary] = None

  /**
   * Calibrate `deviceId` once per JVM and cache the resulting `DeviceCalibration`.
   */
  def calibrateIfNeeded(deviceId: Int): Option[NativeElasticRuntime.DeviceCalibration] = {
    val safeDev = math.max(0, deviceId)
    val cached = calibrationCache.get(safeDev)
    if (cached != null) {
      Some(cached)
    } else {
      try {
        val cal = NativeElasticRuntime.calibrateDevice(safeDev, CalibrationProbeBytes)
        val prev = calibrationCache.putIfAbsent(safeDev, cal)
        Some(if (prev != null) prev else cal)
      } catch {
        case _: LinkageError =>
          logDebug("NativeElasticRuntime JNI symbol unavailable; skipping GPU calibration")
          None
        case NonFatal(e) =>
          logDebug(s"NativeElasticRuntime.calibrateDevice($safeDev) skipped: ${e.getMessage}")
          None
      }
    }
  }

  /**
   * Derive Zero-Config stream concurrency and target batch bytes from a calibrated device.
   */
  def deriveZeroConfigBudgets(
      cal: NativeElasticRuntime.DeviceCalibration): (Int, Long) = {
    val isLargeDedicatedGpu =
      cal.totalVramBytes >= 30L * OneGiB &&
        cal.freeVramBytes >= 24L * OneGiB &&
        cal.smCount >= 40 &&
        cal.asyncEngineCount >= 2
    val streams = if (isLargeDedicatedGpu) {
      math.max(8, cal.maxConcurrentPermits)
    } else {
      math.max(2, cal.maxConcurrentPermits)
    }
    val batchBytes = if (isLargeDedicatedGpu) {
      SaturatedBatchBytes
    } else {
      math.max(64L * OneMiB, math.min(SaturatedBatchBytes, cal.recommendedBatchBytes(1)))
    }
    (streams, batchBytes)
  }

  /**
   * Populate unconfigured `SparkConf` properties from `NativeElasticRuntime.calibrateDevice`
   * when Zero-Config is enabled and test mode is not active. Explicit user settings always win.
   */
  def applyZeroConfigDefaults(sparkConf: SparkConf, deviceId: Int = 0): Unit = {
    val zeroCfgEnabled = RapidsConf.NATIVE_ELASTIC_ZERO_CONFIG_ENABLED.get(sparkConf)
    val sqlEnabled = RapidsConf.SQL_ENABLED.get(sparkConf)
    val testEnabled = RapidsConf.TEST_CONF.get(sparkConf)
    if (!zeroCfgEnabled || !sqlEnabled || testEnabled) {
      return
    }
    calibrateIfNeeded(deviceId).foreach { cal =>
      val (streams, batchBytes) = deriveZeroConfigBudgets(cal)
      if (!RapidsConf.contains(sparkConf, RapidsConf.RMM_POOL.key)) {
        sparkConf.set(RapidsConf.RMM_POOL.key, "ASYNC")
      }
      if (!RapidsConf.contains(sparkConf, RapidsConf.CONCURRENT_GPU_TASKS.key)) {
        sparkConf.set(RapidsConf.CONCURRENT_GPU_TASKS.key, streams.toString)
      }
      if (!RapidsConf.contains(sparkConf, RapidsConf.MAX_CONCURRENT_GPU_TASKS.key)) {
        sparkConf.set(RapidsConf.MAX_CONCURRENT_GPU_TASKS.key, streams.toString)
      }
      if (!RapidsConf.contains(sparkConf, RapidsConf.GPU_BATCH_SIZE_BYTES.key)) {
        sparkConf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, batchBytes.toString)
      }
      if (!RapidsConf.contains(sparkConf, RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key)) {
        sparkConf.set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, batchBytes.toString)
      }
      if (!RapidsConf.contains(sparkConf, RapidsConf.PINNED_POOL_SIZE.key) &&
          !RapidsConf.contains(sparkConf, RapidsConf.OFF_HEAP_LIMIT_ENABLED.key) &&
          cal.totalVramBytes >= 16L * OneGiB &&
          cal.hostRamBytes >= 32L * OneGiB) {
        val pinnedBytes = math.min(2L * OneGiB, math.max(512L * OneMiB, cal.hostRamBytes / 32L))
        sparkConf.set(RapidsConf.PINNED_POOL_SIZE.key, pinnedBytes.toString)
      }
      val effPool = RapidsConf.RMM_POOL.get(sparkConf)
      val effStreams = RapidsConf.CONCURRENT_GPU_TASKS.get(sparkConf)
        .map(_.intValue()).getOrElse(streams)
      val effBatch = RapidsConf.GPU_BATCH_SIZE_BYTES.get(sparkConf)
      val summary = ZeroConfigCalibrationSummary(
        deviceId = cal.deviceId,
        totalVramBytes = cal.totalVramBytes,
        freeVramBytes = cal.freeVramBytes,
        smCount = cal.smCount,
        asyncEngineCount = cal.asyncEngineCount,
        hbmBandwidthGbps = cal.hbmBandwidthGbps,
        pcieH2dGbps = cal.pcieH2dGbps,
        pcieD2hGbps = cal.pcieD2hGbps,
        recommendedPoolBytes = cal.recommendedPoolBytes,
        configuredStreams = effStreams,
        configuredBatchBytes = effBatch,
        rmmPool = effPool)
      lastZeroConfigSummary = Some(summary)
      logInfo(f"NativeElasticRuntime Zero-Config calibrated GPU ${cal.deviceId}: " +
        f"HBM=${cal.hbmBandwidthGbps}%.1f GB/s, PCIe H2D=${cal.pcieH2dGbps}%.1f GB/s, " +
        f"streams=$effStreams, batch=${effBatch / OneMiB} MiB, pool=$effPool")
    }
  }

  /**
   * Initialize `OffloadCostModel`, `WorkerLifecycle`, and optional `CloudNativeHttpEndpoint`
   * (`/metrics`, `/fpm`, `/healthz`, `/readyz`, `/deletion-cost`, `/preStop`).
   */
  def initializeRuntime(deviceId: Int, conf: RapidsConf): Unit = synchronized {
    if (activeLifecycle != null && activeCostModel != null) {
      return
    }
    try {
      val model = calibrateIfNeeded(deviceId) match {
        case Some(cal) => new NativeElasticRuntime.CostModel(cal)
        case None => new NativeElasticRuntime.CostModel(960.0, 24.0, 24.0)
      }
      val lifecycle = new NativeElasticRuntime.WorkerLifecycle()
      val port = if (conf.isElasticHttpEnabled) {
        try {
          lifecycle.startHttp(model, conf.elasticHttpPort)
        } catch {
          case NonFatal(httpErr) =>
            logWarning(s"NativeElasticRuntime HTTP endpoint bind skipped: ${httpErr.getMessage}")
            0
        }
      } else {
        0
      }
      activeCostModel = model
      activeLifecycle = lifecycle
      activeHttpPort = port
      if (port > 0) {
        logInfo(s"NativeElasticRuntime HTTP endpoint listening on 127.0.0.1:$port " +
          "(/metrics, /fpm, /healthz, /readyz, /deletion-cost, /preStop)")
      }
    } catch {
      case _: LinkageError =>
        logDebug("NativeElasticRuntime JNI unavailable; skipping lifecycle/cost-model init")
      case NonFatal(e) =>
        logWarning(s"NativeElasticRuntime initialization skipped: ${e.getMessage}")
    }
  }

  def boundHttpPort: Int = activeHttpPort

  def latestCalibrationSummary: Option[ZeroConfigCalibrationSummary] = lastZeroConfigSummary

  def isReady: Boolean = {
    val lc = activeLifecycle
    lc != null && lc.state() == NativeElasticRuntime.STATE_ACTIVE
  }

  def setDrain(draining: Boolean): Boolean = {
    val lc = activeLifecycle
    lc != null && lc.setDrain(draining)
  }

  def deletionCost: Int = {
    val lc = activeLifecycle
    if (lc != null) lc.deletionCost() else 0
  }

  def onTaskStart(): Unit = {
    val lc = activeLifecycle
    if (lc != null) {
      try {
        val _ = lc.enterTask()
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  def onTaskEnd(taskAttemptId: Long, durationNs: Long): Unit = {
    val _ = taskAttemptId
    val lc = activeLifecycle
    if (lc != null) {
      try {
        lc.exitTask()
      } catch {
        case NonFatal(_) =>
      }
    }
    val model = activeCostModel
    if (model != null && durationNs > 0L) {
      try {
        val liveDevBytes = try {
          math.max(0L, Rmm.getTotalBytesAllocated())
        } catch {
          case _: Throwable => 0L
        }
        val processed = if (liveDevBytes > 0L) liveDevBytes else 16L * OneMiB
        val totalUs = math.max(1L, durationNs / 1000L)
        val decodeUs = math.max(1L, totalUs / 5L)
        val packUs = math.max(1L, totalUs / 10L)
        val computeUs = math.max(1L, totalUs - decodeUs - packUs)
        val defaultMask =
          NativeElasticRuntime.OP_MASK_SCAN_FILTER_PROJECT |
            NativeElasticRuntime.OP_MASK_HASH_JOIN |
            NativeElasticRuntime.OP_MASK_HASH_AGGREGATE
        model.recordSample(defaultMask, processed, decodeUs, computeUs, packUs)
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  def addEphemeralBytes(bytes: Long): Unit = {
    val lc = activeLifecycle
    if (lc != null && bytes > 0L) {
      try {
        lc.addEphemeralBytes(bytes)
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  def releaseEphemeralBytes(bytes: Long): Unit = {
    val lc = activeLifecycle
    if (lc != null && bytes > 0L) {
      try {
        lc.releaseEphemeralBytes(bytes)
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  /**
   * Compute the `NativeElasticRuntime` operator bitmask for a Spark physical plan subtree.
   */
  def computeOpBitmask(plan: SparkPlan): Int = {
    var mask = 0
    plan.foreach {
      case _: FileSourceScanExec | _: GpuFileSourceScanExec |
           _: FilterExec | _: GpuFilterExec |
           _: ProjectExec | _: GpuProjectExec =>
        mask |= NativeElasticRuntime.OP_MASK_SCAN_FILTER_PROJECT
      case _: HashJoin | _: ShuffledJoin | _: GpuHashJoin | _: GpuShuffledSymmetricHashJoinExec =>
        mask |= NativeElasticRuntime.OP_MASK_HASH_JOIN
      case _: BaseAggregateExec | _: GpuHashAggregateExec =>
        mask |= NativeElasticRuntime.OP_MASK_HASH_AGGREGATE
      case _: SortExec | _: GpuSortExec =>
        mask |= NativeElasticRuntime.OP_MASK_SORT_ORDER
      case _: WindowExec | _: GpuWindowExec =>
        mask |= NativeElasticRuntime.OP_MASK_WINDOW_RANK
      case _: ExpandExec | _: GpuExpandExec =>
        mask |= NativeElasticRuntime.OP_MASK_ROLLUP_EXPAND
      case _: ShuffleExchangeLike =>
        mask |= NativeElasticRuntime.OP_MASK_REPARTITION_SHUFFLE
      case _ =>
    }
    if (mask == 0) NativeElasticRuntime.OP_MASK_SCAN_FILTER_PROJECT else mask
  }

  /**
   * Evaluate `OffloadCostModel` for candidate stage parameters.
   */
  def evaluateStage(
      inputBytes: Long,
      buildBytes: Long,
      estimatedOutputBytes: Long,
      rowCount: Long,
      opBitmask: Int,
      totalColumns: Int,
      unsupportedExprColumns: Int = 0,
      inputResidentRatio: Double = 0.0,
      outputResidentRatio: Double = 0.0,
      cpuCores: Int = 8): Option[NativeElasticRuntime.StageDecision] = {
    val model = activeCostModel
    if (model == null) {
      None
    } else {
      try {
        Some(model.evaluate(
          math.max(0L, inputBytes),
          math.max(0L, buildBytes),
          math.max(0L, estimatedOutputBytes),
          math.max(0L, rowCount),
          if (opBitmask == 0) NativeElasticRuntime.OP_MASK_SCAN_FILTER_PROJECT else opBitmask,
          math.max(1, totalColumns),
          math.max(0, unsupportedExprColumns),
          inputResidentRatio,
          outputResidentRatio,
          math.max(1, cpuCores),
          0.00012,
          0.00085,
          0.5,
          1,
          0,
          0L,
          0.35,
          10.0))
      } catch {
        case NonFatal(_) => None
      }
    }
  }

  /**
   * Optional stage-level CPU short-circuit check consulted by `GpuOverrides`.
   */
  def shouldShortCircuitToCpu(plan: SparkPlan, conf: RapidsConf): Option[String] = {
    if (!conf.isNativeOffloadCostModelEnabled ||
        !conf.isNativeOffloadCpuShortCircuitEnabled ||
        conf.isTestEnabled) {
      return None
    }
    var scanBytes = 0L
    var foundKnownScan = false
    plan.foreach {
      case fss: FileSourceScanExec =>
        foundKnownScan = true
        scanBytes += math.max(0L, fss.relation.location.sizeInBytes)
      case _ =>
    }
    if (!foundKnownScan || scanBytes <= 0L) {
      return None
    }
    val rowWidth = math.max(8, plan.output.map(_.dataType.defaultSize).sum)
    val estRows = math.max(1L, scanBytes / rowWidth)
    val mask = computeOpBitmask(plan)
    val cores = math.max(1, GpuDeviceManager.getNumCores)
    evaluateStage(
      inputBytes = scanBytes,
      buildBytes = 0L,
      estimatedOutputBytes = scanBytes / 2L,
      rowCount = estRows,
      opBitmask = mask,
      totalColumns = math.max(1, plan.output.length),
      cpuCores = cores).flatMap { decision =>
      if (decision.route == NativeElasticRuntime.ROUTE_CPU_SHORT_CIRCUIT) {
        Some(f"Native OffloadCostModel selected CPU_SHORT_CIRCUIT " +
          f"(estCpu=${decision.estimatedCpuSeconds}%.4fs, " +
          f"estGpu=${decision.estimatedGpuSeconds}%.4fs)")
      } else {
        None
      }
    }
  }

  /**
   * Selective RTM pipelining gate backed by `OffloadCostModel`: rejects pipelined shuffle
   * promotion when runtime statistics prove the stage is below GPU break-even.
   */
  def isPipelinedStageCostEffective(
      plan: SparkPlan,
      knownRuntimeBytes: Long): Boolean = {
    if (knownRuntimeBytes <= 0L || knownRuntimeBytes >= 4L * OneMiB) {
      true
    } else {
      val mask = computeOpBitmask(plan) | NativeElasticRuntime.OP_MASK_REPARTITION_SHUFFLE
      val cols = math.max(1, plan.output.length)
      val estRows = math.max(1L, knownRuntimeBytes / math.max(8, cols * 8))
      evaluateStage(
        inputBytes = knownRuntimeBytes,
        buildBytes = 0L,
        estimatedOutputBytes = knownRuntimeBytes,
        rowCount = estRows,
        opBitmask = mask,
        totalColumns = cols,
        inputResidentRatio = 0.0,
        outputResidentRatio = 0.0).forall { decision =>
        decision.route != NativeElasticRuntime.ROUTE_CPU_SHORT_CIRCUIT
      }
    }
  }

  /**
   * Stop the HTTP server and release native `WorkerLifecycle` and `CostModel` handles.
   */
  def shutdown(): Unit = synchronized {
    activeHttpPort = 0
    val lc = activeLifecycle
    activeLifecycle = null
    if (lc != null) {
      try {
        lc.stopHttp()
      } catch {
        case NonFatal(_) =>
      }
      try {
        lc.close()
      } catch {
        case NonFatal(_) =>
      }
    }
    val model = activeCostModel
    activeCostModel = null
    if (model != null) {
      try {
        model.close()
      } catch {
        case NonFatal(_) =>
      }
    }
  }
}
