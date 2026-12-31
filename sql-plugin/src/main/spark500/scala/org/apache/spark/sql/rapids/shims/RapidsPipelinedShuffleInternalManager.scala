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

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.shuffle._

import org.apache.spark.{InterruptibleIterator, PipelinedShuffleDependency, ShuffleDependency, SparkConf, SparkEnv, TaskContext}
import org.apache.spark.internal.Logging
import org.apache.spark.internal.config.STREAMING_SHUFFLE_WRITER_WAIT_FOR_TERMINATION_ACKS
import org.apache.spark.rpc.{RpcCallContext, RpcEndpointRef, RpcEnv, ThreadSafeRpcEndpoint}
import org.apache.spark.scheduler.MapStatus
import org.apache.spark.shuffle._
import org.apache.spark.shuffle.streaming.{StreamingShuffleHandle, StreamingShuffleManager}
import org.apache.spark.sql.execution.exchange.StreamingGroupCapacity
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase.METRIC_DATA_SIZE
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.BlockManagerId
import org.apache.spark.util.{CompletionIterator, RpcUtils}

private[shims] object RapidsUcxBlockId {
  val COORDINATOR_ENDPOINT_NAME = "RapidsUcxPipelinedCoordinator"
  val LIVE_REDUCE_PROP = "spark.pipelined.liveReducePartitions"
  val RUN_EPOCH_PROP = "spark.pipelined.runEpoch"

  def parseLiveReduceMask(tc: TaskContext, numPartitions: Int): Option[Array[Boolean]] = {
    val raw = if (tc != null) tc.getLocalProperty(LIVE_REDUCE_PROP) else null
    if (raw == null) {
      None
    } else {
      val mask = new Array[Boolean](numPartitions)
      if (raw.nonEmpty) {
        raw.split(',').foreach { token =>
          val idx = token.trim.toInt
          if (idx >= 0 && idx < numPartitions) {
            mask(idx) = true
          }
        }
      }
      Some(mask)
    }
  }
}

private[shims] final case class RapidsShuffleDrainNeeded(shuffleId: Int, needed: Boolean)

private[shims] final class RapidsPipelinedUcxHandle[K, V, C](
    shuffleId: Int,
    val numMaps: Int,
    override val dependency: GpuPipelinedShuffleDependency[K, V, C],
    val isPureProducer: Boolean = false)
  extends BaseShuffleHandle(shuffleId, dependency)


/**
 * Driver-side control-plane coordinator for Direct GPU UCX streaming shuffle (peer mesh
 * registration + 1-per-mapper completion barrier).
 *
 * Note: GPU shuffle data packets NEVER pass through or poll this endpoint per chunk; GPU chunks
 * stream peer-to-peer over `RapidsUcxStreamingCommunicator` (`sendTaggedNonBlocking` /
 * `recvTaggedNonBlocking`) and `RapidsLocalIntraSource`.
 */
private[shims] final class RapidsUcxPipelinedCoordinatorEndpoint(
    override val rpcEnv: RpcEnv)
  extends ThreadSafeRpcEndpoint with Logging {

  private final class ShuffleControlState(
      val shuffleId: Int,
      val numMaps: Int,
      val numPartitions: Int,
      var multiplicity: Int,
      var replayRunsRemaining: Int,
      @volatile var depOpt: Option[PipelinedShuffleDependency[_, _, _]] = None) {
    val completedMappers = new java.util.BitSet(math.max(1, numMaps))
    val activeJobEpochs = mutable.HashSet.empty[Int]
    val createdAtMs: Long = System.currentTimeMillis()
    var hadAnyEpoch: Boolean = false
    @volatile var broadcastedAllDone: Boolean = numMaps == 0

    def allMappersDone: Boolean = completedMappers.cardinality() >= numMaps

    def hasLiveReplayLease: Boolean =
      depOpt.exists(_.isReplayLeaseAvailable) || replayRunsRemaining > 0

    def isSingleUse: Boolean = {
      val effMult =
        depOpt.map(_.readerRouteMultiplicity).fold(multiplicity)(math.max(multiplicity, _))
      effMult <= 1 && !hasLiveReplayLease && !depOpt.exists {
        case d: GpuPipelinedShuffleDependency[_, _, _] => d.shared
        case _ => false
      }
    }
  }

  private final class PendingRapidsMetaQuery(
      val shuffleId: Int,
      val jobEpoch: Int,
      val context: RpcCallContext)

  private val shuffles = new ConcurrentHashMap[Int, ShuffleControlState]()
  private val shuffleIdByReuseKey = new ConcurrentHashMap[Int, Integer]()
  private val buildReuseKeysByShuffleId = new ConcurrentHashMap[Int, Array[Int]]()
  private val drainNeededShuffles = ConcurrentHashMap.newKeySet[Int]()
  @volatile private var onAllMappersDoneRevive: () => Unit = () => ()
  private val jobToShuffles = new ConcurrentHashMap[Int, mutable.HashSet[Int]]()
  private val execToShuffles = new ConcurrentHashMap[Long, mutable.HashSet[Int]]()
  private val executorEndpoints = new ConcurrentHashMap[String, RpcEndpointRef]()
  private val rapidsPeers = new ConcurrentHashMap[String, RapidsUcxPeerInfo]()
  private val waitingMetaQueries = new ArrayBuffer[PendingRapidsMetaQuery]()
  private val nextPeerIdx = new AtomicInteger(1)
  private val capacities = mutable.HashMap.empty[String, (Long, Long)]

  def setOnAllMappersDoneRevive(fn: () => Unit): Unit = {
    onAllMappersDoneRevive = fn
  }

  def bindReuseKey(shuffleId: Int, reuseKey: Int, buildReuseKeys: Set[Int]): Unit = {
    shuffleIdByReuseKey.put(reuseKey, Integer.valueOf(shuffleId))
    if (buildReuseKeys.nonEmpty) {
      buildReuseKeysByShuffleId.put(shuffleId, buildReuseKeys.toArray)
    }
  }

  // Scheduler lock is held. Never acquire the coordinator monitor here.
  def pendingOutput(id: Int): Boolean = {
    val state = shuffles.get(id)
    state != null && !state.broadcastedAllDone
  }

  def isWaveShuffle(id: Int): Boolean = {
    val state = shuffles.get(id)
    state != null && state.depOpt.exists {
      case d: GpuPipelinedShuffleDependency[_, _, _] =>
        d.streamingStageGroup.exists(_.readerWaves)
      case _ => false
    }
  }

  def needsConsumerDrain(id: Int): Boolean =
    drainNeededShuffles.contains(id) && pendingOutput(id)

  private val emptyIntArray = Array.emptyIntArray

  def buildBlockerShuffleIds(shuffleId: Int): Array[Int] = {
    val bKeys = buildReuseKeysByShuffleId.get(shuffleId)
    if (bKeys == null || bKeys.isEmpty) {
      emptyIntArray
    } else {
      val resolved = new Array[Int](bKeys.length)
      var n = 0
      var i = 0
      while (i < bKeys.length) {
        val bSid = shuffleIdByReuseKey.get(bKeys(i))
        if (bSid != null && bSid.intValue() != shuffleId) {
          resolved(n) = bSid.intValue()
          n += 1
        }
        i += 1
      }
      if (n == 0) emptyIntArray
      else if (n == resolved.length) resolved
      else java.util.Arrays.copyOf(resolved, n)
    }
  }

  def streamingStageGroupCapacity: Option[(Long, Long)] = synchronized {
    capacities.valuesIterator.reduceOption { (a, b) =>
      (math.min(a._1, b._1), math.min(a._2, b._2))
    }
  }

  def removeExecutor(id: String): Unit = synchronized {
    capacities.remove(id)
    executorEndpoints.remove(id)
    rapidsPeers.remove(id)
  }

  private def expectedExecutorPeerCount(): Int = {
    Option(SparkEnv.get)
      .flatMap(e => Option(e.blockManager))
      .flatMap(bm => Option(bm.master))
      .map(_.getMemoryStatus.keysIterator.count(!_.isDriver))
      .getOrElse(0)
  }

  private def buildRapidsMetaReplyLocked(shuffleId: Int, jobEpoch: Int): RapidsShuffleMetaReply = {
    val st = shuffles.get(shuffleId)
    if (st == null) {
      throw new PipelinedGroupLostException(shuffleId, "missing coordinator state")
    } else {
      recordJobEpochLocked(st, jobEpoch)
      RapidsShuffleMetaReply(
        snapshotPeers(),
        st.numPartitions,
        st.allMappersDone,
        st.isSingleUse)
    }
  }

  def localMeta(shuffleId: Int, epoch: Int): RapidsShuffleMetaReply = synchronized {
    buildRapidsMetaReplyLocked(shuffleId, epoch)
  }

  def mapperFinished(shuffleId: Int, mapIndex: Int): Unit = {
    var notifyDoneParts = -1
    synchronized {
      val st = shuffles.get(shuffleId)
      if (st != null) {
        st.completedMappers.set(mapIndex)
        if (st.allMappersDone && !st.broadcastedAllDone) {
          st.broadcastedAllDone = true
          notifyDoneParts = st.numPartitions
        }
      }
    }
    if (notifyDoneParts >= 0) {
      RapidsUcxOutputQueueManager.markAllMappersDone(shuffleId, notifyDoneParts)
      broadcastAllMappersDoneToExecutors(shuffleId, notifyDoneParts)
      onAllMappersDoneRevive()
    }
  }

  def registerLocalShuffle(
      shuffleId: Int,
      numMaps: Int,
      numPartitions: Int,
      multiplicity: Int,
      replayLeases: Int,
      depOpt: Option[PipelinedShuffleDependency[_, _, _]] = None,
      sqlExecIdOpt: Option[Long] = None): Unit = {
    var broadcastZeroMap = false
    synchronized {
      sqlExecIdOpt.foreach { execId =>
        val sSet = execToShuffles.computeIfAbsent(execId, _ => mutable.HashSet.empty[Int])
        sSet += shuffleId
      }
      val existing = shuffles.get(shuffleId)
      if (existing == null) {
        val st = new ShuffleControlState(
          shuffleId, numMaps, numPartitions, multiplicity, replayLeases, depOpt)
        shuffles.put(shuffleId, st)
        GpuShuffleRegistry.registerPipelinedShuffle(shuffleId)
        org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
          .onDriverPipelinedShuffleRegistered(numPartitions * math.max(1, multiplicity))
        RapidsUcxOutputQueueManager.prepareShuffle(shuffleId, numPartitions)
        if (numMaps == 0) {
          RapidsUcxOutputQueueManager.markAllMappersDone(shuffleId, numPartitions)
          broadcastZeroMap = true
        }
      } else {
        if (depOpt.isDefined && existing.depOpt.isEmpty) {
          existing.depOpt = depOpt
        }
        if (multiplicity > existing.multiplicity) {
          existing.multiplicity = multiplicity
        }
        if (replayLeases > existing.replayRunsRemaining) {
          existing.replayRunsRemaining = replayLeases
        }
      }
    }
    if (broadcastZeroMap) {
      broadcastAllMappersDoneToExecutors(shuffleId, numPartitions)
    }
  }

  def updateReplayLeases(shuffleId: Int, replayLeases: Int): Unit = synchronized {
    val st = shuffles.get(shuffleId)
    if (st != null && replayLeases > st.replayRunsRemaining) {
      st.replayRunsRemaining = replayLeases
    }
  }

  def endJobEpoch(jobEpoch: Int, localCleanup: Int => Unit): Unit = {
    val toCleanup = new ArrayBuffer[Int]()
    synchronized {
      val set = jobToShuffles.remove(jobEpoch)
      if (set != null) {
        set.foreach { shuffleId =>
          val st = shuffles.get(shuffleId)
          if (st != null) {
            st.activeJobEpochs -= jobEpoch
            if (st.activeJobEpochs.isEmpty) {
              if (st.depOpt.exists(_.isReplayLeaseAvailable)) {
                st.replayRunsRemaining = 0
              } else if (st.replayRunsRemaining > 0) {
                st.replayRunsRemaining -= 1
              } else {
                shuffles.remove(shuffleId)
                toCleanup += shuffleId
              }
            }
          }
        }
      }
    }
    toCleanup.foreach { sid =>
      buildReuseKeysByShuffleId.remove(sid)
      localCleanup(sid)
      broadcastCleanupToExecutors(sid)
    }
  }

  def endSqlExecution(execId: Long, localCleanup: Int => Unit): Unit = {
    org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
      .clearPendingReservations(execId)
    val toCleanup = new ArrayBuffer[Int]()
    synchronized {
      val set = execToShuffles.remove(execId)
      if (set != null) {
        set.foreach { shuffleId =>
          shuffles.remove(shuffleId)
          toCleanup += shuffleId
        }
      }
    }
    toCleanup.foreach { sid =>
      buildReuseKeysByShuffleId.remove(sid)
      drainNeededShuffles.remove(sid)
      localCleanup(sid)
      broadcastCleanupToExecutors(sid)
    }
  }

  def unregisterAndBroadcast(shuffleId: Int, localCleanup: Int => Unit): Boolean = {
    val existed = synchronized {
      jobToShuffles.values().forEach(_.remove(shuffleId))
      execToShuffles.values().forEach(_.remove(shuffleId))
      waitingMetaQueries.filterInPlace { q =>
        if (q.shuffleId == shuffleId) {
          q.context.sendFailure(new PipelinedGroupLostException(shuffleId, "unregistered"))
          false
        } else true
      }
      shuffles.remove(shuffleId) != null
    }
    buildReuseKeysByShuffleId.remove(shuffleId)
    drainNeededShuffles.remove(shuffleId)
    localCleanup(shuffleId)
    broadcastCleanupToExecutors(shuffleId)
    existed
  }

  def hasShuffle(shuffleId: Int): Boolean = shuffles.containsKey(shuffleId)

  def activeConsumerTaskDemand: Int = synchronized {
    val nowMs = System.currentTimeMillis()
    var total = 0
    val it = shuffles.values().iterator()
    while (it.hasNext) {
      val st = it.next()
      // AQE can allocate a dependency for a group that is subsequently shed to BSP.
      // Grouped actions reserve slots at submission, so a registration alone is not
      // a second starting wave. Keep the startup grace for unleased shuffles.
      val grouped = st.depOpt.exists {
        case d: GpuPipelinedShuffleDependency[_, _, _] => d.streamingStageGroup.isDefined
        case _ => false
      }
      val isLiveOrStarting = st.activeJobEpochs.nonEmpty ||
        (!grouped && !st.hadAnyEpoch && (nowMs - st.createdAtMs) < 15000L)
      if (isLiveOrStarting && !st.allMappersDone) {
        total += st.numPartitions * math.max(1, st.multiplicity)
      }
    }
    total
  }

  private def broadcastAllMappersDoneToExecutors(shuffleId: Int, numPartitions: Int): Unit = {
    val msg = RapidsAllMappersDone(shuffleId, numPartitions)
    val it = executorEndpoints.values().iterator()
    while (it.hasNext) {
      val ref = it.next()
      try {
        ref.send(msg)
      } catch {
        case NonFatal(e) =>
          logWarning(s"Failed sending RapidsAllMappersDone($shuffleId) to executor", e)
      }
    }
  }

  private def broadcastCleanupToExecutors(shuffleId: Int): Unit = {
    val msg = CleanupUcxPipelinedShuffle(shuffleId)
    val it = executorEndpoints.values().iterator()
    while (it.hasNext) {
      val ref = it.next()
      try {
        ref.send(msg)
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  private def recordJobEpochLocked(st: ShuffleControlState, jobEpoch: Int): Unit = {
    if (jobEpoch >= 0) {
      st.hadAnyEpoch = true
      st.activeJobEpochs += jobEpoch
      val set = jobToShuffles.computeIfAbsent(jobEpoch, _ => mutable.HashSet.empty[Int])
      set += st.shuffleId
    }
  }

  private def snapshotPeers(): Array[RapidsUcxPeerInfo] = {
    if (rapidsPeers.isEmpty) {
      // `local[N]` mode where driver executes tasks directly without separate executors.
      Array(RapidsUcxPeerInfo(SparkEnv.get.executorId, 0, "127.0.0.1", -1))
    } else {
      val out = new ArrayBuffer[RapidsUcxPeerInfo](rapidsPeers.size())
      val it = rapidsPeers.values().iterator()
      while (it.hasNext) {
        out += it.next()
      }
      out.sortBy(_.peerIndex).toArray
    }
  }

  override def receiveAndReply(context: RpcCallContext): PartialFunction[Any, Unit] = {
    case RegisterRapidsUcxExecutor(
        execId, host, ucxPort, ref, deviceBytes, hostBytes, extraUcxPorts) =>
      val existingPeers = new ArrayBuffer[RapidsUcxPeerInfo]()
      val existingRefs = new ArrayBuffer[(String, RpcEndpointRef)]()
      val peerInfo = synchronized {
        if (ucxPort < 0) {
          capacities.clear()
          executorEndpoints.clear()
          rapidsPeers.clear()
        }
        val prior = rapidsPeers.get(execId)
        val idx = if (prior != null) prior.peerIndex else nextPeerIdx.getAndIncrement()
        val info = RapidsUcxPeerInfo(execId, idx, host, ucxPort, extraUcxPorts)
        val pit = rapidsPeers.values().iterator()
        while (pit.hasNext) {
          val p = pit.next()
          if (p.executorId != execId) {
            existingPeers += p
          }
        }
        val eit = executorEndpoints.entrySet().iterator()
        while (eit.hasNext) {
          val e = eit.next()
          if (e.getKey != execId) {
            existingRefs += ((e.getKey, e.getValue))
          }
        }
        rapidsPeers.put(execId, info)
        if (deviceBytes > 0 && hostBytes > 0) {
          capacities.put(execId, (deviceBytes, hostBytes))
        }
        executorEndpoints.put(execId, ref)
        info
      }
      existingRefs.foreach { case (_, peerRef) =>
        try {
          peerRef.askSync[Boolean](RapidsPeerJoined(peerInfo))
        } catch {
          case NonFatal(_) =>
        }
      }
      // Also forward any already-completed shuffles to this newly registered executor.
      val completedSnap = new ArrayBuffer[(Int, Int)]()
      synchronized {
        val sit = shuffles.values().iterator()
        while (sit.hasNext) {
          val st = sit.next()
          if (st.allMappersDone) {
            completedSnap += ((st.shuffleId, st.numPartitions))
          }
        }
      }
      completedSnap.foreach { case (sid, nParts) =>
        try {
          ref.send(RapidsAllMappersDone(sid, nParts))
        } catch {
          case NonFatal(_) =>
        }
      }
      context.reply(RegisterRapidsUcxExecutorReply(peerInfo.peerIndex, existingPeers.toArray))
      val readyMetaReplies = new ArrayBuffer[(RpcCallContext, RapidsShuffleMetaReply)]()
      synchronized {
        if (waitingMetaQueries.nonEmpty && rapidsPeers.size() >= expectedExecutorPeerCount()) {
          var m = 0
          while (m < waitingMetaQueries.length) {
            val pq = waitingMetaQueries(m)
            readyMetaReplies +=
              ((pq.context, buildRapidsMetaReplyLocked(pq.shuffleId, pq.jobEpoch)))
            m += 1
          }
          waitingMetaQueries.clear()
        }
      }
      readyMetaReplies.foreach { case (ctx, rep) => ctx.reply(rep) }

    case RegisterUcxPipelinedShuffle(
        shuffleId, numMaps, numPartitions, multiplicity, replayLeases) =>
      registerLocalShuffle(shuffleId, numMaps, numPartitions, multiplicity, replayLeases)
      context.reply(true)

    case RapidsMapperFinished(shuffleId, mapIndex) =>
      mapperFinished(shuffleId, mapIndex)
      context.reply(true)

    case RapidsQueryShuffleMeta(shuffleId, jobEpoch) =>
      var immediateReply: Option[RapidsShuffleMetaReply] = None
      synchronized {
        val needPeers = expectedExecutorPeerCount()
        if (needPeers <= 0 || rapidsPeers.size() >= needPeers) {
          immediateReply = Some(buildRapidsMetaReplyLocked(shuffleId, jobEpoch))
        } else {
          waitingMetaQueries += new PendingRapidsMetaQuery(shuffleId, jobEpoch, context)
        }
      }
      immediateReply.foreach(context.reply)
  }

  override def receive: PartialFunction[Any, Unit] = {
    case RapidsShuffleDrainNeeded(shuffleId, needed) =>
      if (needed) {
        if (shuffles.containsKey(shuffleId) && drainNeededShuffles.add(shuffleId)) {
          onAllMappersDoneRevive()
        }
      } else {
        drainNeededShuffles.remove(shuffleId)
      }
  }

  def collectClusterAudit(reset: Boolean): RapidsRtmAuditReply = {
    var devBytes = 0L
    var hostBytes = 0L
    var activeNs = 0L
    var overlapNs = 0L
    val refs = new ArrayBuffer[RpcEndpointRef]()
    synchronized {
      val it = executorEndpoints.values().iterator()
      while (it.hasNext) {
        refs += it.next()
      }
    }
    if (refs.isEmpty) {
      val (ld, lh, la, lo) = RapidsUcxOutputQueueManager.auditMetricsSnapshot()
      if (reset) RapidsUcxOutputQueueManager.resetAuditMetrics()
      devBytes += ld
      hostBytes += lh
      activeNs += la
      overlapNs += lo
    } else {
      var i = 0
      while (i < refs.length) {
        try {
          val rep = refs(i).askSync[RapidsRtmAuditReply](RapidsQueryExecutorRtmAudit(reset))
          devBytes += rep.deviceDirectBytes
          hostBytes += rep.hostSpilledPacketBytes
          activeNs += rep.groupActiveNs
          overlapNs += rep.overlapActiveNs
        } catch {
          case NonFatal(_) =>
        }
        i += 1
      }
    }
    RapidsRtmAuditReply(devBytes, hostBytes, activeNs, overlapNs)
  }
}

/**
 * Executor-side control endpoint receiving Rapids peer updates, `RapidsAllMappersDone`, and shuffle
 * cleanup broadcasts.
 */
private[shims] final class RapidsUcxExecutorCleanupEndpoint(
    override val rpcEnv: RpcEnv,
    cleanupFn: Int => Unit,
    connectRapidsPeerFn: RapidsUcxPeerInfo => Unit)
  extends ThreadSafeRpcEndpoint with Logging {

  override def receive: PartialFunction[Any, Unit] = {
    case RapidsAllMappersDone(shuffleId, numPartitions) =>
      RapidsUcxOutputQueueManager.markAllMappersDone(shuffleId, numPartitions)

    case CleanupUcxPipelinedShuffle(shuffleId) =>
      try {
        cleanupFn(shuffleId)
      } catch {
        case NonFatal(e) =>
          logWarning(s"Executor failed cleaning Rapids UCX shuffle $shuffleId", e)
      }
  }

  override def receiveAndReply(context: RpcCallContext): PartialFunction[Any, Unit] = {
    case RapidsPeerJoined(peer) =>
      try {
        connectRapidsPeerFn(peer)
      } catch {
        case NonFatal(_) =>
      }
      context.reply(true)

    case CleanupUcxPipelinedShuffle(shuffleId) =>
      try {
        cleanupFn(shuffleId)
      } catch {
        case NonFatal(e) =>
          logWarning(s"Executor failed cleaning Rapids UCX shuffle $shuffleId", e)
      }
      context.reply(true)

    case RapidsQueryExecutorRtmAudit(reset) =>
      val (d, h, a, o) = RapidsUcxOutputQueueManager.auditMetricsSnapshot()
      if (reset) RapidsUcxOutputQueueManager.resetAuditMetrics()
      context.reply(RapidsRtmAuditReply(d, h, a, o))
  }
}

/**
 * Direct UCX streaming map writer (`UcxPartitionedOutput`):
 * 1. Synchronizes the producer CUDA stream (`Cuda.DEFAULT_STREAM.sync()`) once per partitioned
 *    batch before publishing device buffers to `RapidsUcxOutputQueue`.
 * 2. Enforces bounded 2 GiB GPU output queue backpressure (`awaitCapacityIfOverloaded`, releasing
 *    `GpuSemaphore` while waiting so local consumers never stall).
 * 3. Sends a single `RapidsMapperFinished` control message at map completion (0 per-chunk RPCs).
 */
private[shims] final class RapidsUcxShuffleWriter[K, V](
    shuffleId: Int,
    numPartitions: Int,
    mapIndex: Int,
    isSingleUse: Boolean,
    isPureProducer: Boolean,
    hostBudget: Long,
    hostTee: Boolean,
    readerWaves: Boolean,
    context: TaskContext,
    metricsReporter: ShuffleWriteMetricsReporter,
    localBlockManagerId: BlockManagerId,
    finishMap: () => Unit,
    localTypes: Option[Array[DataType]],
    sqlMetrics: Map[String, SQLMetric])
  extends ShuffleWriter[K, V] with Logging {

  private val dataSizeMetric: Option[SQLMetric] = sqlMetrics.get(METRIC_DATA_SIZE)
  private val liveMaskOpt: Option[Array[Boolean]] =
    if (hostTee) None else RapidsUcxBlockId.parseLiveReduceMask(context, numPartitions)
  private val enforceBackpressure: Boolean = isSingleUse && liveMaskOpt.isEmpty
  private var finished = false

  private var yielded = false
  private def beforeWait(): Unit = {
    if (!yielded) {
      GpuSemaphore.releaseIfNecessary(context)
      yielded = true
    }
  }

  private def resume(queue: RapidsUcxOutputQueue): Unit = {
    if (isPureProducer) StreamingStageGroupAdmission.yieldToConsumers(queue, beforeWait)
    if (yielded) {
      context.killTaskIfInterrupted()
      GpuSemaphore.acquireIfNecessary(context)
      yielded = false
    }
  }

  override def write(records: Iterator[Product2[K, V]]): Unit = {
    val outputQueue = RapidsUcxOutputQueueManager.getOrCreate(shuffleId, numPartitions)
    var holdsPermit = isPureProducer && outputQueue.acquirePureProducerPermit(context, beforeWait)
    try {
      resume(outputQueue)
      writeWithQueue(outputQueue, records, () => {
        if (holdsPermit) {
          holdsPermit = false
          outputQueue.releasePureProducerPermit()
        }
      })
    } finally {
      if (holdsPermit) {
        outputQueue.releasePureProducerPermit()
      }
    }
  }

  private def writeWithQueue(
      outputQueue: RapidsUcxOutputQueue,
      records: Iterator[Product2[K, V]],
      onLocalWriteDone: () => Unit): Unit = {
    outputQueue.beginLocalWriter(numPartitions, isSingleUse, context)
    var totalBytes = 0L
    var totalRows = 0L

    val pendingPkts = new ArrayBuffer[RapidsUcxPacket](numPartitions)
    try {
      val pendingIds = new ArrayBuffer[Int](numPartitions)
      var prevPid = -1
      var batchNeedsDeviceFence = false

      def flushPendingBatch(): Unit = {
        if (pendingIds.nonEmpty) {
          val needFence = batchNeedsDeviceFence
          batchNeedsDeviceFence = false
          val devBudget = StreamingStageGroupAdmission.deviceBudget(context)
            .getOrElse(Long.MaxValue)
          var incomingDev = 0L
          var bi = 0
          while (bi < pendingPkts.length) {
            val p = pendingPkts(bi)
            if (!p.isInProcess) incomingDev += p.deviceDataSize
            bi += 1
          }
          val reservedDev = if (enforceBackpressure) {
            outputQueue.awaitCapacityIfOverloaded(
              context,
              beforeWait,
              liveConsumersExpected = !readerWaves,
              incomingDeviceBytes = incomingDev,
              deviceBudget = devBudget)
          } else {
            0L
          }
          outputQueue.enqueueBatch(pendingIds.toArray, pendingPkts.toArray, isSingleUse,
            hostBudget, hostTee, devBudget, fenceDeviceWrites = needFence,
            spillLateReaders = readerWaves,
            allowDiskOverflow = isSingleUse && !hostTee,
            preReservedDeviceBytes = reservedDev)
          pendingIds.clear()
          pendingPkts.clear()
          if (enforceBackpressure) {
            outputQueue.awaitCapacityIfOverloaded(
              context, beforeWait, liveConsumersExpected = !readerWaves, deviceBudget = devBudget)
            resume(outputQueue)
          }
        }
      }

      // GpuShuffleExchangeExecBase owns the partition batches and closes them on
      // iterator advance or task completion. Each packet retains its own buffer reference.
      def appendPartition(partId: Int, cb: ColumnarBatch): Unit = {
        if (partId <= prevPid && pendingIds.nonEmpty) {
          flushPendingBatch()
        }
        prevPid = partId
        if (liveMaskOpt.forall(_(partId))) {
          val rows = cb.numRows()
          val pktOpt: Option[RapidsUcxPacket] = if (cb.numCols() > 0 &&
              cb.column(0).isInstanceOf[GpuKudoPackedColumn]) {
            val kudoCol = cb.column(0).asInstanceOf[GpuKudoPackedColumn]
            val kBuf = kudoCol.getTableBuffer
            if (kBuf.getLength > 0L && rows > 0) {
              Some(RapidsUcxPacket.fromKudoDevice(kBuf, rows, fromLocal = localTypes.isDefined))
            } else if (rows > 0) {
              Some(RapidsUcxPacket.fromKudoEmpty(rows, fromLocal = localTypes.isDefined))
            } else {
              None
            }
          } else if (localTypes.isDefined) {
            if (rows == 0) {
              None
            } else if (cb.numCols() == 0) {
              Some(RapidsUcxPacket.fromLocal(new JustRowsColumnarBatch(rows)))
            } else {
              // The iterator retains ownership. Take independent references to the
              // columns, then let SpillableColumnarBatch fence the producer stream.
              val retained = cb.column(0) match {
                case packed: GpuPackedTableColumn =>
                  GpuColumnVectorFromBuffer.from(packed.getContiguousTable, localTypes.get)
                case _: GpuCompressedColumnVector =>
                  GpuCompressedColumnVector.incRefCounts(cb)
                case other =>
                  throw new IllegalStateException(s"Unexpected local column: ${other.getClass}")
              }
              val held = Arm.closeOnExcept(retained) { batch =>
                SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
              }
              Some(RapidsUcxPacket.fromLocal(held))
            }
          } else if (cb.numCols() > 0) {
            batchNeedsDeviceFence = true
            cb.column(0) match {
              case _: GpuCompressedColumnVector =>
                Some(RapidsUcxPacket.fromCompressedBatch(cb))
              case packed: GpuPackedTableColumn =>
                val ct = packed.getContiguousTable
                if (ct.getBuffer.getLength > 0L) {
                  Some(RapidsUcxPacket.fromContiguousTable(ct))
                } else if (rows > 0) {
                  Some(RapidsUcxPacket.fromDegenerateMeta(MetaUtils.buildDegenerateTableMeta(cb)))
                } else {
                  None
                }
              case _ =>
                throw new IllegalStateException(
                  s"Unexpected column vector in Rapids UCX writer: ${cb.column(0).getClass}")
            }
          } else if (rows > 0) {
            Some(RapidsUcxPacket.fromKudoEmpty(rows, fromLocal = false))
          } else {
            None
          }
          pktOpt.foreach { pkt =>
            pendingIds += partId
            pendingPkts += pkt
            totalBytes += pkt.dataSize
            totalRows += rows
          }
        }
      }

      while (records.hasNext) {
        val pair = records.next()
        appendPartition(pair._1.asInstanceOf[Int], pair._2.asInstanceOf[ColumnarBatch])
        // hasNext may start the next scan and acquire the GPU. Publish a complete
        // partition run before advancing, not on the first record of the next run.
        if (prevPid == numPartitions - 1) flushPendingBatch()
      }
      flushPendingBatch()
    } catch {
      case t: Throwable =>
        pendingPkts.safeClose(t)
        outputQueue.endLocalWriter()
        throw t
    }

    outputQueue.endLocalWriter()
    onLocalWriteDone()
    // Release `GpuSemaphore` before the completion control RPC.
    GpuSemaphore.releaseIfNecessary(context)
    finishMap()

    dataSizeMetric.foreach(_.add(totalBytes))
    metricsReporter.incBytesWritten(totalBytes)
    metricsReporter.incRecordsWritten(totalRows)
    finished = true
  }

  override def stop(success: Boolean): Option[MapStatus] = {
    if (success && finished) {
      Some(MapStatus(localBlockManagerId, new Array[Long](numPartitions), mapIndex))
    } else {
      None
    }
  }

  override def getPartitionLengths(): Array[Long] = new Array[Long](numPartitions)
}

/**
 * Direct UCX streaming reduce reader (`UcxExchange` / `UcxExchangeClient`):
 * prefetches chunks into a credit-bounded `RapidsUcxExchangeQueue` via `RapidsLocalIntraSource`
 * (same executor, zero-copy) and `RapidsUcxStreamingCommunicator` (`recvTaggedNonBlocking`
 * directly into the final `DeviceMemoryBuffer`, zero bounce buffers).
 */
private[shims] final class RapidsUcxShuffleReader[K, C](
    handle: RapidsPipelinedUcxHandle[K, _, C],
    jobEpoch: Int,
    startPartition: Int,
    endPartition: Int,
    localExecutorId: String,
    sparkTypes: Array[DataType],
    rapidsBridgeOpt: Option[RapidsUcxTransportBridge],
    fetchShuffleMeta: (() => Unit) => RapidsShuffleMetaReply,
    context: TaskContext,
    readMetrics: ShuffleReadMetricsReporter,
    fanouts: UcxFanoutCache,
    timeoutMs: Long,
    targetBatchBytes: Long,
    codecConfigs: TableCompressionCodecConfig,
    maxDecompressBatchMemory: Long)
  extends ShuffleReader[K, C] with Logging {

  override def read(): Iterator[Product2[K, C]] = {
    val dep = handle.dependency
    val execSlots = RapidsUcxOutputQueueManager.executorTaskSlotCapacity(SparkEnv.get.conf)
    val useDirectCudaIpcStream =
      !RapidsUcxOutputQueueManager.hasRemotePeers &&
        dep.partitioner.numPartitions <= math.max(64, execSlots * 4)
    var yielded = false
    val pendingPackets = new ArrayBuffer[RapidsUcxPacket](64)
    var pendingDevBytes = 0L
    val readerTargetBytes: Long = if (useDirectCudaIpcStream) {
      1L
    } else {
      val devMem = GpuDeviceManager.getMemorySize
      val cap = if (devMem >= (80L << 30)) 544L << 20 else 416L << 20
      val desired = targetBatchBytes + (targetBatchBytes >>> 4)
      math.max(64L << 10, math.min(desired, cap))
    }
    val maxAccumRows: Long = Int.MaxValue / 2
    val readerDevHoldCap: Long =
      if (GpuDeviceManager.getMemorySize >= (80L << 30)) 1024L << 20 else 512L << 20

    def spillPendingDeviceBeforeWait(): Unit = {
      if (!useDirectCudaIpcStream && pendingDevBytes > readerDevHoldCap) {
        val devOnly = pendingPackets.filter(p => !p.isInProcess && p.currentDevBuf != null)
        if (devOnly.nonEmpty) {
          RapidsUcxPacket.spillBatchToHost(devOnly)
          pendingDevBytes = pendingPackets.iterator.map { p =>
            if (!p.isInProcess && p.currentDevBuf != null) p.dataSize else 0L
          }.sum
        }
      }
    }

    def beforeWait(): Unit = {
      spillPendingDeviceBeforeWait()
      if (TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread) {
        GpuSemaphore.releaseIfNecessary(context)
        yielded = true
      }
    }
    // Release any task-thread GPU permit before control RPCs and background UCX stream setup so
    // all reader tasks on an executor open their streams and prefetch concurrently; the GPU
    // semaphore is acquired only in `acquireForReadyBatch` once a full batch (or EOF) is ready.
    beforeWait()
    val meta = fetchShuffleMeta(beforeWait)
    if (meta.allMappersDone) {
      RapidsUcxOutputQueueManager.markAllMappersDone(handle.shuffleId, meta.numPartitions)
    }

    if (dep.localFanout && endPartition != startPartition + 1) {
      throw new PipelinedGroupLostException(handle.shuffleId, "unexpected multicast range")
    }
    def openQueue(): RapidsUcxExchangeQueue = {
      Arm.closeOnExcept(new RapidsUcxExchangeQueue(handle.shuffleId)) { queue =>
        startSources(meta, queue, dep.localFanout || meta.singleUse)
        queue
      }
    }
    val fanout = Option.when(dep.shared && endPartition == startPartition + 1) {
      val stream = fanouts.get(dep, startPartition)(openQueue())
      (stream, stream.attach(dep.readerCount))
    }
    val exclusive = Option.when(fanout.isEmpty)(openQueue())
    val readerActiveEnded = new AtomicBoolean(false)
    RapidsUcxOutputQueueManager.beginConsumerReader(handle.shuffleId)
    def finishConsumerReaderOnce(): Unit = {
      if (readerActiveEnded.compareAndSet(false, true)) {
        RapidsUcxOutputQueueManager.endConsumerReader(handle.shuffleId)
      }
    }
    onTaskCompletion(context) {
      finishConsumerReaderOnce()
      pendingPackets.safeClose()
      pendingPackets.clear()
      exclusive.foreach(_.close())
      // Zipped readers share this task's lifetime. A short-circuited join may
      // not drain its input; do not wait for SQL execution cleanup to release it.
      if (dep.localFanout) fanout.foreach(_._1.close())
    }

    val batchIter = new Iterator[ColumnarBatch] {
      private var nextBatch: Option[ColumnarBatch] = None
      private var coalescedIter: Iterator[ColumnarBatch] = Iterator.empty
      private val leftoverPackets = new java.util.ArrayDeque[RapidsUcxPacket]()
      private var sourceExhausted = false

      onTaskCompletion(context) {
        coalescedIter match {
          case ac: AutoCloseable => ac.close()
          case _ =>
        }
        coalescedIter = Iterator.empty
        while (!leftoverPackets.isEmpty) {
          leftoverPackets.removeFirst().close()
        }
        nextBatch.foreach(_.close())
        nextBatch = None
      }

      private def recordPacketMetrics(pkt: RapidsUcxPacket): Unit = {
        val bytes = pkt.dataSize
        if (pkt.isLocalRead) {
          readMetrics.incLocalBlocksFetched(1)
          readMetrics.incLocalBytesRead(bytes)
        } else {
          readMetrics.incRemoteBlocksFetched(1)
          readMetrics.incRemoteBytesRead(bytes)
        }
      }

      override def hasNext: Boolean = {
        while (nextBatch.isEmpty) {
          if (coalescedIter.hasNext) {
            val cb = coalescedIter.next()
            readMetrics.incRecordsRead(cb.numRows())
            nextBatch = Some(cb)
          } else if (sourceExhausted && leftoverPackets.isEmpty && pendingPackets.isEmpty) {
            finishConsumerReaderOnce()
            if (yielded) {
              GpuSemaphore.acquireIfNecessary(context)
              yielded = false
            }
            return false
          } else {
            // Release any GPU permit held from processing the previous batch before accumulating
            // the next batch off-GPU so waiting on incoming packets never blocks sibling tasks.
            beforeWait()
            var accumEstBytes = 0L
            var accumDataBytes = 0L
            var accumRows = 0L
            var hitCap = false
            val maxDataBytes = 1536L << 20
            while (!leftoverPackets.isEmpty && !hitCap && accumEstBytes < readerTargetBytes) {
              val peek = leftoverPackets.peekFirst()
              val pRows = peek.rowCount
              val pData = peek.dataSize
              if (pendingPackets.nonEmpty &&
                  (accumRows + pRows > maxAccumRows || accumDataBytes + pData > maxDataBytes)) {
                hitCap = true
              } else {
                val sp = leftoverPackets.removeFirst()
                pendingPackets += sp
                if (!sp.isInProcess && sp.currentDevBuf != null) pendingDevBytes += sp.dataSize
                accumEstBytes += sp.uncompressedDataSize
                accumDataBytes += pData
                accumRows += pRows
                recordPacketMetrics(sp)
              }
            }
            while (!sourceExhausted && !hitCap &&
                accumEstBytes < readerTargetBytes &&
                accumRows < maxAccumRows) {
              fanout match {
                case Some((stream, index)) =>
                  val (pktOpt, waitedMs) = stream.poll(index, context, timeoutMs, beforeWait)
                  if (waitedMs > 0L) readMetrics.incFetchWaitTime(waitedMs)
                  pktOpt match {
                    case Some(pkt) =>
                      val pRows = pkt.rowCount
                      val pData = pkt.dataSize
                      if (pendingPackets.nonEmpty &&
                          (accumRows + pRows > maxAccumRows ||
                            accumDataBytes + pData > maxDataBytes)) {
                        leftoverPackets.addLast(pkt)
                        hitCap = true
                      } else {
                        pendingPackets += pkt
                        if (!pkt.isInProcess && pkt.currentDevBuf != null) {
                          pendingDevBytes += pkt.dataSize
                        }
                        accumEstBytes += pkt.uncompressedDataSize
                        accumDataBytes += pData
                        accumRows += pRows
                        recordPacketMetrics(pkt)
                      }
                    case None =>
                      sourceExhausted = true
                  }
                case None if useDirectCudaIpcStream =>
                  val (pktOpt, waitedMs) = exclusive.get.pollNext(context, timeoutMs, beforeWait)
                  if (waitedMs > 0L) readMetrics.incFetchWaitTime(waitedMs)
                  pktOpt match {
                    case Some(pkt) =>
                      pendingPackets += pkt
                      if (!pkt.isInProcess && pkt.currentDevBuf != null) {
                        pendingDevBytes += pkt.dataSize
                      }
                      accumEstBytes += math.max(1L, pkt.uncompressedDataSize)
                      accumDataBytes += pkt.dataSize
                      accumRows += pkt.rowCount
                      recordPacketMetrics(pkt)
                    case None =>
                      sourceExhausted = true
                      exclusive.foreach(_.close())
                  }
                case None =>
                  val (pkts, waitedMs) = exclusive.get.pollAvailable(
                    context, 128, timeoutMs, beforeWait)
                  if (waitedMs > 0L) readMetrics.incFetchWaitTime(waitedMs)
                  if (pkts.isEmpty) {
                    sourceExhausted = true
                    exclusive.foreach(_.close())
                  } else {
                    var i = 0
                    while (i < pkts.length) {
                      val pkt = pkts(i)
                      val pRows = pkt.rowCount
                      val pData = pkt.dataSize
                      if (hitCap ||
                          (pendingPackets.nonEmpty &&
                            (accumRows + pRows > maxAccumRows ||
                              accumDataBytes + pData > maxDataBytes))) {
                        hitCap = true
                        leftoverPackets.addLast(pkt)
                      } else {
                        pendingPackets += pkt
                        if (!pkt.isInProcess && pkt.currentDevBuf != null) {
                          pendingDevBytes += pkt.dataSize
                        }
                        accumEstBytes += pkt.uncompressedDataSize
                        accumDataBytes += pData
                        accumRows += pRows
                        recordPacketMetrics(pkt)
                      }
                      i += 1
                    }
                  }
              }
            }
            if (pendingPackets.nonEmpty) {
              val toBuild = pendingPackets.toArray
              pendingPackets.clear()
              pendingDevBytes = 0L
              Arm.closeOnExcept(toBuild) { _ =>
                RapidsUcxPacket.stageDiskPacketsToContiguousHost(toBuild)
                if (sparkTypes.nonEmpty) {
                  RapidsUcxPacket.decompressHostKudoBeforeSemaphore(toBuild)
                }
                StreamingStageGroupAdmission.acquireForReadyBatch(context)
                yielded = false
              }
              coalescedIter = if (toBuild.length == 1 &&
                  !toBuild(0).isKudoPacket && !toBuild(0).hasDiskPayload) {
                Iterator.single(Arm.withResource(toBuild(0))(_.toColumnarBatch(sparkTypes)))
              } else {
                RapidsUcxPacket.coalescePacketsToBatches(
                  toBuild, sparkTypes, codecConfigs, maxDecompressBatchMemory)
              }
            }
          }
        }
        nextBatch.isDefined
      }

      override def next(): ColumnarBatch = {
        if (!hasNext) {
          throw new NoSuchElementException("End of Rapids UCX pipelined stream")
        }
        val b = nextBatch.get
        nextBatch = None
        b
      }
    }

    val pairIter = batchIter.map(cb => (0, cb)).asInstanceOf[Iterator[Product2[K, C]]]
    val completionIter = CompletionIterator[Product2[K, C], Iterator[Product2[K, C]]](
      pairIter, context.taskMetrics().mergeShuffleReadMetrics())
    new InterruptibleIterator[Product2[K, C]](context, completionIter)
  }

  private def startSources(meta: RapidsShuffleMetaReply, exchangeQueue: RapidsUcxExchangeQueue,
      singleDestination: Boolean): Unit = {
    val localSources = new ArrayBuffer[RapidsLocalIntraSource]()
    var p = 0
    while (p < meta.peers.length) {
      val peer = meta.peers(p)
      var rid = startPartition
      while (rid < endPartition) {
        if (peer.executorId == localExecutorId) {
          val localSrc = new RapidsLocalIntraSource(
            handle.shuffleId, meta.numPartitions, rid, singleDestination, exchangeQueue)
          exchangeQueue.registerSource(localSrc)
          localSources += localSrc
        } else {
          val bridge = rapidsBridgeOpt.getOrElse(
            throw new IllegalStateException(
              s"RapidsUcxTransportBridge unavailable for remote peer $peer"))
          // Register count BEFORE starting async receive so `completedSources` cannot reach
          // `expectedSources` prematurely if an empty peer finishes immediately.
          val placeholder = new ProxyRapidsSourceHandle()
          exchangeQueue.registerSource(placeholder)
          val remoteSrc = bridge.openRemoteSource(
            peer, handle.shuffleId, meta.numPartitions, rid, singleDestination, exchangeQueue)
          placeholder.bind(remoteSrc)
        }
        rid += 1
      }
      p += 1
    }
    exchangeQueue.markNoMoreSources()
    var ls = 0
    while (ls < localSources.length) {
      localSources(ls).start()
      ls += 1
    }
  }
}

/**
 * Multiplexed live multi-partition streaming reader for `GpuWriteFilesExec` (`Fix 2a`):
 * connects all assigned `partitionIds` at `t = 0` so `RapidsUcxOutputQueue` sees 100% connected
 * partitions immediately without `readerWaves` deferral, and yields `(subIndex, ColumnarBatch)`
 * directly from GPU HBM as each sub-partition reaches `subTargetBytes` or EOF.
 */
private[shims] final class RapidsUcxMultiplexedPartitionReader(
    shuffleId: Int,
    sparkTypes: Array[DataType],
    partitionIds: Array[Int],
    localExecutorId: String,
    rapidsBridgeOpt: Option[RapidsUcxTransportBridge],
    fetchShuffleMeta: (() => Unit) => RapidsShuffleMetaReply,
    context: TaskContext,
    readMetrics: ShuffleReadMetricsReporter,
    timeoutMs: Long,
    targetBatchBytes: Long,
    codecConfigs: TableCompressionCodecConfig,
    maxDecompressBatchMemory: Long) {

  def read(): Iterator[(Int, ColumnarBatch)] = {
    val numSub = partitionIds.length
    if (numSub == 0) {
      return Iterator.empty
    }
    var yielded = false
    def beforeWait(): Unit = {
      if (TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread) {
        GpuSemaphore.releaseIfNecessary(context)
        yielded = true
      }
    }

    beforeWait()
    val meta = fetchShuffleMeta(beforeWait)
    if (meta.allMappersDone) {
      RapidsUcxOutputQueueManager.markAllMappersDone(shuffleId, meta.numPartitions)
    }

    val devMem = GpuDeviceManager.getMemorySize
    val isLargeGpu = devMem >= (80L << 30)
    val subTargetBytes: Long = if (numSub > 16) {
      if (isLargeGpu) 64L << 20 else 32L << 20
    } else if (numSub > 4) {
      if (isLargeGpu) 128L << 20 else 64L << 20
    } else {
      math.min(targetBatchBytes, if (isLargeGpu) 256L << 20 else 128L << 20)
    }
    val taskBufferedSoftCap: Long = if (isLargeGpu) 1024L << 20 else 192L << 20
    val maxAccumRows: Long = Int.MaxValue / 2
    val maxDataBytes: Long = if (isLargeGpu) 1024L << 20 else 256L << 20

    val muxLock = new Object()
    val muxSignal = new AtomicBoolean(false)
    val perPartCredit = math.max(8L << 20,
      (if (isLargeGpu) 1536L << 20 else 256L << 20) / math.max(1, numSub))
    val queues = new Array[RapidsUcxExchangeQueue](numSub)
    val accumPkts = Array.fill(numSub)(new ArrayBuffer[RapidsUcxPacket](16))
    val accumEst = new Array[Long](numSub)
    val accumData = new Array[Long](numSub)
    val accumRows = new Array[Long](numSub)
    val subExhausted = new Array[Boolean](numSub)
    var exhaustedCount = 0
    var totalBufferedData = 0L

    val readerActiveEnded = new AtomicBoolean(false)
    def finishConsumerReaderOnce(): Unit = {
      if (readerActiveEnded.compareAndSet(false, true)) {
        RapidsUcxOutputQueueManager.endConsumerReader(shuffleId)
      }
    }

    var qi = 0
    try {
      while (qi < numSub) {
        val eq = new RapidsUcxExchangeQueue(shuffleId, 256, 128, perPartCredit)
        eq.setOnStateChangeListener(() => {
          muxSignal.set(true)
          muxLock.synchronized { muxLock.notifyAll() }
        })
        queues(qi) = eq
        qi += 1
      }
      RapidsUcxOutputQueueManager.beginConsumerReader(shuffleId)
      val localSources = new ArrayBuffer[RapidsLocalIntraSource](numSub)
      var p = 0
      while (p < meta.peers.length) {
        val peer = meta.peers(p)
        var s = 0
        while (s < numSub) {
          val rid = partitionIds(s)
          val eq = queues(s)
          if (peer.executorId == localExecutorId) {
            val localSrc = new RapidsLocalIntraSource(
              shuffleId, meta.numPartitions, rid, singleUse = meta.singleUse, eq)
            eq.registerSource(localSrc)
            localSources += localSrc
          } else {
            val bridge = rapidsBridgeOpt.getOrElse(
              throw new IllegalStateException(
                s"RapidsUcxTransportBridge unavailable for remote peer $peer"))
            val placeholder = new ProxyRapidsSourceHandle()
            eq.registerSource(placeholder)
            val remoteSrc = bridge.openRemoteSource(
              peer, shuffleId, meta.numPartitions, rid, meta.singleUse, eq)
            placeholder.bind(remoteSrc)
          }
          s += 1
        }
        p += 1
      }
      var m = 0
      while (m < numSub) {
        queues(m).markNoMoreSources()
        m += 1
      }
      var ls = 0
      while (ls < localSources.length) {
        localSources(ls).start()
        ls += 1
      }
    } catch {
      case t: Throwable =>
        finishConsumerReaderOnce()
        var c = 0
        while (c < numSub) {
          if (queues(c) != null) queues(c).close()
          accumPkts(c).safeClose()
          c += 1
        }
        throw t
    }

    onTaskCompletion(context) {
      finishConsumerReaderOnce()
      var c = 0
      while (c < numSub) {
        if (queues(c) != null) queues(c).close()
        accumPkts(c).safeClose()
        accumPkts(c).clear()
        c += 1
      }
    }

    val baseIter = new Iterator[(Int, ColumnarBatch)] {
      private var nextPair: Option[(Int, ColumnarBatch)] = None
      private var activeSubIdx: Int = -1
      private var activeCoalescedIter: Iterator[ColumnarBatch] = Iterator.empty
      private var scanCursor: Int = 0
      private var idleWaitedMs: Long = 0L

      onTaskCompletion(context) {
        activeCoalescedIter match {
          case ac: AutoCloseable => ac.close()
          case _ =>
        }
        activeCoalescedIter = Iterator.empty
        nextPair.foreach(_._2.close())
        nextPair = None
      }

      private def recordPacketMetrics(pkt: RapidsUcxPacket): Unit = {
        val bytes = pkt.dataSize
        if (pkt.isLocalRead) {
          readMetrics.incLocalBlocksFetched(1)
          readMetrics.incLocalBytesRead(bytes)
        } else {
          readMetrics.incRemoteBlocksFetched(1)
          readMetrics.incRemoteBytesRead(bytes)
        }
      }

      private def drainQueuesOnce(): Boolean = {
        var anyDrained = false
        var s = 0
        while (s < numSub) {
          if (!subExhausted(s) && accumRows(s) < maxAccumRows && accumData(s) < maxDataBytes) {
            val (pkts, isDone) = queues(s).drainAvailableNonBlocking(64)
            if (pkts.nonEmpty) {
              anyDrained = true
              idleWaitedMs = 0L
              var k = 0
              while (k < pkts.length) {
                val pkt = pkts(k)
                accumPkts(s) += pkt
                accumEst(s) += pkt.uncompressedDataSize
                accumData(s) += pkt.dataSize
                accumRows(s) += pkt.rowCount
                totalBufferedData += pkt.dataSize
                recordPacketMetrics(pkt)
                k += 1
              }
            }
            if (isDone && !subExhausted(s)) {
              subExhausted(s) = true
              exhaustedCount += 1
              queues(s).close()
            }
          }
          s += 1
        }
        anyDrained
      }

      private def pickReadySubIdx(): Int = {
        var checked = 0
        while (checked < numSub) {
          val idx = (scanCursor + checked) % numSub
          if (accumPkts(idx).nonEmpty &&
              (accumEst(idx) >= subTargetBytes ||
                accumRows(idx) >= maxAccumRows ||
                accumData(idx) >= maxDataBytes ||
                subExhausted(idx))) {
            scanCursor = (idx + 1) % numSub
            return idx
          }
          checked += 1
        }
        if (totalBufferedData >= taskBufferedSoftCap || exhaustedCount >= numSub) {
          var bestIdx = -1
          var bestBytes = 0L
          var b = 0
          while (b < numSub) {
            if (accumPkts(b).nonEmpty && accumData(b) >= bestBytes) {
              bestBytes = accumData(b)
              bestIdx = b
            }
            b += 1
          }
          if (bestIdx >= 0) {
            scanCursor = (bestIdx + 1) % numSub
            return bestIdx
          }
        }
        -1
      }

      override def hasNext: Boolean = {
        while (nextPair.isEmpty) {
          if (activeCoalescedIter.hasNext) {
            val cb = activeCoalescedIter.next()
            readMetrics.incRecordsRead(cb.numRows())
            nextPair = Some((activeSubIdx, cb))
          } else {
            beforeWait()
            drainQueuesOnce()
            var chosen = pickReadySubIdx()
            while (chosen < 0 && exhaustedCount < numSub) {
              muxSignal.set(false)
              drainQueuesOnce()
              chosen = pickReadySubIdx()
              if (chosen < 0 && exhaustedCount < numSub) {
                val waitStart = System.currentTimeMillis()
                if (!muxSignal.get()) {
                  muxLock.synchronized {
                    if (!muxSignal.get()) {
                      com.nvidia.spark.rapids.jni.RmmSpark.currentThreadStartRetryBlock()
                      try {
                        muxLock.wait(5L)
                      } finally {
                        com.nvidia.spark.rapids.jni.RmmSpark.currentThreadEndRetryBlock()
                      }
                    }
                  }
                }
                val elapsed = math.max(0L, System.currentTimeMillis() - waitStart)
                if (elapsed > 0L) {
                  readMetrics.incFetchWaitTime(elapsed)
                  idleWaitedMs += elapsed
                }
                if (context != null && context.isInterrupted()) {
                  throw new InterruptedException(
                    "Task interrupted waiting on Rapids UCX multiplexed exchange reader")
                }
                if (idleWaitedMs > timeoutMs) {
                  throw new PipelinedGroupLostException(shuffleId,
                    s"Rapids UCX multiplexed reader timed out after ${idleWaitedMs}ms")
                }
                drainQueuesOnce()
                chosen = pickReadySubIdx()
              }
            }
            if (chosen >= 0) {
              val toBuild = accumPkts(chosen).toArray
              accumPkts(chosen).clear()
              totalBufferedData = math.max(0L, totalBufferedData - accumData(chosen))
              accumEst(chosen) = 0L
              accumData(chosen) = 0L
              accumRows(chosen) = 0L
              activeSubIdx = chosen
              Arm.closeOnExcept(toBuild) { _ =>
                RapidsUcxPacket.stageDiskPacketsToContiguousHost(toBuild)
                if (sparkTypes.nonEmpty) {
                  RapidsUcxPacket.decompressHostKudoBeforeSemaphore(toBuild)
                }
                StreamingStageGroupAdmission.acquireForReadyBatch(context)
                yielded = false
              }
              activeCoalescedIter = RapidsUcxPacket.coalescePacketsToBatches(
                toBuild, sparkTypes, codecConfigs, maxDecompressBatchMemory)
            } else if (exhaustedCount >= numSub) {
              finishConsumerReaderOnce()
              if (yielded) {
                GpuSemaphore.acquireIfNecessary(context)
                yielded = false
              }
              return false
            }
          }
        }
        nextPair.isDefined
      }

      override def next(): (Int, ColumnarBatch) = {
        if (!hasNext) {
          throw new NoSuchElementException("End of Rapids UCX multiplexed stream")
        }
        val res = nextPair.get
        nextPair = None
        res
      }
    }

    val completionIter = CompletionIterator[(Int, ColumnarBatch), Iterator[(Int, ColumnarBatch)]](
      baseIter, context.taskMetrics().mergeShuffleReadMetrics())
    new InterruptibleIterator[(Int, ColumnarBatch)](context, completionIter)
  }
}

private final class ProxyRapidsSourceHandle extends RapidsExchangeSourceHandle {
  @volatile private var delegate: RapidsExchangeSourceHandle = _
  @volatile private var pendingResume = false
  @volatile private var closed = false

  def bind(real: RapidsExchangeSourceHandle): Unit = synchronized {
    delegate = real
    if (closed) {
      real.close()
    } else if (pendingResume) {
      pendingResume = false
      real.resumeFromBackpressure()
    }
  }

  override def resumeFromBackpressure(): Unit = {
    val d = delegate
    if (d != null) {
      d.resumeFromBackpressure()
    } else {
      synchronized {
        if (delegate != null) {
          delegate.resumeFromBackpressure()
        } else {
          pendingResume = true
        }
      }
    }
  }

  override def close(): Unit = {
    val d = delegate
    if (d != null) {
      d.close()
    } else {
      synchronized {
        closed = true
        if (delegate != null) {
          delegate.close()
        }
      }
    }
  }
}

/**
 * Parallel-world implementation backing `RapidsPipelinedShuffleManager`:
 * runs Direct direct tag-matching UCX GPU-to-GPU streaming shuffle with bounded producer and
 * consumer VRAM queues (zero intermediate D2H/H2D, zero 16 MiB bounce-buffer windowing).
 */
class RapidsPipelinedShuffleInternalManager(conf: SparkConf, val isDriver: Boolean)
  extends RapidsPipelinedShuffleDelegate with Logging {

  private val rapidsConf = new RapidsConf(conf)
  private val groupCapacity = new StreamingGroupCapacity(
    rapidsConf.get(RapidsConf.MAX_CONCURRENT_STREAMING_GROUPS))
  // UCX admits producers in waves. Native writers must also release their task slots
  // before late readers start; Spark keeps delivery and ACK barriers in async cleanup.
  conf.setIfMissing(STREAMING_SHUFFLE_WRITER_WAIT_FOR_TERMINATION_ACKS, false)
  private val native = new StreamingShuffleManager
  private lazy val env = SparkEnv.get
  private val inProcess = RapidsShuffleInternalManagerBase.inProcess(conf)
  private val registeredExecutor = new AtomicBoolean(false)
  @volatile private var stopped = false
  private val fanouts = new UcxFanoutCache
  @volatile private var rapidsBridge: Option[RapidsUcxTransportBridge] = None
  private var execUcxPort: Int = -1
  private var execCleanupRef: Option[RpcEndpointRef] = None

  private lazy val driverCoordinatorEndpoint: Option[RapidsUcxPipelinedCoordinatorEndpoint] = {
    if (isDriver) {
      val ep = new RapidsUcxPipelinedCoordinatorEndpoint(env.rpcEnv)
      env.rpcEnv.setupEndpoint(RapidsUcxBlockId.COORDINATOR_ENDPOINT_NAME, ep)
      org.apache.spark.SparkContext.getActive.foreach { sc =>
        sc.addSparkListener(new org.apache.spark.scheduler.SparkListener {
          override def onExecutorRemoved(
              event: org.apache.spark.scheduler.SparkListenerExecutorRemoved): Unit = {
            ep.removeExecutor(event.executorId)
          }

          override def onOtherEvent(
              event: org.apache.spark.scheduler.SparkListenerEvent): Unit = event match {
            case e: org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd =>
              ep.endSqlExecution(e.executionId, sid => localCleanupShuffle(sid))
            case _ =>
          }
        })
      }
      Some(ep)
    } else {
      None
    }
  }

  private lazy val rawDriverCoordinatorRef: RpcEndpointRef =
    RpcUtils.makeDriverRef(RapidsUcxBlockId.COORDINATOR_ENDPOINT_NAME, conf, env.rpcEnv)

  private val shuffleMetaCache = new ConcurrentHashMap[
    (Int, Int), java.util.concurrent.CompletableFuture[RapidsShuffleMetaReply]]()

  private def queryShuffleMeta(shuffleId: Int, jobEpoch: Int,
      beforeWait: () => Unit): RapidsShuffleMetaReply = {
    lazy val cRef = coordinatorRef
    if (isDriver && inProcess) {
      driverCoordinatorEndpoint.get.localMeta(shuffleId, jobEpoch)
    } else if (jobEpoch < 0) {
      beforeWait()
      cRef.askSync[RapidsShuffleMetaReply](RapidsQueryShuffleMeta(shuffleId, jobEpoch))
    } else {
      val key = (shuffleId, jobEpoch)
      var created = false
      val fut = shuffleMetaCache.computeIfAbsent(key, _ => {
        created = true
        new java.util.concurrent.CompletableFuture[RapidsShuffleMetaReply]()
      })
      if (created) {
        try {
          beforeWait()
          fut.complete(
            cRef.askSync[RapidsShuffleMetaReply](RapidsQueryShuffleMeta(shuffleId, jobEpoch)))
        } catch {
          case t: Throwable =>
            shuffleMetaCache.remove(key, fut)
            fut.completeExceptionally(t)
            throw t
        }
      }
      if (!fut.isDone) beforeWait()
      fut.join()
    }
  }

  private def evictMetaCacheForShuffle(sid: Int): Unit = {
    val it = shuffleMetaCache.keySet().iterator()
    while (it.hasNext) {
      val k = it.next()
      if (k._1 == sid) {
        it.remove()
      }
    }
  }

  private def localCleanupShuffle(sid: Int): Boolean = {
    if (isDriver) GpuShuffleRegistry.unregisterPipelinedShuffle(sid)
    Option(GpuShuffleEnv.getCatalog).foreach(_.unregisterShuffle(sid, ShuffleStageMode.Pipelined))
    evictMetaCacheForShuffle(sid)
    fanouts.remove(sid)
    rapidsBridge.foreach(_.cleanupShuffle(sid))
    RapidsUcxOutputQueueManager.unregisterShuffle(sid)
  }

  private def ensureExecutorRegistered(): Unit = {
    if (!isDriver && !registeredExecutor.get()) {
      synchronized {
        if (!stopped && !registeredExecutor.get()) {
          val bmId = env.blockManager.blockManagerId
          val bridge = if (inProcess) None else Some(rapidsBridge.getOrElse {
            val created = RapidsUcxTransportBridge.create(rapidsConf)
            execUcxPort = created.startListener(bmId.host)
            rapidsBridge = Some(created)
            created
          })
          def normHost(h: String): String = if (h == "localhost") "127.0.0.1" else h
          val cleanupRef = execCleanupRef.getOrElse {
            val cleanupEp = new RapidsUcxExecutorCleanupEndpoint(
              env.rpcEnv,
              sid => localCleanupShuffle(sid),
              peer => {
                if (peer.executorId != env.executorId &&
                    normHost(peer.host) != normHost(bmId.host)) {
                  RapidsUcxOutputQueueManager.setHasRemotePeers(true)
                }
                bridge.foreach(_.connectPeer(peer))
              })
            val ref = env.rpcEnv.setupEndpoint(
              s"RapidsRapidsUcxExec-${env.executorId}-${System.nanoTime()}", cleanupEp)
            execCleanupRef = Some(ref)
            ref
          }
          val extraPorts = bridge.map(_.extraListenerPorts).getOrElse(Array.emptyIntArray)
          val reply = rawDriverCoordinatorRef.askSync[RegisterRapidsUcxExecutorReply](
            RegisterRapidsUcxExecutor(env.executorId, bmId.host, execUcxPort, cleanupRef,
              GpuDeviceManager.getMemorySize,
              RapidsPipelinedShuffleInternalManager.shuffleHostBytes(rapidsConf,
                GpuDeviceManager.getMemorySize),
              extraPorts))
          bridge.foreach(_.setLocalPeerIndex(reply.assignedPeerIndex))
          reply.existingPeers.foreach { peer =>
            if (peer.executorId != env.executorId) {
              if (normHost(peer.host) != normHost(bmId.host)) {
                RapidsUcxOutputQueueManager.setHasRemotePeers(true)
              }
              bridge.foreach(_.connectPeer(peer))
            }
          }
          registeredExecutor.set(true)
          RapidsUcxOutputQueueManager.setDrainStateListener { (sid, needed) =>
            try {
              rawDriverCoordinatorRef.send(RapidsShuffleDrainNeeded(sid, needed))
            } catch {
              case NonFatal(_) =>
            }
          }
        }
      }
    }
  }

  private def coordinatorRef: RpcEndpointRef = {
    if (isDriver) {
      driverCoordinatorEndpoint
      rawDriverCoordinatorRef
    } else {
      ensureExecutorRegistered()
      rawDriverCoordinatorRef
    }
  }

  private val startedBgRegister = new AtomicBoolean(false)

  override def eagerInit(): Unit = {
    if (isDriver) {
      Option(SparkEnv.get).foreach(_ => driverCoordinatorEndpoint)
    } else if (!registeredExecutor.get() && startedBgRegister.compareAndSet(false, true)) {
      // SparkEnv only initializes the receive endpoint for a top-level native manager.
      native.initializeReceiveServiceEndpoint()
      val capturedEnv = SparkEnv.get
      val t = new Thread("rapids-rapids-ucx-exec-register") {
        override def run(): Unit = {
          if (capturedEnv != null && SparkEnv.get == null) {
            SparkEnv.set(capturedEnv)
          }
          var attempts = 0
          while (!stopped && !registeredExecutor.get() && attempts < 600) {
            try {
              val e = SparkEnv.get
              if (e != null && e.blockManager != null && e.blockManager.blockManagerId != null) {
                ensureExecutorRegistered()
              }
            } catch {
              case NonFatal(_) =>
            }
            if (!registeredExecutor.get()) {
              attempts += 1
              try {
                Thread.sleep(100L)
              } catch {
                case _: InterruptedException => attempts = 600
              }
            }
          }
        }
      }
      t.setDaemon(true)
      t.start()
    }
  }

  if (isDriver) {
    Option(SparkEnv.get).foreach(_ => driverCoordinatorEndpoint)
  }

  private def stageReadsPipelined(root: org.apache.spark.rdd.RDD[_]): Boolean = {
    val visited = mutable.HashSet.empty[Int]
    val stack = mutable.ArrayStack[org.apache.spark.rdd.RDD[_]](root)
    var found = false
    while (stack.nonEmpty && !found) {
      val curr = stack.pop()
      if (curr != null && visited.add(curr.id)) {
        val deps = curr.dependencies
        var i = 0
        while (i < deps.length && !found) {
          deps(i) match {
            case _: PipelinedShuffleDependency[_, _, _] =>
              found = true
            case narrow: org.apache.spark.NarrowDependency[_] =>
              stack.push(narrow.rdd)
            case _ =>
          }
          i += 1
        }
      }
    }
    found
  }

  override def registerShuffle[K, V, C](
      shuffleId: Int,
      dependency: ShuffleDependency[K, V, C]): ShuffleHandle = dependency match {
    case gpu: GpuPipelinedShuffleDependency[K, V, C] =>
      registerGpuShuffle(shuffleId, gpu)
    case cpu: PipelinedShuffleDependency[K, V, C] =>
      native.registerShuffle(shuffleId, cpu)
    case other =>
      throw new IllegalArgumentException(
        s"RapidsPipelinedShuffleManager requires PipelinedShuffleDependency, got $other")
  }

  private def registerGpuShuffle[K, V, C](
      shuffleId: Int, pipeDep: GpuPipelinedShuffleDependency[K, V, C]): ShuffleHandle = {
    val numMaps = pipeDep.rdd.partitions.length
    val numParts = pipeDep.partitioner.numPartitions
    val multiplicity = pipeDep.readerRouteMultiplicity
    val replayCount = pipeDep.replayReaderRouteCount
    if (isDriver) {
      val sqlExecIdOpt = org.apache.spark.SparkContext.getActive
        .flatMap(sc => Option(sc.getLocalProperty(
          org.apache.spark.sql.execution.SQLExecution.EXECUTION_ID_KEY)))
        .flatMap(s => scala.util.Try(s.toLong).toOption)
      driverCoordinatorEndpoint.foreach(
        _.registerLocalShuffle(
          shuffleId, numMaps, numParts, multiplicity, replayCount, Some(pipeDep), sqlExecIdOpt))
    } else {
      coordinatorRef.askSync[Boolean](
        RegisterUcxPipelinedShuffle(shuffleId, numMaps, numParts, multiplicity, replayCount))
    }
    val pureProducer = numMaps > 64 && numParts >= 16 && !stageReadsPipelined(pipeDep.rdd)
    new RapidsPipelinedUcxHandle[K, V, C](shuffleId, numMaps, pipeDep, pureProducer)
  }

  override def getWriter[K, V](
      handle: ShuffleHandle,
      mapId: Long,
      context: TaskContext,
      metrics: ShuffleWriteMetricsReporter): ShuffleWriter[K, V] = {
    handle match {
      case _: StreamingShuffleHandle[_, _, _] =>
        native.getWriter(handle, mapId, context, metrics)
      case ucxHandle: RapidsPipelinedUcxHandle[K, V, _] =>
        ensureExecutorRegistered()
        // The queue owns payloads; the catalog guards the mode against blocking reclaim.
        Option(GpuShuffleEnv.getCatalog).foreach(
          _.registerPipelinedShuffle(ucxHandle.shuffleId, context.taskAttemptId()))
        val mapIndex = context.partitionId()
        val dep = ucxHandle.dependency
        val hostTee = dep.shared && !dep.singleDestination
        new RapidsUcxShuffleWriter[K, V](
          ucxHandle.shuffleId,
          dep.partitioner.numPartitions,
          mapIndex,
          dep.singleDestination,
          ucxHandle.isPureProducer,
          dep.queueBudget,
          hostTee,
          dep.streamingStageGroup.exists(_.readerWaves),
          context,
          metrics,
          env.blockManager.blockManagerId,
          () => {
            if (isDriver && inProcess) {
              driverCoordinatorEndpoint.get.mapperFinished(handle.shuffleId, mapIndex)
            } else {
              coordinatorRef.askSync[Boolean](RapidsMapperFinished(handle.shuffleId, mapIndex))
            }
          },
          if (inProcess && !hostTee) Some(dep.sparkTypes) else None,
          dep.metrics)
      case other =>
        throw new IllegalArgumentException(s"Unsupported shuffle handle: $other")
    }
  }

  override def getReaderImpl[K, C](
      handle: ShuffleHandle,
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter): ShuffleReader[K, C] = {
    handle match {
      case _: StreamingShuffleHandle[_, _, _] =>
        native.getReader(handle, startMapIndex, endMapIndex, startPartition, endPartition,
          context, metrics)
      case ucxHandle: RapidsPipelinedUcxHandle[K, _, C] =>
        ensureExecutorRegistered()
        val epochStr = context.getLocalProperty(RapidsUcxBlockId.RUN_EPOCH_PROP)
        val jobEpoch = if (epochStr != null) epochStr.toInt else -1
        val timeoutSec = math.max(120L, rapidsConf.shuffleTransportEarlyStartHeartbeatTimeout)
        val timeoutMs = timeoutSec * 1000L
        new RapidsUcxShuffleReader[K, C](
          ucxHandle,
          jobEpoch,
          startPartition,
          endPartition,
          env.executorId,
          ucxHandle.dependency.sparkTypes,
          rapidsBridge,
          beforeWait => queryShuffleMeta(ucxHandle.shuffleId, jobEpoch, beforeWait),
          context,
          metrics,
          fanouts,
          timeoutMs,
          rapidsConf.gpuTargetBatchSizeBytes,
          TableCompressionCodec.makeCodecConfig(rapidsConf),
          rapidsConf.shuffleCompressionMaxBatchMemory)
      case other =>
        throw new IllegalArgumentException(s"Unsupported shuffle handle: $other")
    }
  }

  override def startRun(epoch: Int): Unit = {
    driverCoordinatorEndpoint
    native.startRun(epoch)
  }

  override def endRun(epoch: Int): Unit = {
    native.endRun(epoch)
    driverCoordinatorEndpoint.foreach { ep =>
      ep.endJobEpoch(epoch, sid => localCleanupShuffle(sid))
    }
  }

  override def holdsShuffle(shuffleId: Int): Boolean = {
    driverCoordinatorEndpoint.exists(_.hasShuffle(shuffleId)) || native.holdsShuffle(shuffleId)
  }

  override def unregisterShuffle(shuffleId: Int): Boolean = {
    val gpuRemoved = localCleanupShuffle(shuffleId)
    val cpuRemoved = native.unregisterShuffle(shuffleId)
    val driverRemoved = driverCoordinatorEndpoint.filter(_.hasShuffle(shuffleId)).exists { ep =>
      ep.unregisterAndBroadcast(shuffleId, sid => localCleanupShuffle(sid))
    }
    gpuRemoved || cpuRemoved || driverRemoved
  }

  override def stop(): Unit = synchronized {
    // The executor plugin stops UCX before device teardown. SparkEnv.stop follows.
    if (!stopped) {
      stopped = true
      val cleanup = execCleanupRef
      val bridge = rapidsBridge
      execCleanupRef = None
      rapidsBridge = None
      RapidsPluginUtils.safeShutdown(Seq(
        () => shuffleMetaCache.clear(),
        () => fanouts.clear(),
        () => RapidsUcxOutputQueueManager.clearAll(),
        () => native.stop(),
        () => cleanup.foreach(ref => env.rpcEnv.stop(ref)),
        () => bridge.foreach(_.close())))
    }
  }

  private[shims] def updateDriverReplayLeases(shuffleId: Int, replayLeases: Int): Unit = {
    driverCoordinatorEndpoint.foreach(_.updateReplayLeases(shuffleId, replayLeases))
  }

  // Older Spark builds have no reader-wave scheduler. Keep their gang admission.
  private lazy val readerWaves: Boolean = driverCoordinatorEndpoint.exists { endpoint =>
    org.apache.spark.SparkContext.getActive.exists { sc =>
      val scheduler = sc.taskScheduler
      val reviveOpt = scheduler.getClass.getMethods.find(m =>
        m.getName == "reviveResidentOffers" && m.getParameterCount == 0)
      reviveOpt.foreach { rm =>
        endpoint.setOnAllMappersDoneRevive(() => rm.invoke(scheduler))
      }
      RapidsUcxOutputQueueManager.setDrainStateListener { (sid, needed) =>
        try {
          rawDriverCoordinatorRef.send(RapidsShuffleDrainNeeded(sid, needed))
        } catch {
          case NonFatal(_) =>
        }
      }
      val hook4 = scheduler.getClass.getMethods.find(m =>
        m.getName == "installResidentShuffleWaves" &&
          m.getParameterTypes.toSeq == Seq(
            classOf[Function1[_, _]], classOf[Function1[_, _]],
            classOf[Function1[_, _]], classOf[Function1[_, _]]))
      hook4 match {
        case Some(m4) =>
          m4.invoke(
            scheduler,
            (id: Int) => endpoint.pendingOutput(id),
            (id: Int) => endpoint.buildBlockerShuffleIds(id),
            (id: Int) => endpoint.isWaveShuffle(id),
            (id: Int) => endpoint.needsConsumerDrain(id))
          true
        case None =>
          val hook3 = scheduler.getClass.getMethods.find(m =>
            m.getName == "installResidentShuffleWaves" &&
              m.getParameterTypes.toSeq == Seq(
                classOf[Function1[_, _]], classOf[Function1[_, _]], classOf[Function1[_, _]]))
          hook3 match {
            case Some(m3) =>
              m3.invoke(
                scheduler,
                (id: Int) => endpoint.pendingOutput(id),
                (id: Int) => endpoint.buildBlockerShuffleIds(id),
                (id: Int) => endpoint.isWaveShuffle(id))
              true
            case None =>
              val hook2 = scheduler.getClass.getMethods.find(m =>
                m.getName == "installResidentShuffleWaves" &&
                  m.getParameterTypes.toSeq ==
                    Seq(classOf[Function1[_, _]], classOf[Function1[_, _]]))
              hook2 match {
                case Some(m2) =>
                  m2.invoke(
                    scheduler,
                    (id: Int) => endpoint.pendingOutput(id),
                    (id: Int) => endpoint.buildBlockerShuffleIds(id))
                  true
                case None =>
                  val hook1 = scheduler.getClass.getMethods.find(m =>
                    m.getName == "installResidentShuffleWaves" &&
                      m.getParameterTypes.toSeq == Seq(classOf[Function1[_, _]]))
                  hook1.foreach(_.invoke(scheduler, (id: Int) => endpoint.pendingOutput(id)))
                  hook1.isDefined
              }
          }
      }
    }
  }

  private[shims] def bindDriverShuffleReuseKey(
      shuffleId: Int, reuseKey: Int, buildReuseKeys: Set[Int]): Unit = {
    driverCoordinatorEndpoint.foreach(_.bindReuseKey(shuffleId, reuseKey, buildReuseKeys))
  }

  private[shims] def activeDriverConsumerTaskDemand: Int = {
    driverCoordinatorEndpoint.map(_.activeConsumerTaskDemand).getOrElse(0)
  }

  private[shims] def readMultiplexedPartitions(
      dep: GpuPipelinedShuffleDependency[_, _, _],
      partitionIds: Array[Int],
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter): Iterator[(Int, ColumnarBatch)] = {
    ensureExecutorRegistered()
    val shuffleId = dep.shuffleHandle.shuffleId
    val epochStr = context.getLocalProperty(RapidsUcxBlockId.RUN_EPOCH_PROP)
    val jobEpoch = if (epochStr != null) epochStr.toInt else -1
    val timeoutMs = math.max(120000L,
      rapidsConf.shuffleTransportEarlyStartHeartbeatTimeout.toLong)
    new RapidsUcxMultiplexedPartitionReader(
      shuffleId,
      dep.sparkTypes,
      partitionIds,
      env.executorId,
      rapidsBridge,
      beforeWait => queryShuffleMeta(shuffleId, jobEpoch, beforeWait),
      context,
      metrics,
      timeoutMs,
      rapidsConf.gpuTargetBatchSizeBytes,
      TableCompressionCodec.makeCodecConfig(rapidsConf),
      rapidsConf.shuffleCompressionMaxBatchMemory).read()
  }

  private[shims] def collectDriverClusterAudit(reset: Boolean): RapidsRtmAuditReply = {
    driverCoordinatorEndpoint
      .map(_.collectClusterAudit(reset))
      .getOrElse {
        val (d, h, a, o) = RapidsUcxOutputQueueManager.auditMetricsSnapshot()
        if (reset) RapidsUcxOutputQueueManager.resetAuditMetrics()
        RapidsRtmAuditReply(d, h, a, o)
      }
  }
}

object RapidsPipelinedShuffleInternalManager {
  private[spark] def shuffleHostBytes(conf: RapidsConf, fallback: Long): Long = {
    val pools = BigInt(conf.pageablePoolSize) + conf.pinnedPoolSize
    val limit = conf.offHeapLimit.filter(_ > 0L)
    if (pools > 0) pools.min(BigInt(limit.getOrElse(Long.MaxValue))).toLong
    else limit.getOrElse(fallback)
  }

  private[spark] def readerWaves: Boolean =
    SparkEnv.get.pipelinedShuffleManager.asInstanceOf[RapidsPipelinedShuffleManagerBase]
      .getRealImpl.asInstanceOf[RapidsPipelinedShuffleInternalManager].readerWaves

  private[spark] def groupCapacity: StreamingGroupCapacity =
    SparkEnv.get.pipelinedShuffleManager.asInstanceOf[RapidsPipelinedShuffleManagerBase]
      .getRealImpl.asInstanceOf[RapidsPipelinedShuffleInternalManager].groupCapacity

  def streamingStageGroupCapacity: Option[(Long, Long)] = {
    Option(SparkEnv.get).map(_.pipelinedShuffleManager).collect {
      case mgr: RapidsPipelinedShuffleManagerBase => mgr.getRealImpl
    }.collect {
      case internal: RapidsPipelinedShuffleInternalManager => internal
    }.flatMap(_.driverCoordinatorEndpoint).flatMap(_.streamingStageGroupCapacity)
  }

  def bindShuffleReuseKey(shuffleId: Int, reuseKey: Int, buildReuseKeys: Set[Int]): Unit = {
    Option(SparkEnv.get).flatMap(e => Option(e.pipelinedShuffleManager)).collect {
      case mgr: RapidsPipelinedShuffleManagerBase => mgr.getRealImpl
    }.collect {
      case internal: RapidsPipelinedShuffleInternalManager =>
        internal.bindDriverShuffleReuseKey(shuffleId, reuseKey, buildReuseKeys)
    }
  }

  def notifyReplayLeases(
      mgr: RapidsPipelinedShuffleManagerBase,
      shuffleId: Int,
      replayLeases: Int): Unit = {
    mgr.getRealImpl match {
      case internal: RapidsPipelinedShuffleInternalManager =>
        internal.updateDriverReplayLeases(shuffleId, replayLeases)
      case _ =>
    }
  }

  def currentActiveConsumerTaskDemand: Int = {
    Option(SparkEnv.get)
      .flatMap(e => Option(e.pipelinedShuffleManager))
      .collect { case mgr: RapidsPipelinedShuffleManagerBase => mgr.getRealImpl }
      .collect { case internal: RapidsPipelinedShuffleInternalManager =>
        internal.activeDriverConsumerTaskDemand
      }
      .getOrElse(0)
  }

  def readMultiplexedPartitions(
      dep: GpuPipelinedShuffleDependency[_, _, _],
      partitionIds: Array[Int],
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter): Iterator[(Int, ColumnarBatch)] = {
    val internal = SparkEnv.get.pipelinedShuffleManager
      .asInstanceOf[RapidsPipelinedShuffleManagerBase]
      .getRealImpl.asInstanceOf[RapidsPipelinedShuffleInternalManager]
    internal.readMultiplexedPartitions(dep, partitionIds, context, metrics)
  }

  def collectClusterRtmAudit(reset: Boolean = false): RapidsRtmAuditReply = {
    Option(SparkEnv.get)
      .flatMap(e => Option(e.pipelinedShuffleManager))
      .collect { case mgr: RapidsPipelinedShuffleManagerBase => mgr.getRealImpl }
      .collect { case internal: RapidsPipelinedShuffleInternalManager =>
        internal.collectDriverClusterAudit(reset)
      }
      .getOrElse {
        val (d, h, a, o) = RapidsUcxOutputQueueManager.auditMetricsSnapshot()
        if (reset) RapidsUcxOutputQueueManager.resetAuditMetrics()
        RapidsRtmAuditReply(d, h, a, o)
      }
  }

  def collectClusterRtmAuditJson(reset: Boolean): String = {
    val rep = collectClusterRtmAudit(reset)
    val totalBytes = rep.deviceDirectBytes + rep.hostSpilledPacketBytes
    val d2hRatio = if (totalBytes > 0L) {
      rep.hostSpilledPacketBytes.toDouble / totalBytes.toDouble
    } else {
      0.0
    }
    val overlapRatio = if (rep.groupActiveNs > 0L) {
      math.min(1.0, rep.overlapActiveNs.toDouble / rep.groupActiveNs.toDouble)
    } else {
      0.0
    }
    val activeMs = rep.groupActiveNs / 1000000.0
    val overlapMs = rep.overlapActiveNs / 1000000.0
    f"""{"device_direct_bytes":${rep.deviceDirectBytes},""" +
      f""""host_spilled_packet_bytes":${rep.hostSpilledPacketBytes},""" +
      f""""d2h_host_spill_ratio":$d2hRatio%.6f,""" +
      f""""group_active_ms":$activeMs%.3f,"overlap_active_ms":$overlapMs%.3f,""" +
      f""""producer_consumer_overlap_ratio":$overlapRatio%.6f}"""
  }
}
