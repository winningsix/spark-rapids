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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import ai.rapids.cudf.Cuda
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.shuffle._

import org.apache.spark.{Aggregator, InterruptibleIterator, PipelinedShuffleDependency, ShuffleDependency, SparkConf, SparkEnv, TaskContext}
import org.apache.spark.internal.Logging
import org.apache.spark.rpc.{RpcCallContext, RpcEndpointRef, RpcEnv, ThreadSafeRpcEndpoint}
import org.apache.spark.scheduler.MapStatus
import org.apache.spark.shuffle._
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase.METRIC_DATA_SIZE
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.{BlockManagerId, ShuffleBlockId}
import org.apache.spark.util.{CompletionIterator, RpcUtils}
import org.apache.spark.util.collection.ExternalSorter

private[shims] object RapidsUcxBlockId {
  val COORDINATOR_ENDPOINT_NAME = "RapidsUcxPipelinedCoordinator"
  val LIVE_REDUCE_PROP = "spark.pipelined.liveReducePartitions"
  val RUN_EPOCH_PROP = "spark.pipelined.runEpoch"

  def encodeSyntheticMapId(mapIndex: Int, chunkSeq: Int): Long = {
    ((mapIndex.toLong & 0x7FFFFFFFL) << 31) | (chunkSeq.toLong & 0x7FFFFFFFL)
  }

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

private[shims] object RapidsCpuFallbackBlockStore {
  private val blocks = new ConcurrentHashMap[ShuffleBlockId, Array[Byte]]()

  def put(blockId: ShuffleBlockId, bytes: Array[Byte]): Unit = {
    blocks.put(blockId, bytes)
  }

  def get(blockId: ShuffleBlockId, evict: Boolean): Array[Byte] = {
    val res = if (evict) blocks.remove(blockId) else blocks.get(blockId)
    if (res != null) res else Array.emptyByteArray
  }

  def removeBlock(blockId: ShuffleBlockId): Unit = {
    blocks.remove(blockId)
  }

  def unregisterShuffle(shuffleId: Int): Boolean = {
    var removedAny = false
    val it = blocks.keySet().iterator()
    while (it.hasNext) {
      val k = it.next()
      if (k.shuffleId == shuffleId) {
        it.remove()
        removedAny = true
      }
    }
    removedAny
  }

  def clearAll(): Unit = {
    blocks.clear()
  }
}

private[shims] final class RapidsPipelinedUcxHandle[K, V, C](
    shuffleId: Int,
    val numMaps: Int,
    override val dependency: GpuPipelinedShuffleDependency[K, V, C],
    val isPureProducer: Boolean = false)
  extends BaseShuffleHandle(shuffleId, dependency)

private[shims] final class RapidsPipelinedCpuFallbackHandle[K, V, C](
    shuffleId: Int,
    val numMaps: Int,
    override val dependency: PipelinedShuffleDependency[K, V, C])
  extends BaseShuffleHandle(shuffleId, dependency)

/**
 * Driver-side control-plane coordinator for Direct GPU UCX streaming shuffle (peer mesh
 * registration + 1-per-mapper completion barrier) and CPU fallback shuffles.
 *
 * Note: GPU shuffle data packets NEVER pass through or poll this endpoint per chunk; GPU chunks
 * stream peer-to-peer over `RapidsUcxStreamingCommunicator` (`sendTaggedNonBlocking` /
 * `recvTaggedNonBlocking`) and `RapidsLocalIntraSource`.
 */
private[shims] final class RapidsUcxPipelinedCoordinatorEndpoint(
    override val rpcEnv: RpcEnv)
  extends ThreadSafeRpcEndpoint with Logging {

  private final class PendingCpuPoll(
      val startReduceId: Int,
      val endReduceId: Int,
      val cursors: Array[Int],
      val context: RpcCallContext)

  private final class ShuffleControlState(
      val shuffleId: Int,
      val numMaps: Int,
      val numPartitions: Int,
      var multiplicity: Int,
      var replayRunsRemaining: Int,
      var depOpt: Option[PipelinedShuffleDependency[_, _, _]] = None) {
    val completedMappers = new java.util.BitSet(math.max(1, numMaps))
    val activeJobEpochs = mutable.HashSet.empty[Int]
    val createdAtMs: Long = System.currentTimeMillis()
    var hadAnyEpoch: Boolean = false
    var broadcastedAllDone: Boolean = numMaps == 0

    // Used only by rare CPU fallback shuffles (`RapidsPipelinedCpuFallbackWriter`).
    val cpuChunksByReduce: Array[ArrayBuffer[PublishedUcxChunk]] =
      Array.fill(numPartitions)(new ArrayBuffer[PublishedUcxChunk]())
    val waitingCpuPolls = new ArrayBuffer[PendingCpuPoll]()

    def allMappersDone: Boolean = completedMappers.cardinality() >= numMaps

    def hasLiveReplayLease: Boolean =
      depOpt.exists(_.isReplayLeaseAvailable) || replayRunsRemaining > 0

    def isSingleUse: Boolean = {
      val effMult =
        depOpt.map(_.readerRouteMultiplicity).fold(multiplicity)(math.max(multiplicity, _))
      effMult <= 1 && !hasLiveReplayLease
    }

    def buildCpuReplyIfReady(
        startReduceId: Int,
        endReduceId: Int,
        cursors: Array[Int]): Option[PollUcxReduceReply] = {
      var unreadCount = 0
      var rid = startReduceId
      while (rid < endReduceId) {
        val buf = cpuChunksByReduce(rid)
        unreadCount += math.max(0, buf.length - cursors(rid - startReduceId))
        rid += 1
      }
      val done = allMappersDone
      if (done || unreadCount > 0) {
        val out = new Array[PublishedUcxChunk](unreadCount)
        val newCursors = cursors.clone()
        var pos = 0
        var r = startReduceId
        while (r < endReduceId) {
          val buf = cpuChunksByReduce(r)
          val rel = r - startReduceId
          var c = cursors(rel)
          while (c < buf.length) {
            out(pos) = buf(c)
            pos += 1
            c += 1
          }
          newCursors(rel) = buf.length
          r += 1
        }
        Some(PollUcxReduceReply(out, newCursors, done, isSingleUse))
      } else {
        None
      }
    }
  }

  private final class PendingRapidsMetaQuery(
      val shuffleId: Int,
      val jobEpoch: Int,
      val context: RpcCallContext)

  private val shuffles = new ConcurrentHashMap[Int, ShuffleControlState]()
  private val jobToShuffles = new ConcurrentHashMap[Int, mutable.HashSet[Int]]()
  private val execToShuffles = new ConcurrentHashMap[Long, mutable.HashSet[Int]]()
  private val executorEndpoints = new ConcurrentHashMap[String, RpcEndpointRef]()
  private val rapidsPeers = new ConcurrentHashMap[String, RapidsUcxPeerInfo]()
  private val waitingMetaQueries = new ArrayBuffer[PendingRapidsMetaQuery]()
  private val nextPeerIdx = new AtomicInteger(1)
  private val capacities = mutable.HashMap.empty[String, (Long, Long)]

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
      localCleanup(sid)
      broadcastCleanupToExecutors(sid)
    }
  }

  def endSqlExecution(execId: Long, localCleanup: Int => Unit): Unit = {
    org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils
      .clearPendingReservations()
    val toCleanup = new ArrayBuffer[Int]()
    synchronized {
      val set = execToShuffles.remove(execId)
      if (set != null) {
        set.foreach { shuffleId =>
          val removed = shuffles.remove(shuffleId)
          if (removed != null) {
            removed.waitingCpuPolls.foreach { p =>
              p.context.reply(PollUcxReduceReply(Array.empty, p.cursors, true, true))
            }
            removed.waitingCpuPolls.clear()
          }
          toCleanup += shuffleId
        }
      }
    }
    toCleanup.foreach { sid =>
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
      val removed = shuffles.remove(shuffleId)
      if (removed != null) {
        removed.waitingCpuPolls.foreach { p =>
          p.context.reply(PollUcxReduceReply(Array.empty, p.cursors, true, true))
        }
        removed.waitingCpuPolls.clear()
        true
      } else {
        false
      }
    }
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
      if (st.activeJobEpochs.nonEmpty) {
        st.hadAnyEpoch = true
      }
      val isLiveOrStarting =
        st.activeJobEpochs.nonEmpty || (!st.hadAnyEpoch && (nowMs - st.createdAtMs) < 15000L)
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

  override def receive: PartialFunction[Any, Unit] = {
    case msg: PublishUcxMapBatch =>
      handleCpuPublishMapBatch(msg)

    case EvictConsumedUcxBlocks(shuffleId, serverExecId, synIds, rIds) =>
      val ref = executorEndpoints.get(serverExecId)
      if (ref != null) {
        try {
          ref.send(EvictConsumedUcxBlocks(shuffleId, serverExecId, synIds, rIds))
        } catch {
          case NonFatal(_) =>
        }
      }
  }

  private def handleCpuPublishMapBatch(msg: PublishUcxMapBatch): Unit = {
    val PublishUcxMapBatch(
      shuffleId, mapIndex, chunkSeq, serverId, reduceIds, byteSizes, mapperDone) = msg
    synchronized {
      val st = shuffles.get(shuffleId)
      if (st != null) {
        val synMapId = RapidsUcxBlockId.encodeSyntheticMapId(mapIndex, chunkSeq)
        var i = 0
        while (i < reduceIds.length) {
          val rid = reduceIds(i)
          st.cpuChunksByReduce(rid) +=
            PublishedUcxChunk(synMapId, mapIndex, rid, serverId, byteSizes(i))
          i += 1
        }
        if (mapperDone) {
          st.completedMappers.set(mapIndex)
        }
        if (st.waitingCpuPolls.nonEmpty) {
          val stillWaiting = new ArrayBuffer[PendingCpuPoll](st.waitingCpuPolls.length)
          st.waitingCpuPolls.foreach { p =>
            st.buildCpuReplyIfReady(p.startReduceId, p.endReduceId, p.cursors) match {
              case Some(reply) => p.context.reply(reply)
              case None => stillWaiting += p
            }
          }
          st.waitingCpuPolls.clear()
          st.waitingCpuPolls ++= stillWaiting
        }
      }
    }
  }

  override def receiveAndReply(context: RpcCallContext): PartialFunction[Any, Unit] = {
    case RegisterRapidsUcxExecutor(execId, host, ucxPort, ref, deviceBytes, hostBytes) =>
      val existingPeers = new ArrayBuffer[RapidsUcxPeerInfo]()
      val existingRefs = new ArrayBuffer[(String, RpcEndpointRef)]()
      val peerInfo = synchronized {
        val prior = rapidsPeers.get(execId)
        val idx = if (prior != null) prior.peerIndex else nextPeerIdx.getAndIncrement()
        val info = RapidsUcxPeerInfo(execId, idx, host, ucxPort)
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

    case msg: PublishUcxMapBatch =>
      handleCpuPublishMapBatch(msg)
      context.reply(true)

    case msg @ FetchCpuPipelinedBlocks(_, serverExecId, _, _) =>
      val ref = executorEndpoints.get(serverExecId)
      if (ref == null) {
        context.reply(Array.fill(msg.syntheticMapIds.length)(Array.emptyByteArray))
      } else {
        try {
          context.reply(ref.askSync[Array[Array[Byte]]](msg))
        } catch {
          case NonFatal(e) =>
            context.sendFailure(e)
        }
      }

    case PollUcxReduceChunks(shuffleId, jobEpoch, startReduceId, endReduceId, cursors) =>
      synchronized {
        val st = shuffles.get(shuffleId)
        if (st == null) {
          context.reply(PollUcxReduceReply(Array.empty, cursors, true, true))
        } else {
          recordJobEpochLocked(st, jobEpoch)
          st.buildCpuReplyIfReady(startReduceId, endReduceId, cursors) match {
            case Some(reply) => context.reply(reply)
            case None =>
              st.waitingCpuPolls +=
                new PendingCpuPoll(startReduceId, endReduceId, cursors.clone(), context)
          }
        }
      }
  }
}

/**
 * Executor-side control endpoint receiving Rapids peer updates, `RapidsAllMappersDone`, and shuffle
 * cleanup broadcasts.
 */
private[shims] final class RapidsUcxExecutorCleanupEndpoint(
    override val rpcEnv: RpcEnv,
    cleanupFn: Int => Unit,
    evictBlockFn: ShuffleBlockId => Unit,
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

    case EvictConsumedUcxBlocks(shuffleId, _, synMapIds, reduceIds) =>
      var i = 0
      while (i < synMapIds.length) {
        try {
          evictBlockFn(ShuffleBlockId(shuffleId, synMapIds(i), reduceIds(i)))
        } catch {
          case NonFatal(_) =>
        }
        i += 1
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

    case FetchCpuPipelinedBlocks(shuffleId, _, synMapIds, reduceIds) =>
      val out = new Array[Array[Byte]](synMapIds.length)
      var i = 0
      while (i < synMapIds.length) {
        out(i) = RapidsCpuFallbackBlockStore.get(
          ShuffleBlockId(shuffleId, synMapIds(i), reduceIds(i)), evict = false)
        i += 1
      }
      context.reply(out)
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
    context: TaskContext,
    metricsReporter: ShuffleWriteMetricsReporter,
    localBlockManagerId: BlockManagerId,
    finishMap: () => Unit,
    localTypes: Option[Array[DataType]],
    sqlMetrics: Map[String, SQLMetric])
  extends ShuffleWriter[K, V] with Logging {

  private val dataSizeMetric: Option[SQLMetric] = sqlMetrics.get(METRIC_DATA_SIZE)
  private val liveMaskOpt: Option[Array[Boolean]] =
    RapidsUcxBlockId.parseLiveReduceMask(context, numPartitions)
  private val enforceBackpressure: Boolean = isSingleUse && liveMaskOpt.isEmpty
  private var finished = false

  private var yielded = false
  private def beforeWait(): Unit = {
    if (!yielded && GpuSemaphore.isHoldingSemaphore(context)) {
      GpuSemaphore.releaseIfNecessary(context)
      yielded = true
    }
  }

  private def resume(): Unit = {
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
      resume()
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

      def flushPendingBatch(): Unit = {
        if (pendingIds.nonEmpty) {
          // Ensure all partition slices in this batch are materialized in HBM before exposing
          // raw device addresses to the background `RapidsUcxStreamingCommunicator` thread.
          if (localTypes.isEmpty) Cuda.DEFAULT_STREAM.sync()
          outputQueue.enqueueBatch(pendingIds.toArray, pendingPkts.toArray, isSingleUse,
            hostBudget)
          pendingIds.clear()
          pendingPkts.clear()
          if (enforceBackpressure) {
            outputQueue.awaitCapacityIfOverloaded(context, beforeWait)
            resume()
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
          val pktOpt: Option[RapidsUcxPacket] = if (localTypes.isDefined) {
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
            Some(RapidsUcxPacket.fromDegenerateMeta(MetaUtils.buildDegenerateTableMeta(cb)))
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
    timeoutMs: Long)
  extends ShuffleReader[K, C] with Logging {

  override def read(): Iterator[Product2[K, C]] = {
    var yielded = false
    def beforeWait(): Unit = {
      if (!yielded && GpuSemaphore.isHoldingSemaphore(context) &&
          TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread) {
        GpuSemaphore.releaseIfNecessary(context)
        yielded = true
      }
    }
    val meta = fetchShuffleMeta(beforeWait)
    if (yielded) {
      GpuSemaphore.acquireIfNecessary(context)
      yielded = false
    }
    if (meta.allMappersDone) {
      RapidsUcxOutputQueueManager.markAllMappersDone(handle.shuffleId, meta.numPartitions)
    }

    val exchangeQueue = new RapidsUcxExchangeQueue(handle.shuffleId)
    onTaskCompletion(context) {
      exchangeQueue.close()
    }

    val localSources = new ArrayBuffer[RapidsLocalIntraSource]()
    var p = 0
    while (p < meta.peers.length) {
      val peer = meta.peers(p)
      var rid = startPartition
      while (rid < endPartition) {
        if (peer.executorId == localExecutorId) {
          val localSrc = new RapidsLocalIntraSource(
            handle.shuffleId, meta.numPartitions, rid, meta.singleUse, exchangeQueue)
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
            peer, handle.shuffleId, meta.numPartitions, rid, meta.singleUse, exchangeQueue)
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

    val batchIter = new Iterator[ColumnarBatch] {
      private var nextBatch: Option[ColumnarBatch] = None
      private var exhausted = false

      onTaskCompletion(context) {
        nextBatch.foreach(_.close())
        nextBatch = None
      }

      override def hasNext: Boolean = {
        while (nextBatch.isEmpty && !exhausted) {
          val (pktOpt, waitedMs) = exchangeQueue.pollNext(context, timeoutMs, beforeWait)
          if (waitedMs > 0L) {
            readMetrics.incFetchWaitTime(waitedMs)
          }
          pktOpt match {
            case Some(pkt) =>
              val bytes = pkt.dataSize
              val cb = Arm.closeOnExcept(pkt) { packet =>
                GpuSemaphore.acquireIfNecessary(context)
                yielded = false
                packet.toColumnarBatch(sparkTypes)
              }
              nextBatch = Some(cb)
              if (pkt.isInProcess) {
                readMetrics.incLocalBlocksFetched(1)
                readMetrics.incLocalBytesRead(bytes)
              } else {
                readMetrics.incRemoteBlocksFetched(1)
                readMetrics.incRemoteBytesRead(bytes)
              }
              readMetrics.incRecordsRead(cb.numRows())
            case None =>
              exhausted = true
              exchangeQueue.close()
              if (yielded) {
                GpuSemaphore.acquireIfNecessary(context)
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

private[shims] final class RapidsPipelinedCpuFallbackWriter[K, V, C](
    handle: RapidsPipelinedCpuFallbackHandle[K, V, C],
    mapIndex: Int,
    context: TaskContext,
    metricsReporter: ShuffleWriteMetricsReporter,
    serverId: BlockManagerId,
    coordinatorRef: RpcEndpointRef)
  extends ShuffleWriter[K, V] {

  private val dep = handle.dependency
  private val numPartitions = dep.partitioner.numPartitions
  private var finished = false

  override def write(records: Iterator[Product2[K, V]]): Unit = {
    val serInstance = dep.serializer.newInstance()
    val partOut = new Array[ByteArrayOutputStream](numPartitions)
    val partSer = new Array[org.apache.spark.serializer.SerializationStream](numPartitions)
    var totalRecords = 0L

    val kvIter: Iterator[Product2[K, Any]] = if (dep.mapSideCombine) {
      require(dep.aggregator.isDefined, "Map-side combine without Aggregator")
      dep.aggregator.get.combineValuesByKey(records, context)
    } else {
      records
    }

    val anyTag = scala.reflect.ClassTag.AnyRef.asInstanceOf[scala.reflect.ClassTag[Any]]
    while (kvIter.hasNext) {
      val pair = kvIter.next()
      val partId = dep.partitioner.getPartition(pair._1)
      var ss = partSer(partId)
      if (ss == null) {
        val bos = new ByteArrayOutputStream(256)
        partOut(partId) = bos
        ss = serInstance.serializeStream(bos)
        partSer(partId) = ss
      }
      ss.writeKey[Any](pair._1)(anyTag)
      ss.writeValue[Any](pair._2)(anyTag)
      totalRecords += 1L
    }

    val reduceIds = new ArrayBuffer[Int]()
    val byteSizes = new ArrayBuffer[Long]()
    val synMapId = RapidsUcxBlockId.encodeSyntheticMapId(mapIndex, 0)
    var totalBytes = 0L
    var pid = 0
    while (pid < numPartitions) {
      if (partSer(pid) != null) {
        partSer(pid).close()
        val arr = partOut(pid).toByteArray
        if (arr.nonEmpty) {
          RapidsCpuFallbackBlockStore.put(ShuffleBlockId(handle.shuffleId, synMapId, pid), arr)
          reduceIds += pid
          byteSizes += arr.length.toLong
          totalBytes += arr.length.toLong
        }
      }
      pid += 1
    }

    coordinatorRef.askSync[Boolean](PublishUcxMapBatch(
      handle.shuffleId,
      mapIndex,
      0,
      serverId,
      reduceIds.toArray,
      byteSizes.toArray,
      mapperDone = true))
    metricsReporter.incBytesWritten(totalBytes)
    metricsReporter.incRecordsWritten(totalRecords)
    finished = true
  }

  override def stop(success: Boolean): Option[MapStatus] = {
    if (success && finished) {
      Some(MapStatus(serverId, new Array[Long](numPartitions), mapIndex))
    } else {
      None
    }
  }

  override def getPartitionLengths(): Array[Long] = new Array[Long](numPartitions)
}

private[shims] final class RapidsPipelinedCpuFallbackReader[K, C](
    handle: RapidsPipelinedCpuFallbackHandle[K, _, C],
    jobEpoch: Int,
    startPartition: Int,
    endPartition: Int,
    localBlockManagerId: BlockManagerId,
    coordinatorRef: RpcEndpointRef,
    context: TaskContext,
    readMetrics: ShuffleReadMetricsReporter)
  extends ShuffleReader[K, C] {

  override def read(): Iterator[Product2[K, C]] = {
    val dep = handle.dependency
    val serInstance = dep.serializer.newInstance()
    val cursors = new Array[Int](endPartition - startPartition)
    var allDone = false

    val byteArraysIter = new Iterator[Array[Byte]] {
      private val ready = new java.util.ArrayDeque[Array[Byte]]()

      private def refill(): Unit = {
        while (ready.isEmpty && !allDone) {
          val waitStart = System.currentTimeMillis()
          val reply = coordinatorRef.askSync[PollUcxReduceReply](
            PollUcxReduceChunks(handle.shuffleId, jobEpoch, startPartition, endPartition, cursors))
          readMetrics.incFetchWaitTime(math.max(0L, System.currentTimeMillis() - waitStart))
          System.arraycopy(reply.updatedCursors, 0, cursors, 0, cursors.length)
          allDone = reply.allMappersDone
          val remoteByExec = mutable.LinkedHashMap.empty[String, ArrayBuffer[PublishedUcxChunk]]
          reply.chunks.foreach { c =>
            if (c.serverId.executorId == localBlockManagerId.executorId) {
              val bytes = RapidsCpuFallbackBlockStore.get(
                ShuffleBlockId(handle.shuffleId, c.syntheticMapId, c.reduceId),
                evict = reply.singleUse)
              if (bytes.nonEmpty) {
                readMetrics.incLocalBlocksFetched(1)
                readMetrics.incLocalBytesRead(bytes.length)
                ready.addLast(bytes)
              }
            } else {
              remoteByExec.getOrElseUpdate(
                c.serverId.executorId, new ArrayBuffer[PublishedUcxChunk]()) += c
            }
          }
          remoteByExec.foreach { case (execId, peerChunks) =>
            val synIds = peerChunks.map(_.syntheticMapId).toArray
            val rIds = peerChunks.map(_.reduceId).toArray
            val payloads = coordinatorRef.askSync[Array[Array[Byte]]](
              FetchCpuPipelinedBlocks(handle.shuffleId, execId, synIds, rIds))
            payloads.foreach { bytes =>
              if (bytes != null && bytes.nonEmpty) {
                readMetrics.incRemoteBlocksFetched(1)
                readMetrics.incRemoteBytesRead(bytes.length)
                ready.addLast(bytes)
              }
            }
            if (reply.singleUse) {
              coordinatorRef.send(
                EvictConsumedUcxBlocks(handle.shuffleId, execId, synIds, rIds))
            }
          }
        }
      }

      override def hasNext: Boolean = {
        if (ready.isEmpty && !allDone) {
          refill()
        }
        !ready.isEmpty
      }

      override def next(): Array[Byte] = {
        if (!hasNext) {
          throw new NoSuchElementException("End of CPU fallback pipelined stream")
        }
        ready.removeFirst()
      }
    }

    val recordIter = byteArraysIter.flatMap { bytes =>
      serInstance.deserializeStream(new ByteArrayInputStream(bytes)).asKeyValueIterator
    }
    val metricIter = CompletionIterator[(Any, Any), Iterator[(Any, Any)]](
      recordIter.map { r =>
        readMetrics.incRecordsRead(1)
        r
      },
      context.taskMetrics().mergeShuffleReadMetrics())
    val interruptibleIter = new InterruptibleIterator[(Any, Any)](context, metricIter)

    val resultIter: Iterator[Product2[K, C]] = if (dep.keyOrdering.isDefined) {
      val sorter: ExternalSorter[K, _, C] = if (dep.aggregator.isDefined) {
        if (dep.mapSideCombine) {
          new ExternalSorter[K, C, C](
            context,
            Option(new Aggregator[K, C, C](
              identity, dep.aggregator.get.mergeCombiners, dep.aggregator.get.mergeCombiners)),
            ordering = Some(dep.keyOrdering.get),
            serializer = dep.serializer)
        } else {
          new ExternalSorter[K, Nothing, C](
            context,
            dep.aggregator.asInstanceOf[Option[Aggregator[K, Nothing, C]]],
            ordering = Some(dep.keyOrdering.get),
            serializer = dep.serializer)
        }
      } else {
        new ExternalSorter[K, C, C](
          context, ordering = Some(dep.keyOrdering.get), serializer = dep.serializer)
      }
      sorter.insertAllAndUpdateMetrics(interruptibleIter.asInstanceOf[Iterator[(K, Nothing)]])
    } else if (dep.aggregator.isDefined) {
      if (dep.mapSideCombine) {
        dep.aggregator.get.combineCombinersByKey(
          interruptibleIter.asInstanceOf[Iterator[(K, C)]], context)
      } else {
        dep.aggregator.get.combineValuesByKey(
          interruptibleIter.asInstanceOf[Iterator[(K, Nothing)]], context)
      }
    } else {
      interruptibleIter.asInstanceOf[Iterator[(K, C)]]
    }

    resultIter match {
      case _: InterruptibleIterator[Product2[K, C]] => resultIter
      case _ => new InterruptibleIterator[Product2[K, C]](context, resultIter)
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
  private lazy val env = SparkEnv.get
  private val inProcess = RapidsShuffleInternalManagerBase.inProcess(conf)
  private val registeredExecutor = new AtomicBoolean(false)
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

  private def localCleanupShuffle(sid: Int): Unit = {
    evictMetaCacheForShuffle(sid)
    RapidsUcxOutputQueueManager.unregisterShuffle(sid)
    RapidsCpuFallbackBlockStore.unregisterShuffle(sid)
  }

  private def ensureExecutorRegistered(): Unit = {
    if (!isDriver && !registeredExecutor.get()) {
      synchronized {
        if (!registeredExecutor.get()) {
          val bmId = env.blockManager.blockManagerId
          val bridge = if (inProcess) None else Some(rapidsBridge.getOrElse {
            val created = RapidsUcxTransportBridge.create(rapidsConf)
            execUcxPort = created.startListener(bmId.host)
            rapidsBridge = Some(created)
            created
          })
          val cleanupRef = execCleanupRef.getOrElse {
            val cleanupEp = new RapidsUcxExecutorCleanupEndpoint(
              env.rpcEnv,
              sid => localCleanupShuffle(sid),
              sbid => RapidsCpuFallbackBlockStore.removeBlock(sbid),
              peer => bridge.foreach(_.connectPeer(peer)))
            val ref = env.rpcEnv.setupEndpoint(
              s"RapidsRapidsUcxExec-${env.executorId}-${System.nanoTime()}", cleanupEp)
            execCleanupRef = Some(ref)
            ref
          }
          val reply = rawDriverCoordinatorRef.askSync[RegisterRapidsUcxExecutorReply](
            RegisterRapidsUcxExecutor(env.executorId, bmId.host, execUcxPort, cleanupRef,
              GpuDeviceManager.getMemorySize, new RapidsConf(env.conf).multiThreadReadMemoryLimit))
          bridge.foreach(_.setLocalPeerIndex(reply.assignedPeerIndex))
          reply.existingPeers.foreach { peer =>
            if (peer.executorId != env.executorId) {
              bridge.foreach(_.connectPeer(peer))
            }
          }
          registeredExecutor.set(true)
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
      val capturedEnv = SparkEnv.get
      val t = new Thread("rapids-rapids-ucx-exec-register") {
        override def run(): Unit = {
          if (capturedEnv != null && SparkEnv.get == null) {
            SparkEnv.set(capturedEnv)
          }
          var attempts = 0
          while (!registeredExecutor.get() && attempts < 600) {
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
      dependency: ShuffleDependency[K, V, C]): ShuffleHandle = {
    val pipeDep = dependency match {
      case p: PipelinedShuffleDependency[K, V, C] => p
      case other =>
        throw new IllegalArgumentException(
          s"RapidsPipelinedShuffleManager requires PipelinedShuffleDependency, got $other")
    }
    val numMaps = dependency.rdd.partitions.length
    val numParts = dependency.partitioner.numPartitions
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
    pipeDep match {
      case gpuDep: GpuPipelinedShuffleDependency[K, V, C] =>
        val pureProducer =
          numMaps > 64 && numParts >= 16 &&
            !stageReadsPipelined(dependency.rdd)
        new RapidsPipelinedUcxHandle[K, V, C](shuffleId, numMaps, gpuDep, pureProducer)
      case cpuDep =>
        new RapidsPipelinedCpuFallbackHandle[K, V, C](shuffleId, numMaps, cpuDep)
    }
  }

  override def getWriter[K, V](
      handle: ShuffleHandle,
      mapId: Long,
      context: TaskContext,
      metrics: ShuffleWriteMetricsReporter): ShuffleWriter[K, V] = {
    lazy val cRef = coordinatorRef
    if (!isDriver) ensureExecutorRegistered()
    val bmId = env.blockManager.blockManagerId
    val mapIndex = context.partitionId()
    handle match {
      case ucxHandle: RapidsPipelinedUcxHandle[K, V, _] =>
        val dep = ucxHandle.dependency
        val isSingleUse = dep.readerRouteMultiplicity <= 1 && dep.replayReaderRouteCount == 0
        new RapidsUcxShuffleWriter[K, V](
          ucxHandle.shuffleId,
          dep.partitioner.numPartitions,
          mapIndex,
          isSingleUse,
          ucxHandle.isPureProducer,
          dep.streamingStageGroup.fold(Long.MaxValue)(_.hostBytesPerExchange),
          context,
          metrics,
          bmId,
          () => {
            if (isDriver && inProcess) {
              driverCoordinatorEndpoint.get.mapperFinished(handle.shuffleId, mapIndex)
            } else {
              cRef.askSync[Boolean](RapidsMapperFinished(handle.shuffleId, mapIndex))
            }
          },
          if (inProcess) Some(dep.sparkTypes) else None,
          dep.metrics)
      case cpuHandle: RapidsPipelinedCpuFallbackHandle[K, V, _] =>
        new RapidsPipelinedCpuFallbackWriter(
          cpuHandle,
          mapIndex,
          context,
          metrics,
          bmId,
          cRef)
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
    lazy val cRef = coordinatorRef
    if (!isDriver) ensureExecutorRegistered()
    val epochStr = context.getLocalProperty(RapidsUcxBlockId.RUN_EPOCH_PROP)
    val jobEpoch = if (epochStr != null) epochStr.toInt else -1
    handle match {
      case ucxHandle: RapidsPipelinedUcxHandle[K, _, C] =>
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
          timeoutMs)
      case cpuHandle: RapidsPipelinedCpuFallbackHandle[K, _, C] =>
        new RapidsPipelinedCpuFallbackReader[K, C](
          cpuHandle,
          jobEpoch,
          startPartition,
          endPartition,
          env.blockManager.blockManagerId,
          cRef,
          context,
          metrics)
      case other =>
        throw new IllegalArgumentException(s"Unsupported shuffle handle: $other")
    }
  }

  override def startRun(epoch: Int): Unit = {
    driverCoordinatorEndpoint
  }

  override def endRun(epoch: Int): Unit = {
    driverCoordinatorEndpoint.foreach { ep =>
      ep.endJobEpoch(epoch, sid => localCleanupShuffle(sid))
    }
  }

  override def holdsShuffle(shuffleId: Int): Boolean = {
    driverCoordinatorEndpoint.exists(_.hasShuffle(shuffleId))
  }

  override def unregisterShuffle(shuffleId: Int): Boolean = {
    evictMetaCacheForShuffle(shuffleId)
    val gpuRemoved = RapidsUcxOutputQueueManager.unregisterShuffle(shuffleId)
    val cpuRemoved = RapidsCpuFallbackBlockStore.unregisterShuffle(shuffleId)
    val driverRemoved = driverCoordinatorEndpoint.exists { ep =>
      ep.unregisterAndBroadcast(shuffleId, sid => localCleanupShuffle(sid))
    }
    gpuRemoved || cpuRemoved || driverRemoved
  }

  override def stop(): Unit = synchronized {
    shuffleMetaCache.clear()
    RapidsUcxOutputQueueManager.clearAll()
    RapidsCpuFallbackBlockStore.clearAll()
    execCleanupRef.foreach { ref =>
      try {
        env.rpcEnv.stop(ref)
      } catch {
        case NonFatal(_) =>
      }
    }
    execCleanupRef = None
    rapidsBridge.foreach(_.close())
    rapidsBridge = None
  }

  private[shims] def updateDriverReplayLeases(shuffleId: Int, replayLeases: Int): Unit = {
    driverCoordinatorEndpoint.foreach(_.updateReplayLeases(shuffleId, replayLeases))
  }

  private[shims] def activeDriverConsumerTaskDemand: Int = {
    driverCoordinatorEndpoint.map(_.activeConsumerTaskDemand).getOrElse(0)
  }
}

object RapidsPipelinedShuffleInternalManager {
  def streamingStageGroupCapacity: Option[(Long, Long)] = {
    Option(SparkEnv.get).map(_.pipelinedShuffleManager).collect {
      case mgr: RapidsPipelinedShuffleManagerBase => mgr.getRealImpl
    }.collect {
      case internal: RapidsPipelinedShuffleInternalManager => internal
    }.flatMap(_.driverCoordinatorEndpoint).flatMap(_.streamingStageGroupCapacity)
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
}
