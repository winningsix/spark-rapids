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

package com.nvidia.spark.rapids.shuffle.ucx

import java.net.InetSocketAddress
import java.nio.{ByteBuffer, ByteOrder}
import java.util.ArrayDeque
import java.util.concurrent.{ConcurrentHashMap, ConcurrentLinkedQueue, CountDownLatch, Executors, ExecutorService, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong}

import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import ai.rapids.cudf.{Cuda, CudaMemoryBuffer, DeviceMemoryBuffer, HostMemoryBuffer, PinnedMemoryPool}
import com.nvidia.spark.rapids.{GpuDeviceManager, RapidsConf, ThreadFactoryBuilder}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shuffle._
import org.openucx.jucx.{UcxCallback, UcxUtils}
import org.openucx.jucx.ucp._
import org.openucx.jucx.ucs.UcsConstants

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.RapidsUcxPeerInfo

/**
 * Tag-matched streaming exchange. A peer sends metadata first and waits for one NEXT
 * per posted data slice. Both directions use disjoint slots in a single long-lived
 * CUDA IPC allocation (host staging for SRD). Only the progress thread operates the
 * slot windows. Prep threads fence copies before returning slots or posting sends.
 */
class RapidsUcxStreamingCommunicator(rapidsConf: RapidsConf)
  extends RapidsUcxTransportBridge with Logging {

  import RapidsUcxStreamingCommunicator._

  private val useWakeup: Boolean = rapidsConf.shuffleUcxUseWakeup

  private val context: UcpContext = {
    val params = new UcpParams()
      .requestTagFeature()
      .requestAmFeature()
    if (useWakeup) params.requestWakeupFeature()
    new UcpContext(params)
  }

  // CUDA IPC/copy can advertise CUDA support even when the SRD lane only accepts host data.
  private val tlsEnv = sys.env.getOrElse("UCX_TLS", "")
  private val pinnedTransport = RapidsStreamingChunkController.usePinnedStaging(tlsEnv)
  private val strictSrdStaging =
    !tlsEnv.startsWith("^") && tlsEnv.split(",").exists(_.trim == "srd")
  private val usePeerErrorMode = {
    val parts = tlsEnv.split(",").map(_.trim).filter(_.nonEmpty)
    parts.isEmpty || tlsEnv.startsWith("^") ||
      parts.exists(t => t == "srd" || t == "ib" || t == "rc" || t == "dc" || t.contains("mlx"))
  }
  private val cudaMemSupported = UcsConstants.MEMORY_TYPE.isMemTypeSupported(
    context.getMemoryTypesMask, UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)
  private val canUseCudaIpc = !strictSrdStaging && !tlsEnv.startsWith("^") &&
    tlsEnv.split(",").exists(_.trim == "cuda_ipc") && cudaMemSupported
  private val hasCudaTransport = !pinnedTransport && cudaMemSupported

  private val hostReqParams =
    new UcpRequestParams().setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_HOST)
  private val cudaReqParams =
    new UcpRequestParams().setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)

  @volatile private var running = true
  @volatile private var localPeerIndex: Int = 0
  @volatile private var listenerHost: String = _
  @volatile private var sawRemoteHostPeer: Boolean = false
  private val streamCounter = new AtomicLong(1L)
  private val activeStreams = new AtomicInteger(0)
  // A single packed table may exceed the slab size. Limit ordinary sends by both
  // slots and bytes; never park a UCX progress thread waiting for another send.
  private final class ShuffleSendCredits {
    val controller = new RapidsStreamingChunkController(
      maxPeerInFlightBytes = 1024L << 20,
      maxTotalInFlightBytes = 2048L << 20,
      maxPeerInFlightChunks = 16,
      maxInFlightChunks = 64,
      maxInFlightMetaBytes = 64L << 20)
    val waiting = new ArrayDeque[RapidsUcxServerStream]()
  }
  private val sendCreditsByShuffle = new ConcurrentHashMap[Int, ShuffleSendCredits]()
  private def creditsForShuffle(shuffleId: Int): ShuffleSendCredits =
    sendCreditsByShuffle.computeIfAbsent(shuffleId, _ => new ShuffleSendCredits())
  private val registeredUcpMem = new ConcurrentLinkedQueue[UcpMemory]()
  private val createdStreams = new ConcurrentLinkedQueue[Cuda.Stream]()
  private var boundPort: Int = -1
  private var extraBoundPorts: Array[Int] = Array.emptyIntArray

  private def makeGpuThreadPool(namePrefix: String, numThreads: Int): ExecutorService = {
    val baseFactory = new ThreadFactoryBuilder()
      .setNameFormat(s"$namePrefix-%d")
      .setDaemon(true)
      .build
    val factory = if (GpuDeviceManager.getDeviceId().isDefined) {
      GpuDeviceManager.wrapThreadFactory(
        baseFactory,
        null,
        () => RmmSpark.removeAllCurrentThreadAssociation())
    } else {
      baseFactory
    }
    Executors.newFixedThreadPool(numThreads, factory)
  }

  private val sliceBytes = RapidsStreamingChunkController.SRD_SLICE_BYTES
  private val poolBytes =
    if (Cuda.memGetInfo().total < (16L << 30)) 64L << 20
    else if (Cuda.memGetInfo().total >= (80L << 30)) 1024L << 20
    else 512L << 20
  private val totalSlots = (poolBytes / sliceBytes).toInt
  private val numLanes: Int = {
    val defaultLanes = if (pinnedTransport && !strictSrdStaging) 4 else 1
    val desired = rapidsConf.shuffleUcxStreamingNumLanes.getOrElse(defaultLanes)
    math.max(1, math.min(desired, math.max(1, totalSlots / 2)))
  }
  private val slotsPerLane: Int = math.max(1, totalSlots / numLanes)
  private val peerLaneCounts = new ConcurrentHashMap[Int, Integer]()

  private val progressExecutor = makeGpuThreadPool("rapids-ucx-communicator", numLanes)
  private val sendPrepExecutor =
    makeGpuThreadPool("rapids-ucx-send-prep", math.max(6, numLanes * 2))
  private val recvPrepExecutor =
    makeGpuThreadPool("rapids-ucx-recv-prep", math.max(6, numLanes * 2))

  private var pinnedRegion: HostMemoryBuffer = _
  private var cudaRegion: CudaMemoryBuffer = _
  private def isLoopbackHost(h: String): Boolean =
    h == "127.0.0.1" || h == "localhost" || h == "0.0.0.0"
  private def isSameHostPeer(peerHost: String): Boolean =
    listenerHost == null || peerHost == listenerHost ||
      (isLoopbackHost(peerHost) && isLoopbackHost(listenerHost))
  private def useCudaSlices: Boolean =
    hasCudaTransport || (canUseCudaIpc && !sawRemoteHostPeer)
  private def regionAddressFor(useCuda: Boolean): Long =
    if (useCuda) cudaRegion.getAddress else pinnedRegion.getAddress
  private def dataParamsFor(useCuda: Boolean): UcpRequestParams =
    if (useCuda) cudaReqParams else hostReqParams
  private val dmaStream = ThreadLocal.withInitial[Cuda.Stream](() => {
    val stream = new Cuda.Stream(true)
    createdStreams.add(stream)
    stream
  })

  // Wait only on the prep thread. The worker continues driving UCX while DMA runs.
  private def copyAndFence(copy: Cuda.Stream => Unit): Unit = {
    val stream = dmaStream.get()
    withResource(new Cuda.Event()) { done =>
      try {
        copy(stream)
      } finally {
        done.record(stream)
        done.sync()
      }
    }
  }

  private def ensurePinnedRegion(): Unit = synchronized {
    if (pinnedRegion == null) {
      pinnedRegion = Option(PinnedMemoryPool.tryAllocate(2L * poolBytes)).getOrElse {
        if (strictSrdStaging) throw new IllegalStateException("Insufficient pinned SRD staging")
        HostMemoryBuffer.allocate(2L * poolBytes, false)
      }
      val params = new UcpMemMapParams()
        .setAddress(pinnedRegion.getAddress)
        .setLength(pinnedRegion.getLength)
        .setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_HOST)
      try {
        registeredUcpMem.add(context.memoryMap(params))
      } catch {
        case NonFatal(e) => logWarning("Using host staging without UCX pre-registration", e)
      }
    }
  }

  // Called once under synchronized startListener before any lane opens a listener.
  private def initializeRegion(): Unit = synchronized {
    if ((hasCudaTransport || canUseCudaIpc) && cudaRegion == null) {
      cudaRegion = CudaMemoryBuffer.allocate(2L * poolBytes)
      val params = new UcpMemMapParams()
        .setAddress(cudaRegion.getAddress)
        .setLength(cudaRegion.getLength)
        .setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)
      try {
        registeredUcpMem.add(context.memoryMap(params))
      } catch {
        case NonFatal(e) => logWarning("Using CUDA IPC without UCX pre-registration", e)
      }
    }
    if (!hasCudaTransport && !canUseCudaIpc) {
      ensurePinnedRegion()
    }
    logInfo(s"UCX staging: CUDA=${hasCudaTransport || canUseCudaIpc}, lanes=$numLanes, " +
      s"$slotsPerLane x $sliceBytes bytes per lane/direction")
  }

  private final class ShuffleFetchGate(val maxInFlight: Int) {
    private var inFlight: Int = 0
    private val waiters = new ArrayDeque[RapidsUcxClientStream]()

    def tryAcquireOrEnqueueOnWorker(stream: RapidsUcxClientStream): Boolean = {
      if (inFlight < maxInFlight) {
        inFlight += 1
        true
      } else {
        waiters.addLast(stream)
        false
      }
    }

    def releaseOnWorker(): Unit = {
      inFlight = math.max(0, inFlight - 1)
      var resumed = false
      while (!resumed && !waiters.isEmpty) {
        val next = waiters.removeFirst()
        if (next.onShuffleGateWokenOnWorker()) {
          resumed = true
        }
      }
    }
  }

  private val endpointErrorHandler = new UcpEndpointErrorHandler {
    override def onError(ep: UcpEndpoint, errorCode: Int, errorString: String): Unit = {
      if (running) {
        logWarning(s"Rapids UCX endpoint error ($errorCode): $errorString on $ep")
      }
    }
  }

  private final class UcxLane(val laneIndex: Int, val slotBase: Int, val laneSlots: Int) {
    val worker: UcpWorker = {
      val wp = new UcpWorkerParams()
      if (useWakeup) {
        wp.requestWakeupTagSend()
          .requestWakeupTagRecv()
          .requestWakeupTX()
          .requestWakeupRX()
      }
      context.newWorker(wp)
    }
    val sendWindow = new RapidsStreamingChunkController.StagingWindow(laneSlots)
    val recvWindow = new RapidsStreamingChunkController.StagingWindow(laneSlots)
    val workQueue = new ConcurrentLinkedQueue[Runnable]()
    val outboundEndpoints = new ConcurrentHashMap[Int, UcpEndpoint]()
    val acceptedEndpoints = ConcurrentHashMap.newKeySet[UcpEndpoint]()
    val serverStreams = new ConcurrentHashMap[Long, RapidsUcxServerStream]()
    val shuffleFetchGates = new ConcurrentHashMap[Int, ShuffleFetchGate]()
    @volatile var progressThreadRef: Thread = _
    var listener: UcpListener = _
    @volatile var laneBoundPort: Int = -1

    def gateForShuffle(shuffleId: Int): ShuffleFetchGate = {
      val perLaneMax = math.max(8, (MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE + numLanes - 1) / numLanes)
      shuffleFetchGates.computeIfAbsent(shuffleId, _ => new ShuffleFetchGate(perLaneMax))
    }

    def signalProgress(): Unit = {
      if (useWakeup) {
        try {
          worker.signal()
        } catch {
          case NonFatal(_) =>
        }
      } else {
        val t = progressThreadRef
        if (t != null) java.util.concurrent.locks.LockSupport.unpark(t)
      }
    }

    def enqueueWork(r: Runnable): Unit = {
      if (running) {
        workQueue.offer(r)
        signalProgress()
      }
    }

    def registerAmHandlers(): Unit = {
      worker.setAmRecvHandler(
        AM_STREAM_OPEN,
        (headerAddr: Long, headerSize: Long, amData: UcpAmData, replyEp: UcpEndpoint) => {
          try {
            if (headerSize == 8L && amData.isDataValid && amData.getLength >= 20L) {
              val streamToken = UcxUtils.getByteBufferView(headerAddr, 8).getLong()
              val payload = UcxUtils.getByteBufferView(amData.getDataAddress, 20)
                .order(ByteOrder.LITTLE_ENDIAN)
              val shuffleId = payload.getInt()
              val numPartitions = payload.getInt()
              val reduceId = payload.getInt()
              val consumerPeerIdx = payload.getInt()
              val singleUseFlag = payload.getInt()
              val ep = if (replyEp != null) replyEp else outboundEndpoints.get(consumerPeerIdx)
              if (ep != null) {
                val srv = new RapidsUcxServerStream(
                  this,
                  ep,
                  shuffleId,
                  numPartitions,
                  reduceId,
                  singleUseFlag != 0,
                  consumerPeerIdx,
                  streamToken)
                serverStreams.put(streamToken, srv)
                srv.start()
              } else {
                logError("RapidsUcxStreamingCommunicator missing reply endpoint " +
                  s"for peer=$consumerPeerIdx on lane=$laneIndex")
              }
            }
          } catch {
            case NonFatal(e) =>
              logError("Error in Rapids AM_STREAM_OPEN handler", e)
          }
          UcsConstants.STATUS.UCS_OK
        },
        UcpConstants.UCP_AM_FLAG_WHOLE_MSG)

      worker.setAmRecvHandler(
        AM_BATCH_NEXT,
        (headerAddr: Long, headerSize: Long, _: UcpAmData, _: UcpEndpoint) => {
          try {
            if (headerSize == 8L) {
              val streamToken = UcxUtils.getByteBufferView(headerAddr, 8).getLong()
              val srv = serverStreams.get(streamToken)
              if (srv != null) srv.onClientRequestNextOnWorker()
            } else if (headerSize == 16L) {
              val streamToken = UcxUtils.getByteBufferView(headerAddr, 8).getLong()
              val srv = serverStreams.get(streamToken)
              if (srv != null) srv.cancelStagedStream()
            }
          } catch {
            case NonFatal(e) =>
              logError("Error in Rapids AM_BATCH_NEXT handler", e)
          }
          UcsConstants.STATUS.UCS_OK
        },
        UcpConstants.UCP_AM_FLAG_WHOLE_MSG)
    }

    def runProgressLoop(): Unit = {
      progressThreadRef = Thread.currentThread()
      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
      while (running) {
        try {
          var item = workQueue.poll()
          while (item != null && running) {
            item.run()
            worker.progress()
            item = workQueue.poll()
          }
          var progressed = worker.progress()
          while (progressed > 0 && running) {
            progressed = worker.progress()
          }
          if (running && workQueue.isEmpty) {
            if (activeStreams.get() > 0) {
              Thread.`yield`()
            } else if (useWakeup) {
              worker.waitForEvents()
            } else {
              java.util.concurrent.locks.LockSupport.parkNanos(200000L)
            }
          }
        } catch {
          case NonFatal(e) =>
            if (running) {
              logWarning(s"Exception in UCX lane $laneIndex progress loop", e)
            }
        }
      }
      shutdownLaneOnWorker()
    }

    private def shutdownLaneOnWorker(): Unit = {
      serverStreams.values().forEach(_.cancelStagedStream())
      serverStreams.clear()
      shuffleFetchGates.clear()
      try {
        worker.removeAmRecvHandler(AM_STREAM_OPEN)
      } catch {
        case NonFatal(_) =>
      }
      try {
        worker.removeAmRecvHandler(AM_BATCH_NEXT)
      } catch {
        case NonFatal(_) =>
      }
      if (listener != null) {
        try {
          listener.close()
        } catch {
          case NonFatal(_) =>
        }
        listener = null
      }
      outboundEndpoints.values().forEach { ep =>
        try {
          ep.closeNonBlockingForce()
        } catch {
          case NonFatal(_) =>
        }
      }
      outboundEndpoints.clear()
      acceptedEndpoints.forEach { ep =>
        try {
          ep.closeNonBlockingForce()
        } catch {
          case NonFatal(_) =>
        }
      }
      acceptedEndpoints.clear()
      try {
        worker.progress()
      } catch {
        case NonFatal(_) =>
      }
      try {
        worker.close()
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  private val lanes: Array[UcxLane] = Array.tabulate(numLanes) { idx =>
    val l = new UcxLane(idx, idx * slotsPerLane, slotsPerLane)
    l.enqueueWork(() => l.registerAmHandlers())
    progressExecutor.execute(() => l.runProgressLoop())
    l
  }

  override def extraListenerPorts: Array[Int] = synchronized { extraBoundPorts }

  override def startListener(bindHost: String): Int = synchronized {
    if (boundPort > 0) {
      boundPort
    } else {
      initializeRegion()
      val resolvedHost = if (bindHost == null || bindHost.isEmpty) "0.0.0.0" else bindHost
      listenerHost = resolvedHost
      val latch = new CountDownLatch(lanes.length)
      @volatile var err: Throwable = null
      lanes.foreach { lane =>
        lane.enqueueWork(() => {
          try {
            val lp = new UcpListenerParams()
              .setSockAddr(new InetSocketAddress(resolvedHost, 0))
              .setConnectionHandler((connReq: UcpConnectionRequest) => {
                val epParams = new UcpEndpointParams().setConnectionRequest(connReq)
                if (usePeerErrorMode) {
                  epParams.setPeerErrorHandlingMode().setErrorHandler(endpointErrorHandler)
                }
                val ep = lane.worker.newEndpoint(epParams)
                lane.acceptedEndpoints.add(ep)
              })
            lane.listener = lane.worker.newListener(lp)
            lane.laneBoundPort = lane.listener.getAddress.getPort
          } catch {
            case t: Throwable => err = t
          } finally {
            latch.countDown()
          }
        })
      }
      latch.await(30, TimeUnit.SECONDS)
      if (err != null) {
        throw new IllegalStateException(
          "Failed starting RapidsUcxStreamingCommunicator listener", err)
      }
      boundPort = lanes(0).laneBoundPort
      extraBoundPorts = if (lanes.length > 1) {
        lanes.drop(1).map(_.laneBoundPort)
      } else {
        Array.emptyIntArray
      }
      logInfo(s"RapidsUcxStreamingCommunicator listening on $resolvedHost:$boundPort " +
        s"(extraPorts=${extraBoundPorts.mkString(",")}, hasCudaTransport=$hasCudaTransport)")
      boundPort
    }
  }

  override def setLocalPeerIndex(peerIndex: Int): Unit = {
    localPeerIndex = peerIndex
  }

  override def connectPeer(peer: RapidsUcxPeerInfo): Unit = {
    if (!isSameHostPeer(peer.host)) {
      sawRemoteHostPeer = true
    }
    val ports = peer.allUcxPorts
    if (ports.nonEmpty && !lanes(0).outboundEndpoints.containsKey(peer.peerIndex)) {
      val connectCount = math.min(lanes.length, ports.length)
      val latch = new CountDownLatch(connectCount)
      var lIdx = 0
      while (lIdx < connectCount) {
        val lane = lanes(lIdx)
        val targetPort = ports(lIdx)
        lane.enqueueWork(() => {
          try {
            lane.outboundEndpoints.computeIfAbsent(peer.peerIndex, _ => {
              val epParams = new UcpEndpointParams()
                .setSocketAddress(new InetSocketAddress(peer.host, targetPort))
              if (usePeerErrorMode) {
                epParams.setPeerErrorHandlingMode().setErrorHandler(endpointErrorHandler)
              }
              lane.worker.newEndpoint(epParams)
            })
          } catch {
            case NonFatal(e) =>
              logWarning(s"RapidsUcxStreamingCommunicator lane=${lane.laneIndex} " +
                s"failed connecting to peer $peer:$targetPort", e)
          } finally {
            latch.countDown()
          }
        })
        lIdx += 1
      }
      latch.await(15, TimeUnit.SECONDS)
      var okLanes = 0
      while (okLanes < connectCount &&
          lanes(okLanes).outboundEndpoints.containsKey(peer.peerIndex)) {
        okLanes += 1
      }
      if (okLanes > 0) {
        peerLaneCounts.put(peer.peerIndex, Integer.valueOf(okLanes))
      }
    }
  }

  override def openRemoteSource(
      peer: RapidsUcxPeerInfo,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      exchangeQueue: RapidsUcxExchangeQueue): RapidsExchangeSourceHandle = {
    connectPeer(peer)
    val peerLanes = Option(peerLaneCounts.get(peer.peerIndex)).map(_.intValue()).getOrElse(1)
    val laneIdx = ((shuffleId * 31 + reduceId) & 0x7FFFFFFF) % math.max(1, peerLanes)
    val lane = lanes(laneIdx)
    val myIdx = localPeerIndex & 0x3FF
    val seqId = streamCounter.getAndIncrement() & 0xFFFFFFFL
    val streamToken = (myIdx.toLong << 28) | seqId
    val src = new RapidsUcxClientStream(
      lane,
      peer,
      shuffleId,
      numPartitions,
      reduceId,
      singleUse,
      streamToken,
      exchangeQueue)
    src.start()
    src
  }

  override def cleanupShuffle(shuffleId: Int): Unit = {
    val sc = sendCreditsByShuffle.remove(shuffleId)
    if (sc != null) {
      sc.synchronized {
        while (!sc.waiting.isEmpty) {
          val s = sc.waiting.removeFirst()
          s.cancelStagedStream()
        }
      }
      sc.controller.close()
    }
    lanes.foreach(_.shuffleFetchGates.remove(shuffleId))
  }

  private def allocateDeviceBufferOrNone(bytes: Long): Option[DeviceMemoryBuffer] = {
    // Allocate on `Cuda.DEFAULT_STREAM` (`0L`) so `DeviceBufferCleaner` frees stream-ordered on
    // whichever task thread's Per-Thread Default Stream (`PTDS`) consumes and closes the buffer.
    // Note: `DeviceMemoryBuffer.allocate` throws `java.lang.OutOfMemoryError` (not `NonFatal`)
    // when RMM is temporarily full on a non-task prep thread; fall back to pageable host RAM so
    // consumer Spark task threads materialize under `RmmRapidsRetryIterator.withRetryNoSplit`.
    try {
      Some(DeviceMemoryBuffer.allocate(bytes))
    } catch {
      case _: OutOfMemoryError | NonFatal(_) =>
        try {
          Cuda.deviceSynchronize()
          Some(DeviceMemoryBuffer.allocate(bytes))
        } catch {
          case _: OutOfMemoryError | NonFatal(_) =>
            None
        }
    }
  }

  /**
   * Server-side super-packet push stream on the producer executor.
   */
  private final class RapidsUcxServerStream(
      lane: UcxLane,
      endpoint: UcpEndpoint,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      peerId: Int,
      streamToken: Long) extends RapidsBatchCallback {

    private val closed = new AtomicBoolean(false)
    @volatile private var cursor: Int = 0
    @volatile private var wireSeq: Int = 0
    private var sendInFlightOnWorker: Boolean = false
    private var clientRequestedNextOnWorker: Boolean = false
    private val shuffleCredits = creditsForShuffle(shuffleId)
    private var pending: RapidsPacketBatch = _
    private var credit: shuffleCredits.controller.CreditLease = _
    private def enqueueWork(r: Runnable): Unit = lane.enqueueWork(r)
    private def sendWindow = lane.sendWindow

    def start(): Unit = {
      activeStreams.incrementAndGet()
      sendInFlightOnWorker = true
      requestNextFromQueue()
    }

    // Each posted receive sends one NEXT credit. Sending metadata first
    // avoids tying up every send slot behind peers that have no receive credits.
    private var nextSlice: () => Unit = _
    private var stagedBatch: RapidsPacketBatch = _

    def onClientRequestNextOnWorker(): Unit = {
      if (!closed.get() && running && nextSlice != null) {
        val start = nextSlice
        nextSlice = null
        start()
      } else if (!closed.get() && running) {
        clientRequestedNextOnWorker = true
        maybeDispatchNextOnWorker()
      }
    }

    private def onCurrentSendCompletedOnWorker(isEnd: Boolean): Unit = {
      releaseCredit()
      sendInFlightOnWorker = false
      if (isEnd || closed.get() || !running) {
        finishStream()
      } else {
        maybeDispatchNextOnWorker()
      }
    }

    private def maybeDispatchNextOnWorker(): Unit = {
      if (!closed.get() && running && !sendInFlightOnWorker && clientRequestedNextOnWorker) {
        clientRequestedNextOnWorker = false
        sendInFlightOnWorker = true
        requestNextFromQueue()
      }
    }

    def cancelStagedStream(): Unit = finishStream()

    def discardStagedBatch(): Unit = {
      if (stagedBatch != null) {
        stagedBatch.closeAll()
        stagedBatch = null
      }
      nextSlice = null
    }

    private def finishStream(): Unit = {
      discardStagedBatch()
      lane.serverStreams.remove(streamToken)
      if (closed.compareAndSet(false, true)) {
        releaseCredit()
        activeStreams.decrementAndGet()
      }
    }

    private def requestNextFromQueue(): Unit = {
      if (!closed.get() && running) {
        val outQ = RapidsUcxOutputQueueManager.getOrCreate(shuffleId, numPartitions)
        outQ.requestBatch(reduceId, singleUse, cursor, this)
      }
    }

    private def reserve(batch: RapidsPacketBatch): Boolean = {
      val frame = batch.frame
      credit = shuffleCredits.controller.tryAcquireCredit(peerId, frame.alignedDataBytes,
        frame.wireMetaBytes).orNull
      credit != null
    }

    private def releaseCredit(): Unit = {
      val ready = new ArrayBuffer[RapidsUcxServerStream]()
      shuffleCredits.synchronized {
        if (pending != null) {
          shuffleCredits.waiting.remove(this)
          pending.closeAll()
          pending = null
        }
        if (credit != null) {
          credit.close()
          credit = null
          var remaining = shuffleCredits.waiting.size()
          while (running && remaining > 0) {
            val stream = shuffleCredits.waiting.removeFirst()
            if (stream.reserve(stream.pending)) ready += stream
            else shuffleCredits.waiting.addLast(stream)
            remaining -= 1
          }
        }
      }
      ready.foreach(_.resumeSend())
    }

    private def resumeSend(): Unit = {
      val batch = shuffleCredits.synchronized {
        val result = pending
        pending = null
        result
      }
      if (batch != null) prepareAndDispatchBatch(batch)
    }

    override def onBatch(batch: RapidsPacketBatch): Unit = {
      val acquired = shuffleCredits.synchronized {
        if (closed.get() || !running) {
          batch.closeAll()
          false
        } else if (reserve(batch)) {
          true
        } else {
          pending = batch
          shuffleCredits.waiting.addLast(this)
          false
        }
      }
      if (acquired) prepareAndDispatchBatch(batch)
    }

    private def prepareAndDispatchBatch(batch: RapidsPacketBatch): Unit = {
      cursor = batch.nextCursor
      val currentSeq = wireSeq
      wireSeq += 1
      val frame = batch.frame
      val isEnd = frame.atEnd
      val alignedTotalBytes = frame.alignedDataBytes
      val offsets = frame.alignedOffsets

      val baseFlags = if (isEnd) FLAG_AT_END else 0
      val frameLen = frame.wireMetaBytes
      val metaBuf = ByteBuffer.allocateDirect(frameLen).order(ByteOrder.LITTLE_ENDIAN)
      metaBuf.putInt(MAGIC)
      metaBuf.putInt(baseFlags)
      metaBuf.putLong(alignedTotalBytes)
      metaBuf.putInt(frame.chunks.length)
      metaBuf.put(frame.formatVersion)
      var m = 0
      while (m < frame.chunks.length) {
        val p = frame.chunks(m)
        metaBuf.putLong(offsets(m))
        metaBuf.putInt(p.dataBytes.toInt)
        metaBuf.putInt(p.metaBytes.length)
        metaBuf.putInt(p.transformRecordBytes.length)
        metaBuf.put(p.metaBytes)
        metaBuf.put(p.transformRecordBytes)
        m += 1
      }
      metaBuf.flip()

      if (alignedTotalBytes == 0L) {
        batch.closeAll()
        enqueueWork(() => sendZeroDataFrameOnWorker(metaBuf, frameLen, currentSeq, isEnd))
      } else {
        val sendCuda = useCudaSlices
        val transportFlag = if (sendCuda) FLAG_CUDA_SLICES else FLAG_PINNED_SLICES
        metaBuf.putInt(4, baseFlags | transportFlag)
        enqueueWork(() => {
          if (closed.get()) {
            batch.closeAll()
          } else {
            if (!sendCuda) ensurePinnedRegion()
            stagedBatch = batch
            val slices = RapidsStreamingChunkController.computeSliceRanges(
              alignedTotalBytes, sliceBytes)
            nextSlice = () => sendSlice(offsets, slices, currentSeq, isEnd, sendCuda)
            sendZeroDataFrameOnWorker(metaBuf, frameLen, currentSeq, isEnd, metadataOnly = true)
          }
        })
      }
    }

    private def sendSlice(
        offsets: Array[Long],
        slices: Iterator[StreamingSliceRange],
        seq: Int,
        isEnd: Boolean,
        sendCuda: Boolean): Unit = {
      val range = slices.next()
      val last = !slices.hasNext
      sendWindow.acquire { slot =>
        val batch = stagedBatch
        stagedBatch = null
        if (batch == null || closed.get()) {
          if (batch != null) batch.closeAll()
          sendWindow.release(slot)
        } else {
          val start = (lane.slotBase + slot).toLong * sliceBytes
          def abort(): Unit = {
            batch.closeAll()
            sendWindow.release(slot)
            finishStream()
          }
          sendPrepExecutor.execute(() => {
            try {
              copyAndFence { stream =>
                batch.packets.indices.foreach { i =>
                  val packet = batch.packets(i)
                  val from = math.max(offsets(i), range.offset)
                  val to = math.min(offsets(i) + packet.dataSize, range.offset + range.length)
                  if (offsets(i) >= 0 && from < to) {
                    val len = to - from
                    val src = from - offsets(i)
                    val dst = start + (from - range.offset)
                    val dev = packet.currentDevBuf
                    if (sendCuda && dev != null) {
                      cudaRegion.copyFromDeviceBufferAsync(dst, dev, src, len, stream)
                    } else if (sendCuda) {
                      cudaRegion.copyFromHostBufferAsync(
                        dst, packet.currentHostBuf, src, len, stream)
                    } else if (dev != null) {
                      withResource(dev.slice(src, len)) { db =>
                        withResource(pinnedRegion.slice(dst, len)) { hb =>
                          hb.copyFromDeviceBufferAsync(db, stream)
                        }
                      }
                    } else {
                      pinnedRegion.copyFromHostBuffer(dst, packet.currentHostBuf, src, len)
                    }
                  }
                }
              }
              enqueueWork(() => {
                if (closed.get()) {
                  abort()
                } else {
                  if (last) {
                    batch.closeAll()
                  } else {
                    stagedBatch = batch
                    nextSlice = () => sendSlice(offsets, slices, seq, isEnd, sendCuda)
                  }
                  try {
                    endpoint.sendTaggedNonBlocking(
                      regionAddressFor(sendCuda) + start, range.length,
                      makeTag(streamToken, OP_DATA, seq), new UcxCallback {
                        override def onSuccess(request: UcpRequest): Unit = {
                          sendWindow.release(slot)
                          if (last) onCurrentSendCompletedOnWorker(isEnd)
                        }
                        override def onError(status: Int, message: String): Unit = {
                          sendWindow.release(slot)
                          finishStream()
                        }
                      }, dataParamsFor(sendCuda))
                  } catch {
                    case NonFatal(e) =>
                      sendWindow.release(slot)
                      finishStream()
                      logWarning("UCX slice send failed", e)
                  }
                }
              })
            } catch {
              case e @ (_: OutOfMemoryError | NonFatal(_)) =>
                logWarning("UCX slice send copy failed", e)
                enqueueWork(() => abort())
            }
          })
        }
      }
    }

    private def sendZeroDataFrameOnWorker(
        metaBuf: ByteBuffer,
        frameLen: Int,
        currentSeq: Int,
        isEnd: Boolean,
        metadataOnly: Boolean = false): Unit = {
      if (closed.get() || !running) {
        finishStream()
      } else {
        try {
          val metaTag = makeTag(streamToken, OP_META, currentSeq)
          endpoint.sendTaggedNonBlocking(
            UcxUtils.getAddress(metaBuf),
            frameLen.toLong,
            metaTag,
            new UcxCallback {
              private val pinnedMeta = metaBuf
              override def onSuccess(request: UcpRequest): Unit = {
                if (pinnedMeta != null && !metadataOnly) {
                  onCurrentSendCompletedOnWorker(isEnd)
                }
              }
              override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                finishStream()
              }
            },
            hostReqParams)
        } catch {
          case NonFatal(_) =>
            finishStream()
        }
      }
    }

  }

  /**
   * Client-side super-packet receive state machine on the consumer executor.
   */
  private final class RapidsUcxClientStream(
      lane: UcxLane,
      peer: RapidsUcxPeerInfo,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      streamToken: Long,
      exchangeQueue: RapidsUcxExchangeQueue) extends RapidsExchangeSourceHandle {

    private def worker: UcpWorker = lane.worker
    private def recvWindow = lane.recvWindow
    private def outboundEndpoints = lane.outboundEndpoints
    private def progressThreadRef: Thread = lane.progressThreadRef
    private def enqueueWork(r: Runnable): Unit = lane.enqueueWork(r)
    private def gateForShuffle(sid: Int): ShuffleFetchGate = lane.gateForShuffle(sid)

    private val closed = new AtomicBoolean(false)
    private val resumeScheduled = new AtomicBoolean(false)
    private val endDelivered = new AtomicBoolean(false)
    private val metaRecvBuf =
      ByteBuffer.allocateDirect(MAX_META_FRAME_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val nextHdrBuf = ByteBuffer.allocateDirect(8)
    private val nextPayloadBuf = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
    private var handshakeSent: Boolean = false
    private var holdsFetchGateOnWorker: Boolean = false
    private var phase: Int = PHASE_IDLE_PAUSED
    private var wireSeq: Int = 0
    private var activeReq: UcpRequest = _
    private var pendingSpecs: Array[ChunkMetaSpec] = _
    private var pendingTotalBytes: Long = 0L
    private var pendingAtEnd: Boolean = false
    private var pendingRecvCuda: Boolean = false
    private var pendingCreditReserved: Boolean = false

    def start(): Unit = {
      activeStreams.incrementAndGet()
      enqueueWork(() => postNextMetadataIfReady())
    }

    private def releasePendingCreditIfHeldOnWorker(): Unit = {
      if (pendingCreditReserved) {
        pendingCreditReserved = false
        val bytes = pendingTotalBytes
        pendingSpecs = null
        pendingTotalBytes = 0L
        pendingAtEnd = false
        exchangeQueue.releaseReservedReceive(bytes)
      }
    }

    private def releaseFetchGateIfHeldOnWorker(): Unit = {
      if (holdsFetchGateOnWorker) {
        holdsFetchGateOnWorker = false
        gateForShuffle(shuffleId).releaseOnWorker()
      }
    }

    def onShuffleGateWokenOnWorker(): Boolean = {
      if (closed.get() || !running || phase != PHASE_WAIT_GATE || pendingSpecs == null) {
        false
      } else {
        tryStartDataReceive()
        holdsFetchGateOnWorker
      }
    }

    private def sendOpenHandshake(ep: UcpEndpoint): Boolean = {
      val hdrBuf = ByteBuffer.allocateDirect(8)
      hdrBuf.putLong(streamToken)
      hdrBuf.flip()
      val payloadBuf = ByteBuffer.allocateDirect(20).order(ByteOrder.LITTLE_ENDIAN)
      payloadBuf.putInt(shuffleId)
      payloadBuf.putInt(numPartitions)
      payloadBuf.putInt(reduceId)
      payloadBuf.putInt(localPeerIndex)
      payloadBuf.putInt(if (singleUse) 1 else 0)
      payloadBuf.flip()

      try {
        ep.sendAmNonBlocking(
          AM_STREAM_OPEN,
          UcxUtils.getAddress(hdrBuf),
          8L,
          UcxUtils.getAddress(payloadBuf),
          20L,
          UcpConstants.UCP_AM_SEND_FLAG_REPLY | UcpConstants.UCP_AM_SEND_FLAG_EAGER,
          new UcxCallback {
            private val h = hdrBuf
            private val p = payloadBuf
            override def onSuccess(request: UcpRequest): Unit = {
              if (h != null && p != null) {}
            }
            override def onError(ucsStatus: Int, errorMsg: String): Unit = {
              if (!closed.get()) {
                exchangeQueue.fail(
                  s"Rapids UCX handshake to $peer failed ($ucsStatus): $errorMsg")
                finishSource()
              }
            }
          },
          hostReqParams)
        true
      } catch {
        case NonFatal(e) =>
          exchangeQueue.fail(s"Rapids UCX handshake exception to $peer: ${e.getMessage}")
          finishSource()
          false
      }
    }

    private def sendBatchNextRequest(ep: UcpEndpoint): Boolean = {
      nextHdrBuf.clear()
      nextHdrBuf.putLong(streamToken)
      nextHdrBuf.flip()
      nextPayloadBuf.clear()
      nextPayloadBuf.putInt(wireSeq)
      nextPayloadBuf.flip()
      try {
        ep.sendAmNonBlocking(
          AM_BATCH_NEXT,
          UcxUtils.getAddress(nextHdrBuf),
          8L,
          UcxUtils.getAddress(nextPayloadBuf),
          4L,
          UcpConstants.UCP_AM_SEND_FLAG_EAGER,
          new UcxCallback {
            private val h = nextHdrBuf
            private val p = nextPayloadBuf
            override def onSuccess(request: UcpRequest): Unit = {
              if (h != null && p != null) {}
            }
            override def onError(ucsStatus: Int, errorMsg: String): Unit = {
              if (!closed.get()) {
                exchangeQueue.fail(
                  s"Rapids UCX AM_BATCH_NEXT to $peer failed ($ucsStatus): $errorMsg")
                finishSource()
              }
            }
          },
          hostReqParams)
        true
      } catch {
        case NonFatal(e) =>
          exchangeQueue.fail(s"Rapids UCX AM_BATCH_NEXT exception to $peer: ${e.getMessage}")
          finishSource()
          false
      }
    }

    private def postNextMetadataIfReady(): Unit = {
      if (closed.get() || !running) {
        finishSource()
      } else {
        val ep = outboundEndpoints.get(peer.peerIndex)
        if (ep == null) {
          exchangeQueue.fail(s"No Rapids UCX endpoint to peer $peer")
          finishSource()
        } else {
          phase = PHASE_IDLE_PAUSED
          if (exchangeQueue.acquireFetchPermit(this)) {
            phase = PHASE_RECV_META
            metaRecvBuf.clear()
            val metaTag = makeTag(streamToken, OP_META, wireSeq)
            activeReq = worker.recvTaggedNonBlocking(
              UcxUtils.getAddress(metaRecvBuf),
              MAX_META_FRAME_BYTES.toLong,
              metaTag,
              TAG_MASK_FULL,
              new UcxCallback {
                private val pinnedMeta = metaRecvBuf
                override def onSuccess(request: UcpRequest): Unit = {
                  activeReq = null
                  if (pinnedMeta != null) {
                    onMetadataReceived()
                  }
                }
                override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                  activeReq = null
                  if (!closed.get() && ucsStatus != UcsConstants.STATUS.UCS_ERR_CANCELED) {
                    exchangeQueue.fail(
                      s"Rapids UCX metadata recv from $peer failed ($ucsStatus): $errorMsg")
                  }
                  finishSource()
                }
              },
              hostReqParams)
            if (!handshakeSent) {
              handshakeSent = true
              sendOpenHandshake(ep)
            } else {
              sendBatchNextRequest(ep)
            }
          }
        }
      }
    }

    private def onMetadataReceived(): Unit = {
      if (closed.get() || !running) {
        finishSource()
      } else {
        val dup = metaRecvBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val magic = dup.getInt()
        if (magic != MAGIC) {
          exchangeQueue.fail(f"Corrupt Rapids UCX metadata magic: 0x$magic%08x")
          finishSource()
        } else {
          val flags = dup.getInt()
          val totalDataBytes = dup.getLong()
          val numChunks = dup.getInt()
          val version = dup.get()
          if (version != RapidsStreamingChunkController.FRAME_FORMAT_VERSION) {
            exchangeQueue.fail(s"Unsupported streaming frame version $version")
            finishSource()
            return
          }
          val isEnd = (flags & FLAG_AT_END) != 0
          val sliceFlag = flags & ~FLAG_AT_END
          val recvCuda = sliceFlag == FLAG_CUDA_SLICES
          val validSliceFlag = (recvCuda && cudaRegion != null) ||
            (sliceFlag == FLAG_PINNED_SLICES && !hasCudaTransport)
          if (totalDataBytes > 0 && !validSliceFlag) {
            exchangeQueue.fail("Incompatible UCX staging mode or protocol on peer")
            cancelStagedSend()
            finishSource()
            return
          }
          val specs = new Array[ChunkMetaSpec](numChunks)
          var i = 0
          while (i < numChunks) {
            val alignedOff = dup.getLong()
            val dLen = dup.getInt()
            val mLen = dup.getInt()
            val recordLen = dup.getInt()
            if (recordLen != 0) {
              exchangeQueue.fail(s"Unsupported streaming transform record ($recordLen bytes)")
              finishSource()
              return
            }
            val mBytes = new Array[Byte](mLen)
            if (mLen > 0) {
              dup.get(mBytes)
            }
            specs(i) = ChunkMetaSpec(alignedOff, dLen, mBytes)
            i += 1
          }
          if (totalDataBytes == 0L) {
            wireSeq += 1
            releaseFetchGateIfHeldOnWorker()
            val pkts = specs.map(s => RapidsUcxPacket.fromDirectMetaBytes(s.metaBytes, null))
            val markDone = isEnd && endDelivered.compareAndSet(false, true)
            exchangeQueue.enqueueBatch(pkts, markDone, 0L)
            if (isEnd) {
              finishSource()
            } else {
              postNextMetadataIfReady()
            }
          } else {
            pendingSpecs = specs
            pendingTotalBytes = totalDataBytes
            pendingAtEnd = isEnd
            pendingRecvCuda = recvCuda
            tryStartDataReceive()
          }
        }
      }
    }

    private def tryStartDataReceive(): Unit = {
      if (closed.get() || !running) {
        finishSource()
      } else if (pendingSpecs != null) {
        val dataSize = pendingTotalBytes
        if (!pendingCreditReserved) {
          phase = PHASE_WAIT_CREDIT
          if (exchangeQueue.tryReserveReceive(this, dataSize)) {
            pendingCreditReserved = true
          }
        }
        if (pendingCreditReserved) {
          val gate = gateForShuffle(shuffleId)
          if (!holdsFetchGateOnWorker && !gate.tryAcquireOrEnqueueOnWorker(this)) {
            phase = PHASE_WAIT_GATE
          } else {
            holdsFetchGateOnWorker = true
            pendingCreditReserved = false
            phase = PHASE_WAIT_SLOT
            val specs = pendingSpecs
            val isEnd = pendingAtEnd
            val recvCuda = pendingRecvCuda
            pendingSpecs = null
            pendingTotalBytes = 0L
            pendingAtEnd = false
            pendingRecvCuda = false
            if (!recvCuda) ensurePinnedRegion()

            receiveFrame(dataSize, specs, isEnd, recvCuda)
          }
        }
      }
    }

    private def unpackSuperBuffer(
        superBuf: DeviceMemoryBuffer,
        specs: Array[ChunkMetaSpec]): Array[RapidsUcxPacket] = {
      withResource(superBuf) { sb =>
        val out = new ArrayBuffer[RapidsUcxPacket](specs.length)
        closeOnExcept(out) { _ =>
          var i = 0
          while (i < specs.length) {
            val sp = specs(i)
            if (sp.alignedOffset >= 0L && sp.dataLen > 0) {
              val sliceBuf = sb.slice(sp.alignedOffset, sp.dataLen.toLong)
              out += RapidsUcxPacket.fromDirectMetaBytes(sp.metaBytes, sliceBuf)
            } else {
              out += RapidsUcxPacket.fromDirectMetaBytes(sp.metaBytes, null)
            }
            i += 1
          }
        }
        out.toArray
      }
    }

    private def unpackHostSuperBuffer(
        superHostBuf: HostMemoryBuffer,
        specs: Array[ChunkMetaSpec]): Array[RapidsUcxPacket] = {
      withResource(superHostBuf) { hb =>
        val out = new ArrayBuffer[RapidsUcxPacket](specs.length)
        closeOnExcept(out) { _ =>
          var i = 0
          while (i < specs.length) {
            val sp = specs(i)
            if (sp.alignedOffset >= 0L && sp.dataLen > 0) {
              val sliceBuf = hb.slice(sp.alignedOffset, sp.dataLen.toLong)
              out += RapidsUcxPacket.fromHostMetaBytes(sp.metaBytes, sliceBuf)
            } else {
              out += RapidsUcxPacket.fromHostMetaBytes(sp.metaBytes, null)
            }
            i += 1
          }
        }
        out.toArray
      }
    }

    private def receiveFrame(
        size: Long,
        specs: Array[ChunkMetaSpec],
        isEnd: Boolean,
        recvCuda: Boolean): Unit = {
      val slices = RapidsStreamingChunkController.computeSliceRanges(size, sliceBytes)
      // These destinations belong to the consumer. UCX only sees the fixed ring.
      var destination: DeviceMemoryBuffer = null
      var hostDestination: HostMemoryBuffer = null

      def fail(reason: String): Unit = {
        if (destination != null) withResource(destination)(_ => ())
        if (hostDestination != null) withResource(hostDestination)(_ => ())
        exchangeQueue.releaseReservedReceive(size)
        if (!closed.get()) {
          cancelStagedSend()
          exchangeQueue.fail(reason)
        }
        finishSource()
      }

      def post(): Unit = recvWindow.acquire { slot =>
        val range = slices.next()
        val start = poolBytes + (lane.slotBase + slot).toLong * sliceBytes
        def abort(reason: String): Unit = {
          recvWindow.release(slot)
          fail(reason)
        }
        if (closed.get() || !running) {
          abort("UCX slice receive closed")
        } else {
          phase = PHASE_RECV_DATA
          try {
            activeReq = worker.recvTaggedNonBlocking(
              regionAddressFor(recvCuda) + start, range.length,
              makeTag(streamToken, OP_DATA, wireSeq), TAG_MASK_FULL, new UcxCallback {
                override def onError(status: Int, message: String): Unit = {
                  activeReq = null
                  abort(s"UCX slice receive failed ($status) $message")
                }
                override def onSuccess(request: UcpRequest): Unit = {
                  activeReq = null
                  phase = PHASE_MATERIALIZE
                  recvPrepExecutor.execute(() => {
                    try {
                      if (recvCuda) {
                        if (range.offset == 0) {
                          destination = allocateDeviceBufferOrNone(size).orNull
                          if (destination == null) {
                            hostDestination = Option(PinnedMemoryPool.tryAllocate(size))
                              .orElse(com.nvidia.spark.rapids.HostAlloc.tryAllocPageable(size))
                              .getOrElse(HostMemoryBuffer.allocate(size, false))
                          }
                        }
                        copyAndFence { stream =>
                          if (destination != null) {
                            destination.copyFromDeviceBufferAsync(range.offset, cudaRegion,
                              start, range.length, stream)
                          } else {
                            withResource(cudaRegion.slice(start, range.length)) { db =>
                              withResource(hostDestination.slice(range.offset, range.length)) {
                                hb => hb.copyFromDeviceBufferAsync(db, stream)
                              }
                            }
                          }
                        }
                      } else {
                        if (range.offset == 0) {
                          hostDestination = Option(PinnedMemoryPool.tryAllocate(size))
                            .orElse(com.nvidia.spark.rapids.HostAlloc.tryAllocPageable(size))
                            .getOrElse(HostMemoryBuffer.allocate(size, false))
                        }
                        hostDestination.copyFromHostBuffer(range.offset, pinnedRegion,
                          start, range.length)
                      }
                      enqueueWork(() => {
                        recvWindow.release(slot)
                        if (closed.get()) {
                          fail("UCX slice receive cancelled")
                        } else if (slices.hasNext) {
                          post()
                        } else {
                          wireSeq += 1
                          val data = destination
                          val host = hostDestination
                          destination = null
                          hostDestination = null
                          try {
                            val packets = if (data != null) unpackSuperBuffer(data, specs)
                              else unpackHostSuperBuffer(host, specs)
                            exchangeQueue.enqueueBatch(packets,
                              isEnd && endDelivered.compareAndSet(false, true), size)
                            releaseFetchGateIfHeldOnWorker()
                            if (isEnd) finishSource() else postNextMetadataIfReady()
                          } catch {
                            case NonFatal(e) => fail(s"UCX slice unpack failed: ${e.getMessage}")
                          }
                        }
                      })
                    } catch {
                      case e @ (_: OutOfMemoryError | NonFatal(_)) =>
                        enqueueWork(() => abort(s"UCX slice receive copy failed: ${e.getMessage}"))
                    }
                  })
                }
              }, dataParamsFor(recvCuda))
          } catch {
            case NonFatal(e) => abort(s"UCX slice receive failed: ${e.getMessage}")
          }
          if (!closed.get() && !sendBatchNextRequest(outboundEndpoints.get(peer.peerIndex))) {
            if (activeReq != null) worker.cancelRequest(activeReq)
          }
        }
      }
      post()
    }

    override def resumeFromBackpressure(): Unit = {
      if (!closed.get() && resumeScheduled.compareAndSet(false, true)) {
        enqueueWork(() => {
          resumeScheduled.set(false)
          if (!closed.get()) {
            if (phase == PHASE_IDLE_PAUSED) {
              postNextMetadataIfReady()
            } else if (phase == PHASE_WAIT_CREDIT && pendingSpecs != null) {
              tryStartDataReceive()
            }
          }
        })
      }
    }

    // A cancelled consumer may never return its next slice credit. Tell the sender
    // to release the outstanding packet batch. The longer header distinguishes cancel
    // from a normal eight-byte NEXT, without reusing an in-flight header buffer.
    private def cancelStagedSend(): Unit = {
      val ep = outboundEndpoints.get(peer.peerIndex)
      if (handshakeSent && ep != null && running) {
        val header = ByteBuffer.allocateDirect(16).putLong(streamToken).putLong(0L)
        header.flip()
        try {
          ep.sendAmNonBlocking(AM_BATCH_NEXT, UcxUtils.getAddress(header), 16L, 0L, 0L,
            UcpConstants.UCP_AM_SEND_FLAG_EAGER, new UcxCallback {
              private val retained = header
              override def onSuccess(request: UcpRequest): Unit = retained.clear()
              override def onError(status: Int, message: String): Unit =
                logWarning(s"UCX slice cancel failed ($status) $message")
            }, hostReqParams)
        } catch {
          case NonFatal(e) => logWarning("UCX slice cancel failed", e)
        }
      }
    }

    private def deliverEndOnce(): Unit = {
      if (endDelivered.compareAndSet(false, true)) {
        exchangeQueue.enqueueBatch(Array.empty, atEnd = true, 0L)
      }
    }

    private def finishSource(): Unit = {
      deliverEndOnce()
      if (closed.compareAndSet(false, true)) {
        activeStreams.decrementAndGet()
      }
      if (Thread.currentThread() eq progressThreadRef) {
        phase = PHASE_CLOSED
        releasePendingCreditIfHeldOnWorker()
        releaseFetchGateIfHeldOnWorker()
      } else {
        enqueueWork(() => {
          phase = PHASE_CLOSED
          releasePendingCreditIfHeldOnWorker()
          releaseFetchGateIfHeldOnWorker()
        })
      }
    }

    override def close(): Unit = {
      if (closed.compareAndSet(false, true)) {
        deliverEndOnce()
        activeStreams.decrementAndGet()
        enqueueWork(() => {
          phase = PHASE_CLOSED
          releasePendingCreditIfHeldOnWorker()
          releaseFetchGateIfHeldOnWorker()
          cancelStagedSend()
          if (activeReq != null && !activeReq.isCompleted) {
            try {
              worker.cancelRequest(activeReq)
            } catch {
              case NonFatal(_) =>
            }
          }
          activeReq = null
        })
      }
    }
  }

  override def close(): Unit = {
    if (running) {
      running = false
      lanes.foreach(_.signalProgress())
      progressExecutor.shutdown()
      progressExecutor.awaitTermination(3, TimeUnit.SECONDS)
      sendPrepExecutor.shutdown()
      recvPrepExecutor.shutdown()
      sendPrepExecutor.awaitTermination(2, TimeUnit.SECONDS)
      recvPrepExecutor.awaitTermination(2, TimeUnit.SECONDS)
      if (!progressExecutor.isTerminated || !sendPrepExecutor.isTerminated ||
          !recvPrepExecutor.isTerminated) {
        logWarning("Retaining UCX staging buffers while workers are still using them")
        return
      }
      sendCreditsByShuffle.values().forEach(_.controller.close())
      sendCreditsByShuffle.clear()
      var mem = registeredUcpMem.poll()
      while (mem != null) {
        try {
          mem.deregister()
        } catch {
          case NonFatal(_) =>
        }
        mem = registeredUcpMem.poll()
      }
      try {
        context.close()
      } catch {
        case NonFatal(_) =>
      }
      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
      if (pinnedRegion != null) pinnedRegion.close()
      if (cudaRegion != null) cudaRegion.close()
      var s = createdStreams.poll()
      while (s != null) {
        try {
          s.close()
        } catch {
          case NonFatal(_) =>
        }
        s = createdStreams.poll()
      }
    }
  }
}

object RapidsUcxStreamingCommunicator {
  private final case class ChunkMetaSpec(
      alignedOffset: Long,
      dataLen: Int,
      metaBytes: Array[Byte])

  private val AM_STREAM_OPEN: Int = 7
  private val AM_BATCH_NEXT: Int = 8
  private val MAGIC: Int = 0x12345678
  private val FLAG_AT_END: Int = 1
  private val FLAG_CUDA_SLICES: Int = 8
  private val FLAG_PINNED_SLICES: Int = 4
  private val MAX_META_FRAME_BYTES: Int = 512 * 1024

  private val MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE: Int = 32

  private val OP_META: Long = 1L
  private val OP_DATA: Long = 2L
  private val TAG_MASK_FULL: Long = -1L

  private val PHASE_IDLE_PAUSED: Int = 0
  private val PHASE_RECV_META: Int = 1
  private val PHASE_WAIT_CREDIT: Int = 2
  private val PHASE_WAIT_SLOT: Int = 3
  private val PHASE_RECV_DATA: Int = 4
  private val PHASE_MATERIALIZE: Int = 5
  private val PHASE_CLOSED: Int = 6
  private val PHASE_WAIT_GATE: Int = 7

  @inline private def makeTag(streamToken: Long, op: Long, seq: Int): Long = {
    (streamToken << 26) | (op << 24) | (seq.toLong & 0xFFFFFFL)
  }
}
