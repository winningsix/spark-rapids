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
 * Direct JUCX direct tag-matching GPU-to-GPU streaming exchange communicator:
 *
 * 1. Pre-registers contiguous `CudaMemoryBuffer` (`cudaMalloc`) send and receive slab regions
 *    via `UcpContext.memoryMap`. Unlike `cudaMallocAsync` (`RMM ASYNC` pool) pointers where
 *    `cudaIpcGetMemHandle` fails with `cudaErrorInvalidValue`, raw `cudaMalloc` slabs succeed
 *    with `cuda_ipc` P2P DMA and hit `UCX_CUDA_IPC_CACHE` with only 2 IPC handles per peer for
 *    the lifetime of the executor.
 * 2. Offloads all CUDA D2D coalescing (`Cuda.multiBufferCopyAsync`), RMM receive allocation, and
 *    stream synchronization onto dedicated non-blocking CUDA prep threads (`Cuda.Stream(true)`),
 *    keeping the JUCX progress loop 100% non-blocking.
 * 3. Releases receive slabs back to the pool within microseconds of DMA completion by staging
 *    into a single contiguous RMM `DeviceMemoryBuffer` sliced zero-copy across chunks, preventing
 *    slab starvation across arbitrary partition counts.
 */
class RapidsUcxStreamingCommunicator(rapidsConf: RapidsConf)
  extends RapidsUcxTransportBridge with Logging {

  import RapidsUcxStreamingCommunicator._

  private val context: UcpContext = {
    val params = new UcpParams()
      .requestTagFeature()
      .requestAmFeature()
      .requestWakeupFeature()
    new UcpContext(params)
  }

  // CUDA IPC/copy can advertise CUDA support even when the SRD lane only accepts host data.
  private val pinnedTransport =
    RapidsStreamingChunkController.usePinnedStaging(sys.env.getOrElse("UCX_TLS", ""))
  private val hasCudaTransport = !pinnedTransport &&
    UcsConstants.MEMORY_TYPE.isMemTypeSupported(
      context.getMemoryTypesMask, UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)

  private val worker: UcpWorker = {
    val wp = new UcpWorkerParams()
      .requestWakeupTagSend()
      .requestWakeupTagRecv()
      .requestWakeupTX()
      .requestWakeupRX()
    context.newWorker(wp)
  }

  private val hostReqParams =
    new UcpRequestParams().setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_HOST)
  private val cudaReqParams =
    new UcpRequestParams().setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)

  @volatile private var running = true
  @volatile private var localPeerIndex: Int = 0
  @volatile private var progressThreadRef: Thread = _
  private val streamCounter = new AtomicLong(1L)
  private val activeStreams = new AtomicInteger(0)
  private val workQueue = new ConcurrentLinkedQueue[Runnable]()
  private val outboundEndpoints = new ConcurrentHashMap[Int, UcpEndpoint]()
  private val acceptedEndpoints = ConcurrentHashMap.newKeySet[UcpEndpoint]()
  private val serverStreams = new ConcurrentHashMap[Long, RapidsUcxServerStream]()
  // A single packed table may exceed the slab size. Limit ordinary sends by both
  // slots and bytes; never park a UCX progress thread waiting for another send.
  private val sendCredits = new RapidsStreamingChunkController(
    maxPeerInFlightBytes = Int.MaxValue, maxTotalInFlightBytes = 2L << 30,
    maxPeerInFlightChunks = MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE)
  private val waitingSends = new ArrayDeque[RapidsUcxServerStream]()
  private val registeredUcpMem = new ConcurrentLinkedQueue[UcpMemory]()
  private val deferredCanceledHostBuffers = new ConcurrentLinkedQueue[HostMemoryBuffer]()
  private val createdStreams = new ConcurrentLinkedQueue[Cuda.Stream]()
  private var listener: UcpListener = _
  private var boundPort: Int = -1

  private def makeGpuThreadPool(namePrefix: String, numThreads: Int): ExecutorService = {
    Executors.newFixedThreadPool(
      numThreads,
      GpuDeviceManager.wrapThreadFactory(
        new ThreadFactoryBuilder()
          .setNameFormat(s"$namePrefix-%d")
          .setDaemon(true)
          .build,
        null,
        () => RmmSpark.removeAllCurrentThreadAssociation()))
  }

  private val progressExecutor = makeGpuThreadPool("rapids-ucx-communicator", 1)
  private val sendPrepExecutor = makeGpuThreadPool("rapids-ucx-send-prep", 3)
  private val recvPrepExecutor = makeGpuThreadPool("rapids-ucx-recv-prep", 3)

  private val sliceBytes = RapidsStreamingChunkController.SRD_SLICE_BYTES
  private val poolBytes = 512L << 20
  private val slots = (poolBytes / sliceBytes).toInt
  private val sendWindow = new RapidsStreamingChunkController.StagingWindow(slots)
  private val recvWindow = new RapidsStreamingChunkController.StagingWindow(slots)
  private var pinnedRegion: HostMemoryBuffer = _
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

  private lazy val (slabBytes, sendSlabsCount, recvSlabsCount): (Long, Int, Int) = {
    GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
    val totalBytes = try {
      Cuda.memGetInfo().total
    } catch {
      case NonFatal(_) => 0L
    }
    if (totalBytes >= 16L * 1024L * 1024L * 1024L) {
      (DEFAULT_SLAB_BYTES, DEFAULT_SEND_SLABS_LARGE_GPU, DEFAULT_RECV_SLABS_LARGE_GPU)
    } else {
      (SMALL_GPU_SLAB_BYTES, DEFAULT_SLABS_SMALL_GPU, DEFAULT_SLABS_SMALL_GPU)
    }
  }

  private def registerCudaRegionWithUcx(region: CudaMemoryBuffer): Unit = {
    def doMap(): Unit = {
      try {
        val mmapParam = new UcpMemMapParams()
          .setAddress(region.getAddress)
          .setLength(region.getLength)
          .setMemoryType(UcsConstants.MEMORY_TYPE.UCS_MEMORY_TYPE_CUDA)
        val mem = context.memoryMap(mmapParam)
        registeredUcpMem.add(mem)
      } catch {
        case NonFatal(e) =>
          logWarning("RapidsUcxStreamingCommunicator UcpContext.memoryMap failed " +
            "(continuing with IPC)", e)
      }
    }
    if (Thread.currentThread() eq progressThreadRef) {
      doMap()
    } else {
      val latch = new CountDownLatch(1)
      enqueueWork(() => {
        try {
          doMap()
        } finally {
          latch.countDown()
        }
      })
      latch.await(15, TimeUnit.SECONDS)
    }
  }

  private final class CudaSlabPool(
      poolName: String,
      numSlabs: Int,
      dispatchExecutor: ExecutorService) {
    private val initLock = new Object()
    private val poolLock = new Object()
    @volatile private var initialized = false
    private var closed = false
    private var backingRegion: CudaMemoryBuffer = _
    private var allSlices: Array[CudaMemoryBuffer] = Array.empty
    private val freeSlabs = new ArrayDeque[CudaMemoryBuffer]()

    private def ensureInitialized(): Boolean = {
      if (initialized) {
        true
      } else {
        initLock.synchronized {
          if (initialized) {
            true
          } else if (!running) {
            false
          } else {
            GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
            val totalLen = slabBytes * numSlabs
            val region = CudaMemoryBuffer.allocate(totalLen)
            registerCudaRegionWithUcx(region)
            val slices = new Array[CudaMemoryBuffer](numSlabs)
            var i = 0
            while (i < numSlabs) {
              slices(i) = region.slice(i.toLong * slabBytes, slabBytes)
              i += 1
            }
            poolLock.synchronized {
              if (closed) {
                slices.foreach(_.close())
                region.close()
                false
              } else {
                backingRegion = region
                allSlices = slices
                var j = 0
                while (j < slices.length) {
                  freeSlabs.addLast(slices(j))
                  j += 1
                }
                initialized = true
                logInfo(s"RapidsUcxStreamingCommunicator initialized $poolName pool: " +
                  s"$numSlabs x ${slabBytes / (1024 * 1024)} MiB cudaMalloc IPC slabs")
                true
              }
            }
          }
        }
      }
    }

    /**
     * Acquire a pre-mapped immortal `cuda_ipc` slab if one is immediately available, or invoke
     * `onOverflowHost()` so overflow traffic uses pageable host SHM without ever calling runtime
     * `cudaMalloc`/`cudaFree` (which would invalidate UCX's `cuda_ipc` address cache).
     */
    def acquirePooledOrHostOverflow(
        neededBytes: Long,
        onAcquiredSlab: CudaMemoryBuffer => Unit,
        onOverflowHost: () => Unit,
        onClosed: () => Unit): Unit = {
      dispatchExecutor.execute(() => {
        val ok = try {
          ensureInitialized()
        } catch {
          case NonFatal(e) =>
            logWarning(s"Failed initializing $poolName slab pool", e)
            false
        }
        if (!ok) {
          onClosed()
        } else {
          var pooledSlab: CudaMemoryBuffer = null
          var closedNow = false
          poolLock.synchronized {
            if (closed || !running) {
              closedNow = true
            } else if (neededBytes <= slabBytes && !freeSlabs.isEmpty) {
              pooledSlab = freeSlabs.removeFirst()
            }
          }
          if (closedNow) {
            onClosed()
          } else if (pooledSlab != null) {
            try {
              onAcquiredSlab(pooledSlab)
            } catch {
              case NonFatal(e) =>
                release(pooledSlab)
                logWarning(s"Error in $poolName pooled slab callback", e)
                onClosed()
            }
          } else {
            try {
              onOverflowHost()
            } catch {
              case NonFatal(e) =>
                logWarning(s"Error in $poolName host overflow callback", e)
                onClosed()
            }
          }
        }
      })
    }

    def release(slab: CudaMemoryBuffer): Unit = {
      poolLock.synchronized {
        if (!closed) {
          freeSlabs.addLast(slab)
          poolLock.notifyAll()
        }
      }
    }

    def closeAndFree(): Unit = {
      var slicesToClose: Array[CudaMemoryBuffer] = Array.empty
      var regionToClose: CudaMemoryBuffer = null
      poolLock.synchronized {
        if (!closed) {
          closed = true
          freeSlabs.clear()
          slicesToClose = allSlices
          allSlices = Array.empty
          regionToClose = backingRegion
          backingRegion = null
          poolLock.notifyAll()
        }
      }
      if (slicesToClose.nonEmpty || regionToClose != null) {
        GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
        slicesToClose.foreach { s =>
          try {
            s.close()
          } catch {
            case NonFatal(_) =>
          }
        }
        if (regionToClose != null) {
          try {
            regionToClose.close()
          } catch {
            case NonFatal(_) =>
          }
        }
      }
    }
  }

  private val sendSlabPool = new CudaSlabPool("cuda-send", sendSlabsCount, sendPrepExecutor)
  private val recvSlabPool = new CudaSlabPool("cuda-recv", recvSlabsCount, recvPrepExecutor)

  /**
   * Per-shuffle concurrency gate on `rapids-ucx-communicator-0` bounding active `AM_BATCH_NEXT`
   * transfers per `shuffleId` to `MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE = 4`. Across <= 2 heavy
   * shuffles and 3 remote peers, active transfers never exceed the pre-mapped slab pools
   * (`0` runtime `cudaMalloc`/`cudaFree` barriers) and upstream shuffles cannot starve downstream.
   */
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

  private val shuffleFetchGates = new ConcurrentHashMap[Int, ShuffleFetchGate]()

  private def gateForShuffle(shuffleId: Int): ShuffleFetchGate = {
    shuffleFetchGates.computeIfAbsent(
      shuffleId, _ => new ShuffleFetchGate(MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE))
  }

  private val endpointErrorHandler = new UcpEndpointErrorHandler {
    override def onError(ep: UcpEndpoint, errorCode: Int, errorString: String): Unit = {
      if (running) {
        logWarning(s"Rapids UCX endpoint error ($errorCode): $errorString on $ep")
      }
    }
  }

  enqueueWork(() => registerStreamOpenAmHandler())
  progressExecutor.execute(() => runProgressLoop())

  private def enqueueWork(r: Runnable): Unit = {
    if (running) {
      workQueue.offer(r)
      try {
        worker.signal()
      } catch {
        case NonFatal(_) =>
      }
    }
  }

  private def runProgressLoop(): Unit = {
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
            Thread.onSpinWait()
          } else {
            worker.waitForEvents()
          }
        }
      } catch {
        case NonFatal(e) =>
          if (running) {
            logWarning("Exception in RapidsUcxStreamingCommunicator progress loop", e)
          }
      }
    }
    shutdownOnWorkerThread()
  }

  override def startListener(bindHost: String): Int = synchronized {
    if (boundPort > 0) {
      boundPort
    } else {
      val latch = new CountDownLatch(1)
      var err: Throwable = null
      enqueueWork(() => {
        try {
          if (pinnedTransport && pinnedRegion == null) {
            pinnedRegion = Option(PinnedMemoryPool.tryAllocate(2L * poolBytes)).getOrElse {
              throw new IllegalStateException("SRD requires 512 MiB pinned per direction")
            }
            logInfo(s"SRD staging enabled with $slots pinned slots per direction")
          }
          val resolvedHost = if (bindHost == null || bindHost.isEmpty) "0.0.0.0" else bindHost
          val lp = new UcpListenerParams()
            .setSockAddr(new InetSocketAddress(resolvedHost, 0))
            .setConnectionHandler((connReq: UcpConnectionRequest) => {
              val ep = worker.newEndpoint(
                new UcpEndpointParams()
                  .setConnectionRequest(connReq)
                  .setPeerErrorHandlingMode()
                  .setErrorHandler(endpointErrorHandler))
              acceptedEndpoints.add(ep)
            })
          listener = worker.newListener(lp)
          boundPort = listener.getAddress.getPort
          logInfo(s"RapidsUcxStreamingCommunicator listening on $resolvedHost:$boundPort " +
            s"(hasCudaTransport=$hasCudaTransport)")
        } catch {
          case t: Throwable => err = t
        } finally {
          latch.countDown()
        }
      })
      latch.await(30, TimeUnit.SECONDS)
      if (err != null) {
        throw new IllegalStateException(
          "Failed starting RapidsUcxStreamingCommunicator listener", err)
      }
      boundPort
    }
  }

  override def setLocalPeerIndex(peerIndex: Int): Unit = {
    localPeerIndex = peerIndex
  }

  override def connectPeer(peer: RapidsUcxPeerInfo): Unit = {
    if (peer.ucxPort > 0 && !outboundEndpoints.containsKey(peer.peerIndex)) {
      val latch = new CountDownLatch(1)
      enqueueWork(() => {
        try {
          outboundEndpoints.computeIfAbsent(peer.peerIndex, _ => {
            worker.newEndpoint(
              new UcpEndpointParams()
                .setSocketAddress(new InetSocketAddress(peer.host, peer.ucxPort))
                .setPeerErrorHandlingMode()
                .setErrorHandler(endpointErrorHandler))
          })
        } catch {
          case NonFatal(e) =>
            logWarning(s"RapidsUcxStreamingCommunicator failed connecting to peer $peer", e)
        } finally {
          latch.countDown()
        }
      })
      latch.await(15, TimeUnit.SECONDS)
    }
  }

  private def registerStreamOpenAmHandler(): Unit = {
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
                s"for peer=$consumerPeerIdx")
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
          } else if (pinnedTransport && headerSize == 16L) {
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

  override def openRemoteSource(
      peer: RapidsUcxPeerInfo,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      exchangeQueue: RapidsUcxExchangeQueue): RapidsExchangeSourceHandle = {
    connectPeer(peer)
    val myIdx = localPeerIndex & 0x3FF
    val seqId = streamCounter.getAndIncrement() & 0xFFFFFFFL
    val streamToken = (myIdx.toLong << 28) | seqId
    val src = new RapidsUcxClientStream(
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

  private def releaseSendCudaBuf(buf: CudaMemoryBuffer, isPooled: Boolean): Unit = {
    if (buf != null) {
      if (isPooled) {
        sendSlabPool.release(buf)
      } else {
        GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
        buf.close()
      }
    }
  }

  private def releaseRecvCudaBuf(buf: CudaMemoryBuffer, isPooled: Boolean): Unit = {
    if (buf != null) {
      if (isPooled) {
        recvSlabPool.release(buf)
      } else {
        GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
        buf.close()
      }
    }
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
    private var pending: RapidsPacketBatch = _
    private var credit: sendCredits.CreditLease = _

    def start(): Unit = {
      activeStreams.incrementAndGet()
      sendInFlightOnWorker = true
      requestNextFromQueue()
    }

    // In pinned mode each posted receive sends one NEXT credit. Sending metadata first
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
      serverStreams.remove(streamToken)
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
      credit = sendCredits.tryAcquireCredit(peerId, frame.alignedDataBytes,
        frame.wireMetaBytes).orNull
      credit != null
    }

    private def releaseCredit(): Unit = {
      val ready = new ArrayBuffer[RapidsUcxServerStream]()
      sendCredits.synchronized {
        if (pending != null) {
          waitingSends.remove(this)
          pending.closeAll()
          pending = null
        }
        if (credit != null) {
          credit.close()
          credit = null
          var remaining = waitingSends.size()
          while (running && remaining > 0) {
            val stream = waitingSends.removeFirst()
            if (stream.reserve(stream.pending)) ready += stream
            else waitingSends.addLast(stream)
            remaining -= 1
          }
        }
      }
      ready.foreach(_.resumeSend())
    }

    private def resumeSend(): Unit = {
      val batch = sendCredits.synchronized {
        val result = pending
        pending = null
        result
      }
      if (batch != null) prepareAndDispatchBatch(batch)
    }

    override def onBatch(batch: RapidsPacketBatch): Unit = {
      val acquired = sendCredits.synchronized {
        if (closed.get() || !running) {
          batch.closeAll()
          false
        } else if (reserve(batch)) {
          true
        } else {
          pending = batch
          waitingSends.addLast(this)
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
      } else if (pinnedTransport) {
        metaBuf.putInt(4, baseFlags | FLAG_PINNED_SLICES)
        enqueueWork(() => {
          if (closed.get()) {
            batch.closeAll()
          } else {
            stagedBatch = batch
            val slices = RapidsStreamingChunkController.computeSliceRanges(
              alignedTotalBytes, sliceBytes)
            nextSlice = () => sendPinnedSlice(offsets, slices, currentSeq, isEnd)
            sendZeroDataFrameOnWorker(metaBuf, frameLen, currentSeq, isEnd, metadataOnly = true)
          }
        })
      } else if (hasCudaTransport) {
        sendSlabPool.acquirePooledOrHostOverflow(
          neededBytes = alignedTotalBytes,
          onAcquiredSlab = { cudaSlab =>
            stageIntoCudaAndSend(
              batch,
              offsets,
              alignedTotalBytes,
              metaBuf,
              frameLen,
              currentSeq,
              isEnd,
              cudaSlab,
              isPooled = true)
          },
          onOverflowHost = () => {
            metaBuf.putInt(4, baseFlags | FLAG_HOST_STAGED)
            stageIntoHostAndSend(
              batch, offsets, alignedTotalBytes, metaBuf, frameLen, currentSeq, isEnd)
          },
          onClosed = () => {
            batch.closeAll()
            finishStream()
          })
      } else {
        metaBuf.putInt(4, baseFlags | FLAG_HOST_STAGED)
        sendPrepExecutor.execute(() => {
          stageIntoHostAndSend(
            batch, offsets, alignedTotalBytes, metaBuf, frameLen, currentSeq, isEnd)
        })
      }
    }

    private def sendPinnedSlice(
        offsets: Array[Long],
        slices: Iterator[StreamingSliceRange],
        seq: Int,
        isEnd: Boolean): Unit = {
      val range = slices.next()
      val last = !slices.hasNext
      sendWindow.acquire { slot =>
        val batch = stagedBatch
        stagedBatch = null
        if (batch == null || closed.get()) {
          if (batch != null) batch.closeAll()
          sendWindow.release(slot)
        } else {
          val start = slot * sliceBytes
          def abort(): Unit = {
            batch.closeAll()
            sendWindow.release(slot)
            finishStream()
          }
          sendPrepExecutor.execute(() => {
            try {
              withResource(pinnedRegion.slice(start, range.length)) { host =>
                copyAndFence { stream =>
                  batch.packets.indices.foreach { i =>
                    val packet = batch.packets(i)
                    val from = math.max(offsets(i), range.offset)
                    val to = math.min(offsets(i) + packet.dataSize, range.offset + range.length)
                    if (offsets(i) >= 0 && from < to) {
                      val len = to - from
                      if (packet.currentDevBuf != null) {
                        withResource(packet.currentDevBuf.slice(from - offsets(i), len)) { src =>
                          withResource(host.slice(from - range.offset, len)) { dst =>
                            dst.copyFromDeviceBufferAsync(src, stream)
                          }
                        }
                      } else {
                        host.copyFromHostBuffer(from - range.offset, packet.currentHostBuf,
                          from - offsets(i), len)
                      }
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
                    nextSlice = () => sendPinnedSlice(offsets, slices, seq, isEnd)
                  }
                  try {
                    endpoint.sendTaggedNonBlocking(pinnedRegion.getAddress + start, range.length,
                      makeTag(streamToken, OP_DATA, seq), new UcxCallback {
                        override def onSuccess(request: UcpRequest): Unit = {
                          sendWindow.release(slot)
                          if (last) onCurrentSendCompletedOnWorker(isEnd)
                        }
                        override def onError(status: Int, message: String): Unit = {
                          sendWindow.release(slot)
                          finishStream()
                        }
                      }, hostReqParams)
                  } catch {
                    case NonFatal(e) =>
                      sendWindow.release(slot)
                      finishStream()
                      logWarning("SRD send failed", e)
                  }
                }
              })
            } catch {
              case e @ (_: OutOfMemoryError | NonFatal(_)) =>
                logWarning("SRD D2H failed", e)
                enqueueWork(() => abort())
            }
          })
        }
      }
    }

    private def stageIntoCudaAndSend(
        batch: RapidsPacketBatch,
        offsets: Array[Long],
        alignedTotalBytes: Long,
        metaBuf: ByteBuffer,
        frameLen: Int,
        currentSeq: Int,
        isEnd: Boolean,
        targetBuf: CudaMemoryBuffer,
        isPooled: Boolean): Unit = {
      if (closed.get() || !running) {
        batch.closeAll()
        releaseSendCudaBuf(targetBuf, isPooled)
        finishStream()
      } else {
        try {
          GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
          val stream = Cuda.DEFAULT_STREAM
          val pkts = batch.packets
          var devCount = 0
          var lastDevIdx = -1
          var idx = 0
          while (idx < pkts.length) {
            if (pkts(idx).currentDevBuf != null && pkts(idx).dataSize > 0L) {
              devCount += 1
              lastDevIdx = idx
            }
            idx += 1
          }
          if (devCount == 1) {
            val p = pkts(lastDevIdx)
            targetBuf.copyFromDeviceBufferAsync(
              offsets(lastDevIdx), p.currentDevBuf, 0L, p.dataSize, stream)
          } else if (devCount > 1) {
            val dstAddrs = new Array[Long](devCount)
            val srcAddrs = new Array[Long](devCount)
            val sizes = new Array[Long](devCount)
            var pos = 0
            var k = 0
            while (k < pkts.length) {
              val p = pkts(k)
              val db = p.currentDevBuf
              if (db != null && p.dataSize > 0L) {
                dstAddrs(pos) = targetBuf.getAddress + offsets(k)
                srcAddrs(pos) = db.getAddress
                sizes(pos) = p.dataSize
                pos += 1
              }
              k += 1
            }
            Cuda.multiBufferCopyAsync(dstAddrs, srcAddrs, sizes, stream)
          }
          var hIdx = 0
          while (hIdx < pkts.length) {
            val p = pkts(hIdx)
            val hb = p.currentHostBuf
            if (hb != null && p.dataSize > 0L) {
              targetBuf.copyFromHostBufferAsync(offsets(hIdx), hb, 0L, p.dataSize, stream)
            }
            hIdx += 1
          }
          stream.sync()
          batch.closeAll()
          enqueueWork(() =>
            sendCudaFrameOnWorker(
              metaBuf, frameLen, targetBuf, isPooled, alignedTotalBytes, currentSeq, isEnd))
        } catch {
          case NonFatal(e) =>
            batch.closeAll()
            releaseSendCudaBuf(targetBuf, isPooled)
            finishStream()
            logWarning(s"RapidsUcxServerStream CUDA stage failed for shuffle=$shuffleId", e)
        }
      }
    }

    private def stageIntoHostAndSend(
        batch: RapidsPacketBatch,
        offsets: Array[Long],
        alignedTotalBytes: Long,
        metaBuf: ByteBuffer,
        frameLen: Int,
        currentSeq: Int,
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        batch.closeAll()
        finishStream()
      } else {
        try {
          GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
          val stream = Cuda.DEFAULT_STREAM
          val pkts = batch.packets
          val hostStage = closeOnExcept(HostMemoryBuffer.allocate(alignedTotalBytes, false)) { h =>
            var k = 0
            while (k < pkts.length) {
              val p = pkts(k)
              if (p.currentDevBuf != null && p.dataSize > 0L) {
                withResource(h.slice(offsets(k), p.dataSize)) { hs =>
                  hs.copyFromDeviceBuffer(p.currentDevBuf, stream)
                }
              } else if (p.currentHostBuf != null && p.dataSize > 0L) {
                h.copyFromHostBuffer(offsets(k), p.currentHostBuf, 0L, p.dataSize)
              }
              k += 1
            }
            stream.sync()
            h
          }
          batch.closeAll()
          enqueueWork(() =>
            sendHostFrameOnWorker(
              metaBuf, frameLen, hostStage, alignedTotalBytes, currentSeq, isEnd))
        } catch {
          case NonFatal(e) =>
            batch.closeAll()
            finishStream()
            logWarning(s"RapidsUcxServerStream host stage failed for shuffle=$shuffleId", e)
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

    private def sendCudaFrameOnWorker(
        metaBuf: ByteBuffer,
        frameLen: Int,
        cudaBuf: CudaMemoryBuffer,
        isPooled: Boolean,
        alignedTotalBytes: Long,
        currentSeq: Int,
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        releaseSendCudaBuf(cudaBuf, isPooled)
        finishStream()
      } else {
        try {
          val remainingSends = new AtomicInteger(2)
          def completeOne(failed: Boolean): Unit = {
            if (failed) {
              finishStream()
            }
            if (remainingSends.decrementAndGet() == 0 && !closed.get()) {
              onCurrentSendCompletedOnWorker(isEnd)
            }
          }

          val metaTag = makeTag(streamToken, OP_META, currentSeq)
          endpoint.sendTaggedNonBlocking(
            UcxUtils.getAddress(metaBuf),
            frameLen.toLong,
            metaTag,
            new UcxCallback {
              private val pinnedMeta = metaBuf
              override def onSuccess(request: UcpRequest): Unit = {
                if (pinnedMeta != null) {
                  completeOne(failed = false)
                }
              }
              override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                completeOne(failed = true)
              }
            },
            hostReqParams)

          val dataTag = makeTag(streamToken, OP_DATA, currentSeq)
          endpoint.sendTaggedNonBlocking(
            cudaBuf.getAddress,
            alignedTotalBytes,
            dataTag,
            new UcxCallback {
              override def onSuccess(request: UcpRequest): Unit = {
                releaseSendCudaBuf(cudaBuf, isPooled)
                completeOne(failed = false)
              }
              override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                releaseSendCudaBuf(cudaBuf, isPooled)
                completeOne(failed = true)
              }
            },
            cudaReqParams)
        } catch {
          case NonFatal(e) =>
            releaseSendCudaBuf(cudaBuf, isPooled)
            finishStream()
            logWarning(s"RapidsUcxServerStream UCX tag send failed for shuffle=$shuffleId", e)
        }
      }
    }

    private def sendHostFrameOnWorker(
        metaBuf: ByteBuffer,
        frameLen: Int,
        hostStage: HostMemoryBuffer,
        alignedTotalBytes: Long,
        currentSeq: Int,
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        hostStage.close()
        finishStream()
      } else {
        try {
          val remainingSends = new AtomicInteger(2)
          def completeOne(failed: Boolean): Unit = {
            if (failed) {
              finishStream()
            }
            if (remainingSends.decrementAndGet() == 0 && !closed.get()) {
              onCurrentSendCompletedOnWorker(isEnd)
            }
          }

          val metaTag = makeTag(streamToken, OP_META, currentSeq)
          endpoint.sendTaggedNonBlocking(
            UcxUtils.getAddress(metaBuf),
            frameLen.toLong,
            metaTag,
            new UcxCallback {
              private val pinnedMeta = metaBuf
              override def onSuccess(request: UcpRequest): Unit = {
                if (pinnedMeta != null) {
                  completeOne(failed = false)
                }
              }
              override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                completeOne(failed = true)
              }
            },
            hostReqParams)

          val dataTag = makeTag(streamToken, OP_DATA, currentSeq)
          endpoint.sendTaggedNonBlocking(
            hostStage.getAddress,
            alignedTotalBytes,
            dataTag,
            new UcxCallback {
              private val pinnedHost = hostStage
              override def onSuccess(request: UcpRequest): Unit = {
                pinnedHost.close()
                completeOne(failed = false)
              }
              override def onError(ucsStatus: Int, errorMsg: String): Unit = {
                pinnedHost.close()
                completeOne(failed = true)
              }
            },
            hostReqParams)
        } catch {
          case NonFatal(_) =>
            hostStage.close()
            finishStream()
        }
      }
    }
  }

  private final case class ChunkMetaSpec(
      alignedOffset: Long,
      dataLen: Int,
      metaBytes: Array[Byte])

  /**
   * Client-side super-packet receive state machine on the consumer executor.
   */
  private final class RapidsUcxClientStream(
      peer: RapidsUcxPeerInfo,
      shuffleId: Int,
      numPartitions: Int,
      reduceId: Int,
      singleUse: Boolean,
      streamToken: Long,
      exchangeQueue: RapidsUcxExchangeQueue) extends RapidsExchangeSourceHandle {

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
    private var pendingPinned = false
    private var pendingHostStaged: Boolean = false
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
        pendingHostStaged = false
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
          val isHostStaged = (flags & FLAG_HOST_STAGED) != 0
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
            pendingPinned = (flags & FLAG_PINNED_SLICES) != 0
            pendingHostStaged = isHostStaged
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
            phase = PHASE_ACQUIRE_SLAB
            val specs = pendingSpecs
            val isEnd = pendingAtEnd
            val hostStaged = pendingHostStaged
            pendingSpecs = null
            pendingTotalBytes = 0L
            pendingAtEnd = false
            pendingHostStaged = false

            if (pendingPinned != pinnedTransport) {
              exchangeQueue.releaseReservedReceive(dataSize)
              exchangeQueue.fail("Inconsistent SRD staging settings on UCX peers")
              finishSource()
            } else if (pendingPinned) {
              receivePinnedFrame(dataSize, specs, isEnd)
            } else if (hasCudaTransport && !hostStaged) {
              recvSlabPool.acquirePooledOrHostOverflow(
                neededBytes = dataSize,
                onAcquiredSlab = { recvSlab =>
                  enqueueWork(() =>
                    postCudaDataRecvOnWorker(recvSlab, isPooled = true, dataSize, specs, isEnd))
                },
                onOverflowHost = () => {
                  enqueueWork(() => postHostStagedRecvOnWorker(dataSize, specs, isEnd))
                },
                onClosed = () => {
                  exchangeQueue.releaseReservedReceive(dataSize)
                  exchangeQueue.fail(s"Rapids UCX recv buffer acquire failed ($dataSize bytes)")
                  finishSource()
                })
            } else {
              postHostStagedRecvOnWorker(dataSize, specs, isEnd)
            }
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

    private def postCudaDataRecvOnWorker(
        cudaBuf: CudaMemoryBuffer,
        isPooled: Boolean,
        dataSize: Long,
        specs: Array[ChunkMetaSpec],
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        releaseRecvCudaBuf(cudaBuf, isPooled)
        exchangeQueue.releaseReservedReceive(dataSize)
        finishSource()
      } else {
        phase = PHASE_RECV_DATA
        val currentSeq = wireSeq
        val dataTag = makeTag(streamToken, OP_DATA, currentSeq)
        activeReq = worker.recvTaggedNonBlocking(
          cudaBuf.getAddress,
          dataSize,
          dataTag,
          TAG_MASK_FULL,
          new UcxCallback {
            override def onSuccess(request: UcpRequest): Unit = {
              activeReq = null
              wireSeq += 1
              if (closed.get() || !running) {
                releaseRecvCudaBuf(cudaBuf, isPooled)
                exchangeQueue.releaseReservedReceive(dataSize)
                finishSource()
              } else {
                phase = PHASE_MATERIALIZE
                recvPrepExecutor.execute(() =>
                  materializeReceivedSlab(cudaBuf, isPooled, dataSize, specs, isEnd))
              }
            }
            override def onError(ucsStatus: Int, errorMsg: String): Unit = {
              activeReq = null
              releaseRecvCudaBuf(cudaBuf, isPooled)
              exchangeQueue.releaseReservedReceive(dataSize)
              if (!closed.get() && ucsStatus != UcsConstants.STATUS.UCS_ERR_CANCELED) {
                exchangeQueue.fail(
                  s"Rapids UCX data recv from $peer failed ($ucsStatus): $errorMsg")
              }
              finishSource()
            }
          },
          cudaReqParams)
      }
    }

    private def materializeReceivedSlab(
        cudaBuf: CudaMemoryBuffer,
        isPooled: Boolean,
        dataSize: Long,
        specs: Array[ChunkMetaSpec],
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        releaseRecvCudaBuf(cudaBuf, isPooled)
        exchangeQueue.releaseReservedReceive(dataSize)
        finishSource()
      } else {
        var slabReleased = false
        try {
          GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
          val stream = Cuda.DEFAULT_STREAM
          val pkts = allocateDeviceBufferOrNone(dataSize) match {
            case Some(dst) =>
              val rmmBuf = closeOnExcept(dst) { d =>
                d.copyFromDeviceBufferAsync(0L, cudaBuf, 0L, dataSize, stream)
                stream.sync()
                d
              }
              releaseRecvCudaBuf(cudaBuf, isPooled)
              slabReleased = true
              unpackSuperBuffer(rmmBuf, specs)
            case None =>
              val hostFallback = closeOnExcept(HostMemoryBuffer.allocate(dataSize, false)) { hb =>
                withResource(cudaBuf.slice(0L, dataSize)) { cudaSlice =>
                  hb.copyFromDeviceBufferAsync(cudaSlice, stream)
                }
                stream.sync()
                hb
              }
              releaseRecvCudaBuf(cudaBuf, isPooled)
              slabReleased = true
              unpackHostSuperBuffer(hostFallback, specs)
          }
          val markDone = isEnd && endDelivered.compareAndSet(false, true)
          exchangeQueue.enqueueBatch(pkts, markDone, dataSize)
          enqueueWork(() => {
            releaseFetchGateIfHeldOnWorker()
            if (isEnd) {
              finishSource()
            } else {
              postNextMetadataIfReady()
            }
          })
        } catch {
          case e @ (_: OutOfMemoryError | NonFatal(_)) =>
            if (!slabReleased) {
              releaseRecvCudaBuf(cudaBuf, isPooled)
            }
            exchangeQueue.releaseReservedReceive(dataSize)
            if (!closed.get()) {
              exchangeQueue.fail(
                s"Rapids UCX receive materialization failed: ${e.getMessage}")
            }
            finishSource()
        }
      }
    }

    private def receivePinnedFrame(
        size: Long,
        specs: Array[ChunkMetaSpec],
        isEnd: Boolean): Unit = {
      val slices = RapidsStreamingChunkController.computeSliceRanges(size, sliceBytes)
      var destination: DeviceMemoryBuffer = null

      def fail(reason: String): Unit = {
        if (destination != null) withResource(destination)(_ => ())
        exchangeQueue.releaseReservedReceive(size)
        if (!closed.get()) {
          cancelStagedSend()
          exchangeQueue.fail(reason)
        }
        finishSource()
      }

      def post(): Unit = recvWindow.acquire { slot =>
        val range = slices.next()
        val start = poolBytes + slot * sliceBytes
        def abort(reason: String): Unit = {
          recvWindow.release(slot)
          fail(reason)
        }
        if (closed.get() || !running) {
          abort("SRD receive closed")
        } else {
          phase = PHASE_RECV_DATA
          try {
            activeReq = worker.recvTaggedNonBlocking(pinnedRegion.getAddress + start, range.length,
              makeTag(streamToken, OP_DATA, wireSeq), TAG_MASK_FULL, new UcxCallback {
                override def onError(status: Int, message: String): Unit = {
                  activeReq = null
                  abort(s"SRD receive failed ($status) $message")
                }
                override def onSuccess(request: UcpRequest): Unit = {
                  activeReq = null
                  phase = PHASE_MATERIALIZE
                  recvPrepExecutor.execute(() => {
                    try {
                      if (destination == null) destination = DeviceMemoryBuffer.allocate(size)
                      copyAndFence { stream =>
                        destination.copyFromHostBufferAsync(range.offset, pinnedRegion,
                          start, range.length, stream)
                      }
                      enqueueWork(() => {
                        recvWindow.release(slot)
                        if (closed.get()) {
                          fail("SRD receive cancelled")
                        } else if (slices.hasNext) {
                          post()
                        } else {
                          wireSeq += 1
                          val data = destination
                          destination = null
                          try {
                            val packets = unpackSuperBuffer(data, specs)
                            exchangeQueue.enqueueBatch(packets,
                              isEnd && endDelivered.compareAndSet(false, true), size)
                            releaseFetchGateIfHeldOnWorker()
                            if (isEnd) finishSource() else postNextMetadataIfReady()
                          } catch {
                            case NonFatal(e) => fail(s"SRD unpack failed: ${e.getMessage}")
                          }
                        }
                      })
                    } catch {
                      case e @ (_: OutOfMemoryError | NonFatal(_)) =>
                        enqueueWork(() => abort(s"SRD H2D failed: ${e.getMessage}"))
                    }
                  })
                }
              }, hostReqParams)
          } catch {
            case NonFatal(e) => abort(s"SRD receive failed: ${e.getMessage}")
          }
          if (!closed.get() && !sendBatchNextRequest(outboundEndpoints.get(peer.peerIndex))) {
            if (activeReq != null) worker.cancelRequest(activeReq)
          }
        }
      }
      post()
    }

    private def postHostStagedRecvOnWorker(
        dataSize: Long,
        specs: Array[ChunkMetaSpec],
        isEnd: Boolean): Unit = {
      if (closed.get() || !running) {
        exchangeQueue.releaseReservedReceive(dataSize)
        finishSource()
      } else {
        phase = PHASE_RECV_DATA
        val currentSeq = wireSeq
        val dataTag = makeTag(streamToken, OP_DATA, currentSeq)
        val hostStage = HostMemoryBuffer.allocate(dataSize, false)
        activeReq = worker.recvTaggedNonBlocking(
          hostStage.getAddress,
          dataSize,
          dataTag,
          TAG_MASK_FULL,
          new UcxCallback {
            private val pinnedHost = hostStage
            override def onSuccess(request: UcpRequest): Unit = {
              activeReq = null
              wireSeq += 1
              if (closed.get() || !running) {
                pinnedHost.close()
                exchangeQueue.releaseReservedReceive(dataSize)
                finishSource()
              } else {
                phase = PHASE_MATERIALIZE
                recvPrepExecutor.execute(() => {
                  withResource(pinnedHost) { h =>
                    try {
                      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
                      val stream = Cuda.DEFAULT_STREAM
                      val pkts = allocateDeviceBufferOrNone(dataSize) match {
                        case Some(dst) =>
                          val rmmBuf = closeOnExcept(dst) { d =>
                            d.copyFromHostBufferAsync(h, stream)
                            stream.sync()
                            d
                          }
                          unpackSuperBuffer(rmmBuf, specs)
                        case None =>
                          h.incRefCount()
                          unpackHostSuperBuffer(h, specs)
                      }
                      val markDone = isEnd && endDelivered.compareAndSet(false, true)
                      exchangeQueue.enqueueBatch(pkts, markDone, dataSize)
                      enqueueWork(() => {
                        releaseFetchGateIfHeldOnWorker()
                        if (isEnd) {
                          finishSource()
                        } else {
                          postNextMetadataIfReady()
                        }
                      })
                    } catch {
                      case e @ (_: OutOfMemoryError | NonFatal(_)) =>
                        exchangeQueue.releaseReservedReceive(dataSize)
                        exchangeQueue.fail(
                          s"Rapids UCX staged H2D failed: ${e.getMessage}")
                        finishSource()
                    }
                  }
                })
              }
            }
            override def onError(ucsStatus: Int, errorMsg: String): Unit = {
              activeReq = null
              if (ucsStatus == UcsConstants.STATUS.UCS_ERR_CANCELED) {
                deferredCanceledHostBuffers.add(pinnedHost)
              } else {
                pinnedHost.close()
              }
              exchangeQueue.releaseReservedReceive(dataSize)
              if (!closed.get() && ucsStatus != UcsConstants.STATUS.UCS_ERR_CANCELED) {
                exchangeQueue.fail(
                  s"Rapids UCX staged recv from $peer failed ($ucsStatus): $errorMsg")
              }
              finishSource()
            }
          },
          hostReqParams)
      }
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
      if (pinnedTransport && handshakeSent && ep != null && running) {
        val header = ByteBuffer.allocateDirect(16).putLong(streamToken).putLong(0L)
        header.flip()
        try {
          ep.sendAmNonBlocking(AM_BATCH_NEXT, UcxUtils.getAddress(header), 16L, 0L, 0L,
            UcpConstants.UCP_AM_SEND_FLAG_EAGER, new UcxCallback {
              private val retained = header
              override def onSuccess(request: UcpRequest): Unit = retained.clear()
              override def onError(status: Int, message: String): Unit =
                logWarning(s"SRD cancel failed ($status) $message")
            }, hostReqParams)
        } catch {
          case NonFatal(e) => logWarning("SRD cancel failed", e)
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

  private def shutdownOnWorkerThread(): Unit = {
    serverStreams.values().forEach(_.cancelStagedStream())
    sendCredits.close()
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
      worker.progress()
    } catch {
      case NonFatal(_) =>
    }
    try {
      worker.close()
    } catch {
      case NonFatal(_) =>
    }
    try {
      context.close()
    } catch {
      case NonFatal(_) =>
    }
  }

  override def close(): Unit = {
    if (running) {
      running = false
      try {
        worker.signal()
      } catch {
        case NonFatal(_) =>
      }
      progressExecutor.shutdown()
      progressExecutor.awaitTermination(2, TimeUnit.SECONDS)
      sendPrepExecutor.shutdown()
      recvPrepExecutor.shutdown()
      sendPrepExecutor.awaitTermination(2, TimeUnit.SECONDS)
      recvPrepExecutor.awaitTermination(2, TimeUnit.SECONDS)
      if (pinnedRegion != null && progressExecutor.isTerminated &&
          sendPrepExecutor.isTerminated && recvPrepExecutor.isTerminated) {
        withResource(pinnedRegion)(_ => ())
        pinnedRegion = null
      }
      sendSlabPool.closeAndFree()
      recvSlabPool.closeAndFree()
      var hb = deferredCanceledHostBuffers.poll()
      while (hb != null) {
        try {
          hb.close()
        } catch {
          case NonFatal(_) =>
        }
        hb = deferredCanceledHostBuffers.poll()
      }
      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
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
  private val AM_STREAM_OPEN: Int = 7
  private val AM_BATCH_NEXT: Int = 8
  private val MAGIC: Int = 0x12345678
  private val FLAG_AT_END: Int = 1
  private val FLAG_HOST_STAGED: Int = 2
  private val FLAG_PINNED_SLICES: Int = 4
  private val MAX_META_FRAME_BYTES: Int = 256 * 1024

  private val DEFAULT_SLAB_BYTES: Long = RapidsStreamingChunkController.DEFAULT_MAX_CHUNK_BYTES
  private val DEFAULT_SEND_SLABS_LARGE_GPU: Int = 36
  private val DEFAULT_RECV_SLABS_LARGE_GPU: Int = 24
  private val SMALL_GPU_SLAB_BYTES: Long = 8L * 1024L * 1024L
  private val DEFAULT_SLABS_SMALL_GPU: Int = 8
  private val MAX_IN_FLIGHT_FETCHES_PER_SHUFFLE: Int = 12

  private val OP_META: Long = 1L
  private val OP_DATA: Long = 2L
  private val TAG_MASK_FULL: Long = -1L

  private val PHASE_IDLE_PAUSED: Int = 0
  private val PHASE_RECV_META: Int = 1
  private val PHASE_WAIT_CREDIT: Int = 2
  private val PHASE_ACQUIRE_SLAB: Int = 3
  private val PHASE_RECV_DATA: Int = 4
  private val PHASE_MATERIALIZE: Int = 5
  private val PHASE_CLOSED: Int = 6
  private val PHASE_WAIT_GATE: Int = 7

  @inline private def makeTag(streamToken: Long, op: Long, seq: Int): Long = {
    (streamToken << 26) | (op << 24) | (seq.toLong & 0xFFFFFFL)
  }
}
