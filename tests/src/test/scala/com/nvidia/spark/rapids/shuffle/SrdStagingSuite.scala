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

package com.nvidia.spark.rapids.shuffle

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.shuffle.RapidsStreamingChunkController._
import org.scalatest.funsuite.AnyFunSuite

class SrdStagingSuite extends AnyFunSuite {
  test("SRD and non-RDMA TCP win over CUDA mask unless negated") {
    assert(usePinnedStaging("self,cuda_copy,cuda_ipc,tcp,srd"))
    assert(usePinnedStaging("self,sm,cuda_ipc,cuda_copy,tcp"))
    assert(!usePinnedStaging("self,cuda_ipc,rc_mlx5,dc_mlx5"))
    assert(!usePinnedStaging("self,cuda_ipc,tcp,rc_mlx5"))
    assert(!usePinnedStaging("^tcp,srd"))
  }

  test("staging slot credits stay bounded and are returned individually") {
    val slots = new StagingWindow(32)
    val acquired = ArrayBuffer.empty[Int]
    (0 until 34).foreach(_ => slots.acquire(i => acquired += i))
    assert(acquired.distinct.length == 32 && acquired.length == 32)
    slots.release(17)
    assert(acquired.length == 33 && acquired.last == 17)
    slots.release(3)
    assert(acquired.length == 34 && acquired.last == 3)
    assert(32L * SRD_SLICE_BYTES == (512L << 20))
    val slices = computeSliceRanges((32L << 20) + 1, SRD_SLICE_BYTES).toList
    assert(slices.map(_.length) == List(16L << 20, 16L << 20, 1L))
    assert(slices.last.offset == (32L << 20))
  }
}
