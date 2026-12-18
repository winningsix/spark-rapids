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

package com.nvidia.spark.rapids.window

import ai.rapids.cudf.Scalar
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

class RetryableScalarSuite extends AnyFunSuite {
  test("equal running values in separate allocations are released on commit and retry") {
    withResource(new RetryableScalar) { state =>
      val original = Scalar.fromInt(42)
      state.update(Some(original))
      state.checkpoint()
      state.clearCheckpoint()
      assert(original.getScalarHandle != 0L)

      state.checkpoint()
      val intermediate = Scalar.fromInt(42)
      state.update(Some(intermediate))
      val discarded = Scalar.fromInt(42)
      state.update(Some(discarded))
      assert(intermediate.getScalarHandle == 0L)
      state.restore()
      assert(discarded.getScalarHandle == 0L)
      assert(state.get.exists(_ eq original))
      assert(original.getScalarHandle != 0L)

      state.checkpoint()
      val committed = Scalar.fromInt(42)
      state.update(Some(committed))
      state.clearCheckpoint()
      assert(original.getScalarHandle == 0L)
      assert(committed.getScalarHandle != 0L)
    }
  }
}
