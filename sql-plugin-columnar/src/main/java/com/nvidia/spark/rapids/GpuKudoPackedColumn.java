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

package com.nvidia.spark.rapids;

import ai.rapids.cudf.DeviceMemoryBuffer;
import org.apache.spark.sql.vectorized.ColumnVector;
import org.apache.spark.sql.vectorized.ColumnarBatch;

import static org.apache.spark.sql.types.DataTypes.NullType;

/**
 * A GPU column tracking a Kudo-serialized partition slice residing in GPU device memory
 * (produced by {@code KudoGpuSerializer.splitAndSerializeToDevice}).
 */
public final class GpuKudoPackedColumn extends GpuColumnVectorBase implements WithTableBuffer {
  private static final String BAD_ACCESS_MSG = "Column is Kudo-packed";

  private final DeviceMemoryBuffer kudoBuffer;
  private boolean closed = false;

  public static ColumnarBatch from(DeviceMemoryBuffer kudoBuffer, int numRows) {
    ColumnVector column = new GpuKudoPackedColumn(kudoBuffer);
    return new ColumnarBatch(new ColumnVector[] { column }, numRows);
  }

  GpuKudoPackedColumn(DeviceMemoryBuffer kudoBuffer) {
    super(NullType);
    this.kudoBuffer = kudoBuffer;
  }

  @Override
  public DeviceMemoryBuffer getTableBuffer() {
    return kudoBuffer;
  }

  @Override
  public synchronized void close() {
    if (!closed) {
      closed = true;
      kudoBuffer.close();
    }
  }

  @Override
  public boolean hasNull() {
    throw new IllegalStateException(BAD_ACCESS_MSG);
  }

  @Override
  public int numNulls() {
    throw new IllegalStateException(BAD_ACCESS_MSG);
  }
}
