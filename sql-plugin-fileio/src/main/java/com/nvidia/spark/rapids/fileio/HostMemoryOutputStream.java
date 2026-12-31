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

package com.nvidia.spark.rapids.fileio;

import ai.rapids.cudf.HostMemoryBuffer;

import java.io.IOException;

/**
 * Mixin interface for {@link java.io.OutputStream} implementations that consume bytes directly
 * from an off-heap {@link HostMemoryBuffer} without intermediate heap {@code byte[]} copies.
 *
 * <p>Callers retain ownership of {@code buffer} and close their reference after
 * {@link #writeFromHostBuffer(HostMemoryBuffer, long, long)} returns. Implementations that
 * process data asynchronously after returning must either copy into an owned off-heap slab
 * before returning or retain an independent slice ({@code buffer.slice(offset, length)}) and
 * close that slice under all completion and cancellation paths.
 */
public interface HostMemoryOutputStream {

    /**
     * Writes {@code length} bytes starting at {@code offset} from {@code buffer}.
     *
     * @param buffer source off-heap host memory buffer
     * @param offset starting byte offset in {@code buffer}
     * @param length number of bytes to write
     * @throws IOException if an I/O error occurs or the stream is closed
     */
    void writeFromHostBuffer(HostMemoryBuffer buffer, long offset, long length) throws IOException;

    /**
     * Writes {@code length} bytes starting at offset {@code 0} from {@code buffer}.
     *
     * @param buffer source off-heap host memory buffer
     * @param length number of bytes to write
     * @throws IOException if an I/O error occurs or the stream is closed
     */
    default void writeFromHostBuffer(HostMemoryBuffer buffer, long length) throws IOException {
        writeFromHostBuffer(buffer, 0L, length);
    }
}
