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

import java.io.IOException;

/**
 * Mixin interface for {@link java.io.OutputStream} implementations that can discard uncommitted
 * output and abort underlying remote uploads when a Spark task fails or is cancelled.
 *
 * <p>After {@link #abortStream()} is invoked, subsequent {@code close()} calls must be idempotent
 * no-ops that do not publish partial output.
 */
public interface AbortableOutputStream {

    /**
     * Discards buffered data, cancels in-flight upload operations, and aborts any remote
     * multipart upload without completing it.
     *
     * @throws IOException if cleanup fails
     */
    void abortStream() throws IOException;
}
