/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.fileio.iceberg;

import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import org.apache.iceberg.io.FileIO;

import java.io.IOException;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Implementation of {@link RapidsFileIO} using the Iceberg {@link FileIO}.
 * <br/>
 * This class wraps an Iceberg {@link FileIO} and provides a method to create
 * {@link RapidsInputFile} instances.
 */
public class IcebergFileIO implements RapidsFileIO {
  private final FileIO delegate;

  /**
   * Constructs an IcebergFileIO with the given Iceberg FileIO delegate.
   *
   * @param delegate the Iceberg FileIO to delegate to. It's the caller's responsibility to
   *                 ensure that the delegate is closed when no longer used, e.g.,
   *                 iceberg table/catalog close.
   */
  public IcebergFileIO(FileIO delegate) {
    Objects.requireNonNull(delegate, "delegate can't be null");
    this.delegate = delegate;
  }


  @Override
  public IcebergInputFile newInputFile(String path) throws IOException {
    return IcebergS3CrtSupport.maybeCreateInputFile(
        delegate.newInputFile(path), delegate, OptionalLong.empty());
  }

  /**
   * Creates an input file with an exact, positive length.
   * Use {@link #newInputFile(String)} when the length is unknown.
   *
   * @throws IllegalArgumentException if length is zero or negative, before accessing the delegate
   */
  @Override
  public IcebergInputFile newInputFile(String path, long length) throws IOException {
    if (length <= 0) {
      throw new IllegalArgumentException("length must be positive");
    }
    return IcebergS3CrtSupport.maybeCreateInputFile(
        delegate.newInputFile(path, length), delegate, OptionalLong.of(length));
  }

  @Override
  public IcebergOutputFile newOutputFile(String path) throws IOException {
    return IcebergS3CrtSupport.maybeCreateOutputFile(
        delegate.newOutputFile(path), delegate);
  }

  /**
   * Asynchronously prefetches upcoming small S3 objects (such as Iceberg Avro manifest files or
   * small Parquet data files) into bounded off-heap buffers via the C++ AWS CRT client when
   * running inside an active Spark {@code TaskContext}.
   */
  public AutoCloseable prefetchSmallFiles(
      java.util.List<String> locations, long[] lengths) {
    return IcebergS3CrtSupport.prefetchSmallFiles(delegate, locations, lengths);
  }
}
