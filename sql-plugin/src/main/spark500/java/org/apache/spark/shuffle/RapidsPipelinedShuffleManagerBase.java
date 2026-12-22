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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.shuffle;

import com.nvidia.spark.rapids.ShimLoader;

import org.apache.spark.ShuffleDependency;
import org.apache.spark.SparkConf;
import org.apache.spark.TaskContext;
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleDelegate;
import org.apache.spark.sql.rapids.RapidsPipelinedShuffleManagerLike;

/**
 * Root-visible base class implementing Spark 5's package-private {@code PipelinedShuffleManager}
 * and delegating into the parallel-world shim classloader for GPU-to-GPU UCX pipelined shuffle.
 */
public abstract class RapidsPipelinedShuffleManagerBase
    implements PipelinedShuffleManager, RapidsPipelinedShuffleManagerLike {
  private final SparkConf conf;
  private final boolean driver;
  private volatile RapidsPipelinedShuffleDelegate realImpl;

  protected RapidsPipelinedShuffleManagerBase(SparkConf conf, boolean isDriver) {
    this.conf = conf;
    this.driver = isDriver;
  }

  private RapidsPipelinedShuffleDelegate delegate() {
    RapidsPipelinedShuffleDelegate current = realImpl;
    if (current == null) {
      synchronized (this) {
        current = realImpl;
        if (current == null) {
          current = (RapidsPipelinedShuffleDelegate)
              ShimLoader.newInternalPipelinedShuffleManager(conf, driver);
          realImpl = current;
        }
      }
    }
    return current;
  }

  public RapidsPipelinedShuffleDelegate getRealImpl() {
    return delegate();
  }

  @Override
  public boolean isDriver() {
    return driver;
  }

  @Override
  public void initialize() {
    delegate().eagerInit();
  }

  @Override
  public boolean requiresSingleExecutor() {
    return false;
  }

  @Override
  public boolean requiresWholeGroupSlotAdmission() {
    return false;
  }

  @Override
  public boolean supportsUnmaterializedRegularBoundary() {
    return true;
  }

  @Override
  public boolean supportsSequentialReplay() {
    return true;
  }

  @Override
  public boolean supportsFanOut() {
    return true;
  }

  @Override
  public boolean usesStreamingShuffleOutputTracker() {
    // Spark creates the writer directory before the first (possibly CPU) dependency exists.
    return true;
  }

  @Override
  public boolean requiresDetachedRecords() {
    return false;
  }

  @Override
  public boolean supportsLiveReducePartitionHints() {
    return true;
  }

  @Override
  public void startRun(int epoch) {
    delegate().startRun(epoch);
  }

  @Override
  public void endRun(int epoch) {
    delegate().endRun(epoch);
  }

  @Override
  public boolean holdsShuffle(int shuffleId) {
    RapidsPipelinedShuffleDelegate current = realImpl;
    return current != null && current.holdsShuffle(shuffleId);
  }

  @Override
  public <K, V, C> ShuffleHandle registerShuffle(
      int shuffleId,
      ShuffleDependency<K, V, C> dependency) {
    return delegate().registerShuffle(shuffleId, dependency);
  }

  @Override
  public <K, V> ShuffleWriter<K, V> getWriter(
      ShuffleHandle handle,
      long mapId,
      TaskContext context,
      ShuffleWriteMetricsReporter metrics) {
    return delegate().getWriter(handle, mapId, context, metrics);
  }

  @Override
  public <K, C> ShuffleReader<K, C> getReader(
      ShuffleHandle handle,
      int startMapIndex,
      int endMapIndex,
      int startPartition,
      int endPartition,
      TaskContext context,
      ShuffleReadMetricsReporter metrics) {
    return delegate().getReaderImpl(
        handle, startMapIndex, endMapIndex, startPartition, endPartition, context, metrics);
  }

  @Override
  public boolean unregisterShuffle(int shuffleId) {
    RapidsPipelinedShuffleDelegate current = realImpl;
    return current != null && current.unregisterShuffle(shuffleId);
  }

  @Override
  public void stop() {
    RapidsPipelinedShuffleDelegate current = realImpl;
    if (current != null) {
      current.stop();
    }
  }
}
