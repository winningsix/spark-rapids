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

package com.nvidia.spark.rapids.fileio.iceberg;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.RapidsConf;
import com.nvidia.spark.rapids.fileio.hadoop.S3CrtAvailability;
import com.nvidia.spark.rapids.fileio.hadoop.S3CrtInputFile;
import com.nvidia.spark.rapids.fileio.hadoop.S3CrtOutputFile;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import com.nvidia.spark.rapids.jni.fileio.RapidsOutputStream;
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.aws.s3.IcebergS3InputFile;
import org.apache.iceberg.aws.s3.IcebergS3InputFileAccess;
import org.apache.iceberg.hadoop.HadoopInputFile;
import org.apache.iceberg.hadoop.HadoopOutputFile;
import org.apache.iceberg.io.FileIO;
import org.apache.iceberg.io.InputFile;
import org.apache.iceberg.io.OutputFile;
import org.apache.iceberg.metrics.Counter;
import org.apache.spark.SparkConf;
import org.apache.spark.SparkEnv;
import scala.Tuple2;

import java.io.IOException;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.OptionalLong;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.LongConsumer;

/**
 * Bridges Apache Iceberg {@link FileIO} S3 reads and writes to the per-executor C++ AWS CRT
 * {@link S3CrtInputFile} and {@link S3CrtOutputFile} implementations when compatible.
 *
 * <p>Falls back to {@link IcebergS3InputFile} / {@link IcebergInputFile} and
 * {@link IcebergOutputFile} whenever S3 CRT I/O is disabled, unavailable on the classpath, or
 * configured with catalog-specific S3 features such as SSE, remote signing, S3 Access Grants,
 * vended credential refresh endpoints, access points, or write tags/ACLs.
 */
final class IcebergS3CrtSupport {
  private IcebergS3CrtSupport() {
  }

  static AutoCloseable prefetchSmallFiles(
      FileIO fileIO, List<String> locations, long[] lengths) {
    org.apache.spark.TaskContext tc = org.apache.spark.TaskContext.get();
    if (tc == null || locations == null || lengths == null ||
        locations.isEmpty() || locations.size() != lengths.length ||
        !S3CrtAvailability.isRuntimeAvailable()) {
      return () -> {};
    }
    java.util.ArrayList<String> buckets = new java.util.ArrayList<>(locations.size());
    java.util.ArrayList<String> keys = new java.util.ArrayList<>(locations.size());
    java.util.ArrayList<Long> sizes = new java.util.ArrayList<>(locations.size());
    Configuration sampleConf = null;
    for (int i = 0; i < locations.size(); i++) {
      String loc = locations.get(i);
      long len = lengths[i];
      if (loc != null && len > 0L) {
        try {
          java.net.URI uri = java.net.URI.create(loc);
          String scheme = uri.getScheme();
          if (S3CrtAvailability.isS3Scheme(scheme)) {
            String bucket = uri.getHost();
            String key = uri.getPath() != null && uri.getPath().startsWith("/")
                ? uri.getPath().substring(1) : uri.getPath();
            if (bucket != null && !bucket.isEmpty() && key != null && !key.isEmpty()) {
              Map<String, String> props = effectiveProperties(loc, fileIO);
              if (!hasUnsupportedCommonS3Feature(props, bucket)) {
                Configuration conf = buildBucketConf(bucket, props);
                long maxBytes = S3CrtAvailability.getBytesConf(
                    "spark.cudf.io.s3.crtRead.smallFilePrefetchMaxBytes",
                    8L * 1024L * 1024L, conf);
                if (len <= maxBytes && S3CrtAvailability.getBooleanConf(
                    RapidsConf.S3_CRT_READ_ENABLED().key(), true, conf)) {
                  if (sampleConf == null) {
                    sampleConf = conf;
                  }
                  buckets.add(bucket);
                  keys.add(key);
                  sizes.add(len);
                }
              }
            }
          }
        } catch (RuntimeException ignored) {
          // Skip malformed URIs cleanly; individual newInputFile calls handle fallback.
        }
      }
    }
    if (buckets.isEmpty() || sampleConf == null) {
      return () -> {};
    }
    long[] sizeArr = new long[sizes.size()];
    for (int i = 0; i < sizes.size(); i++) {
      sizeArr[i] = sizes.get(i);
    }
    return S3CrtAvailability.openJavaLocationSessionIfAvailable(
        tc,
        buckets.toArray(new String[0]),
        keys.toArray(new String[0]),
        sizeArr,
        sampleConf);
  }

  static IcebergInputFile maybeCreateInputFile(
      InputFile inputFile, FileIO fileIO, OptionalLong length) throws IOException {
    String[] bucketAndKey = IcebergS3InputFileAccess.s3BucketAndKey(inputFile);
    if (bucketAndKey != null) {
      String bucket = bucketAndKey[0];
      String key = bucketAndKey[1];
      Map<String, String> props = effectiveProperties(inputFile.location(), fileIO);
      if (!hasUnsupportedCommonS3Feature(props, bucket)) {
        Configuration conf = buildBucketConf(bucket, props);
        if (S3CrtAvailability.getBooleanConf(
            RapidsConf.S3_CRT_READ_ENABLED().key(), true, conf) &&
            S3CrtAvailability.isRuntimeAvailable()) {
          Counter readBytes = IcebergS3InputFileAccess.readBytesCounter(inputFile);
          LongConsumer onBytesRead =
              readBytes != null ? readBytes::increment : null;
          long initLen = length.isPresent() ? length.getAsLong() : -1L;
          S3CrtInputFile crtIn = S3CrtInputFile.fromLocation(
              inputFile.location(), bucket, key, conf, initLen, onBytesRead);
          return new IcebergS3CrtInputFile(inputFile, length, crtIn);
        }
      }
      return IcebergS3InputFile.maybeCreate(inputFile, fileIO, length);
    }

    if (inputFile instanceof HadoopInputFile) {
      HadoopInputFile hadoopIn = (HadoopInputFile) inputFile;
      Path hPath = hadoopIn.getPath();
      Configuration hConf = hadoopIn.getConf();
      String scheme = hPath != null ? hPath.toUri().getScheme() : null;
      if (S3CrtAvailability.isReadEnabled(scheme, hConf)) {
        S3CrtInputFile crtIn = length.isPresent()
            ? S3CrtInputFile.create(hPath, hConf, length.getAsLong())
            : S3CrtInputFile.create(hPath, hConf);
        return new IcebergS3CrtInputFile(inputFile, length, crtIn);
      }
    }

    return IcebergS3InputFile.maybeCreate(inputFile, fileIO, length);
  }

  static IcebergOutputFile maybeCreateOutputFile(
      OutputFile outputFile, FileIO fileIO) throws IOException {
    String[] bucketAndKey = IcebergS3InputFileAccess.s3BucketAndKey(outputFile);
    if (bucketAndKey != null) {
      String bucket = bucketAndKey[0];
      String key = bucketAndKey[1];
      Map<String, String> props = effectiveProperties(outputFile.location(), fileIO);
      if (!hasUnsupportedCommonS3Feature(props, bucket) &&
          !hasUnsupportedWriteS3Feature(props)) {
        Configuration conf = buildBucketConf(bucket, props);
        if (S3CrtAvailability.getBooleanConf(
            RapidsConf.S3_CRT_WRITE_ENABLED().key(), true, conf) &&
            S3CrtAvailability.isRuntimeAvailable()) {
          Counter writeBytes = IcebergS3InputFileAccess.writeBytesCounter(outputFile);
          Counter writeOps = IcebergS3InputFileAccess.writeOperationsCounter(outputFile);
          LongConsumer onCloseBytes = (writeBytes != null || writeOps != null)
              ? bytes -> {
                if (writeBytes != null && bytes > 0L) {
                  writeBytes.increment(bytes);
                }
                if (writeOps != null) {
                  writeOps.increment();
                }
              }
              : null;
          S3CrtOutputFile crtOut = S3CrtOutputFile.fromLocation(
              outputFile.location(), bucket, key, conf, onCloseBytes);
          return new IcebergS3CrtOutputFile(outputFile, crtOut);
        }
      }
      return new IcebergOutputFile(outputFile);
    }

    if (outputFile instanceof HadoopOutputFile) {
      HadoopOutputFile hadoopOut = (HadoopOutputFile) outputFile;
      Path hPath = hadoopOut.getPath();
      Configuration hConf = hadoopOut.getConf();
      String scheme = hPath != null ? hPath.toUri().getScheme() : null;
      if (S3CrtAvailability.isWriteEnabled(scheme, hConf) &&
          !S3CrtAvailability.usesMagicCommitterStagingPath(hPath)) {
        S3CrtOutputFile crtOut = S3CrtOutputFile.fromPath(hPath, hConf);
        return new IcebergS3CrtOutputFile(outputFile, crtOut);
      }
    }

    return new IcebergOutputFile(outputFile);
  }

  private static Map<String, String> effectiveProperties(String location, FileIO fileIO) {
    Map<String, String> base;
    try {
      base = fileIO.properties();
    } catch (UnsupportedOperationException e) {
      base = Collections.emptyMap();
    }
    if (base == null) {
      base = Collections.emptyMap();
    }
    Map<String, Map<String, String>> overlays = ShimUtils.storageCredentialOverlays(fileIO);
    if (overlays == null || overlays.isEmpty()) {
      return base;
    }
    String bestPrefix = "";
    Map<String, String> bestOverlay = null;
    for (Map.Entry<String, Map<String, String>> entry : overlays.entrySet()) {
      String prefix = entry.getKey();
      if (prefix != null && location.startsWith(prefix) && prefix.length() > bestPrefix.length()) {
        bestPrefix = prefix;
        bestOverlay = entry.getValue();
      }
    }
    if (bestOverlay == null || bestOverlay.isEmpty()) {
      return base;
    }
    Map<String, String> merged = new HashMap<>(base);
    merged.putAll(bestOverlay);
    return merged;
  }

  private static boolean isTrue(Map<String, String> props, String key) {
    String val = props.get(key);
    return val != null && "true".equalsIgnoreCase(val.trim());
  }

  private static boolean hasNonEmpty(Map<String, String> props, String key) {
    String val = props.get(key);
    return val != null && !val.trim().isEmpty();
  }

  private static boolean hasUnsupportedCommonS3Feature(
      Map<String, String> props, String bucket) {
    if (bucket != null && bucket.startsWith("arn:")) {
      return true;
    }
    String sseType = props.get("s3.sse.type");
    if (sseType != null && !sseType.trim().isEmpty() &&
        !"none".equalsIgnoreCase(sseType.trim())) {
      return true;
    }
    if (isTrue(props, "s3.remote-signing-enabled") ||
        isTrue(props, "s3.access-grants.enabled") ||
        isTrue(props, "s3.dualstack-enabled") ||
        isTrue(props, "s3.acceleration-enabled")) {
      return true;
    }
    if (hasNonEmpty(props, "client.credentials-provider")) {
      return true;
    }
    if (isTrue(props, "s3.refresh-credentials-enabled") &&
        hasNonEmpty(props, "client.refresh-credentials-endpoint")) {
      return true;
    }
    for (String k : props.keySet()) {
      if (k != null && k.startsWith("s3.access-points.")) {
        return true;
      }
    }
    return false;
  }

  private static boolean hasUnsupportedWriteS3Feature(Map<String, String> props) {
    if (hasNonEmpty(props, "s3.acl") ||
        isTrue(props, "s3.write.table-tag-enabled") ||
        isTrue(props, "s3.write.namespace-tag-enabled")) {
      return true;
    }
    for (String k : props.keySet()) {
      if (k != null && k.startsWith("s3.write.tags.")) {
        return true;
      }
    }
    return false;
  }

  private static final int MAX_CONF_CACHE_ENTRIES = 256;
  private static final ConcurrentHashMap<ConfCacheKey, Configuration> CONF_CACHE =
      new ConcurrentHashMap<>();

  private static final class ConfCacheKey {
    private final int envConfId;
    private final String bucket;
    private final Map<String, String> s3Props;
    private final int hash;

    ConfCacheKey(int envConfId, String bucket, Map<String, String> s3Props) {
      this.envConfId = envConfId;
      this.bucket = bucket;
      this.s3Props = s3Props;
      this.hash = Objects.hash(envConfId, bucket, s3Props);
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof ConfCacheKey)) {
        return false;
      }
      ConfCacheKey that = (ConfCacheKey) o;
      return envConfId == that.envConfId &&
          Objects.equals(bucket, that.bucket) &&
          Objects.equals(s3Props, that.s3Props);
    }

    @Override
    public int hashCode() {
      return hash;
    }
  }

  private static Map<String, String> extractRelevantS3Props(Map<String, String> props) {
    if (props == null || props.isEmpty()) {
      return Collections.emptyMap();
    }
    Map<String, String> out = null;
    String[] keys = {
      "client.region",
      "s3.endpoint",
      "s3.path-style-access",
      "s3.access-key-id",
      "s3.secret-access-key",
      "s3.session-token",
      "s3.checksum-enabled"
    };
    for (String k : keys) {
      String v = props.get(k);
      if (v != null && !v.trim().isEmpty()) {
        if (out == null) {
          out = new HashMap<>(8);
        }
        out.put(k, v.trim());
      }
    }
    return out != null ? out : Collections.emptyMap();
  }

  private static Configuration buildBucketConf(String bucket, Map<String, String> props) {
    SparkEnv env = SparkEnv.get();
    SparkConf sparkConf = env != null ? env.conf() : null;
    int envConfId = sparkConf != null ? System.identityHashCode(sparkConf) : 0;
    Map<String, String> relevant = extractRelevantS3Props(props);
    ConfCacheKey cacheKey = new ConfCacheKey(envConfId, bucket, relevant);
    Configuration cached = CONF_CACHE.get(cacheKey);
    if (cached != null) {
      return cached;
    }

    Configuration conf = new Configuration(false);
    if (sparkConf != null) {
      for (Tuple2<String, String> kv : sparkConf.getAll()) {
        String k = kv._1();
        String v = kv._2();
        if (k == null || v == null) {
          continue;
        }
        if (k.startsWith("spark.hadoop.fs.s3a.") || k.startsWith("spark.hadoop.fs.s3.")) {
          conf.set(k.substring("spark.hadoop.".length()), v);
        } else if (k.startsWith("spark.hadoop.spark.cudf.io.s3.")) {
          conf.set(k.substring("spark.hadoop.".length()), v);
        } else if (k.startsWith("spark.cudf.io.s3.")) {
          conf.set(k, v);
        }
      }
    }
    String prefix = "fs.s3a.bucket." + bucket + ".";
    copyIfPresent(relevant, "client.region", conf, prefix + "endpoint.region");
    copyIfPresent(relevant, "s3.endpoint", conf, prefix + "endpoint");
    copyIfPresent(relevant, "s3.path-style-access", conf, prefix + "path.style.access");
    copyIfPresent(relevant, "s3.access-key-id", conf, prefix + "access.key");
    copyIfPresent(relevant, "s3.secret-access-key", conf, prefix + "secret.key");
    copyIfPresent(relevant, "s3.session-token", conf, prefix + "session.token");
    String endpoint = relevant.get("s3.endpoint");
    if (endpoint != null && endpoint.toLowerCase(Locale.ROOT).startsWith("http://")) {
      conf.set(prefix + "connection.ssl.enabled", "false");
    }
    if (relevant.containsKey("s3.checksum-enabled")) {
      conf.set(
          RapidsConf.S3_CRT_CHECKSUM_VALIDATION_ENABLED().key(),
          relevant.get("s3.checksum-enabled"));
    }
    if (CONF_CACHE.size() >= MAX_CONF_CACHE_ENTRIES) {
      CONF_CACHE.clear();
    }
    CONF_CACHE.putIfAbsent(cacheKey, conf);
    return conf;
  }

  private static void copyIfPresent(
      Map<String, String> props, String srcKey, Configuration conf, String dstKey) {
    String val = props.get(srcKey);
    if (val != null && !val.trim().isEmpty()) {
      conf.set(dstKey, val.trim());
    }
  }

  static final class IcebergS3CrtInputFile extends IcebergInputFile {
    private final S3CrtInputFile crtFile;

    IcebergS3CrtInputFile(
        InputFile delegate, OptionalLong length, S3CrtInputFile crtFile) {
      super(delegate, length);
      this.crtFile = crtFile;
    }

    @Override
    public long getLength() throws IOException {
      return crtFile.getLength();
    }

    @Override
    public OptionalLong getLastModificationTime() throws IOException {
      return crtFile.getLastModificationTime();
    }

    @Override
    public SeekableInputStream open() throws IOException {
      return crtFile.open();
    }

    @Override
    public void readVectored(HostMemoryBuffer output, List<CopyRange> copyRanges)
        throws IOException {
      crtFile.readVectored(output, copyRanges);
    }

    @Override
    public void readTail(long length, HostMemoryBuffer output) throws IOException {
      crtFile.readTail(length, output);
    }
  }

  static final class IcebergS3CrtOutputFile extends IcebergOutputFile {
    private final S3CrtOutputFile crtFile;

    IcebergS3CrtOutputFile(OutputFile delegate, S3CrtOutputFile crtFile) {
      super(delegate);
      this.crtFile = crtFile;
    }

    @Override
    public RapidsOutputStream create(boolean overwrite) throws IOException {
      return crtFile.create(overwrite);
    }
  }
}
