---
layout: page
title: Spark 5 UCX benchmark profile
parent: Developer Overview
---

# Spark 5 UCX benchmark profile

These are benchmark overrides for the experimental Spark 5 RTM branch, not
production defaults or a standalone Spark configuration. The measurements
used the custom Spark build at `bccd51d35`, four
RTX PRO 4500 Blackwell Server Edition GPUs (one executor per GPU), and the
same local SF1000 Parquet inputs for all runs.

## Streaming stage groups

For topology-aware priority, build the Spark 500 plugin against a cuDF Spark JNI
artifact containing `TaskPriority.registerTaskTopologyDepth` (JNI #5745).
Use the matching native library on every executor. Older JNI artifacts retain
FIFO task priority with the same group memory budgets. Set
`spark.cudf.sql.streamingStageGroup.enabled=true` before planning the query.
The setting defaults to false. Only participating GPU pipelined shuffle
dependencies seed a stage budget; producers register their upstream depth
before opening the input iterator. Regular stages retain FIFO priority and
the usual cold estimate even in an enabled session.

## TPC-DS scan and shuffle settings

With the UCX regular and incremental shuffle managers, full-plan adaptive
pipelining, nested probes and the pipelined hash join policy already enabled,
apply these settings to the TPC-DS session:

```properties
spark.sql.adaptive.costEvaluator.countLocalSort.enabled true
spark.sql.files.minPartitionNum 12
spark.sql.files.maxPartitionBytes 1200m
spark.sql.files.openCostInBytes 524288
spark.sql.shuffle.partitions 32
spark.task.cpus 2
spark.rapids.sql.concurrentGpuTasks 4
spark.rapids.sql.batchSizeBytes 805306368
spark.cudf.sql.reader.kvikio.numThreads 8
spark.cudf.sql.format.parquet.reader.footer.type NATIVE
spark.cudf.sql.metrics.level ESSENTIAL
spark.sql.optimizer.runtime.bloomFilter.enabled false
spark.cudf.sql.optimizer.aggPushdownEnabled false
```

Keep aggregate pushdown disabled in this profile. On the same inputs,
enabling it changed three of the first 100 revenue segments in q54.
The ordered CPU digest is `6319b771060dffb5` and the sorted digest is
`3ecb2577cdd889f0`. Both match the GPU run with pushdown disabled.
The earlier timings below used a GPU reference that missed this difference;
they are historical timings, not correctness-verified records.

To diagnose q54, check that the plan deduplicates customers across the
catalog and web branches before joining to store sales. On these inputs
44,470 qualifying customers occur in both branches. Counting a customer
once per branch doubles their store revenue. Repeating the calculation with
that multiplicity reproduces all 100 rows of the older GPU result, including
the loss of segments 3067, 3152 and 3434. Applying DISTINCT across the union
and summing integer cents reproduces all 100 CPU rows.

Counting local sorts breaks ties between plans with equal shuffle counts.
This can keep a
shuffled hash join while its build stage is pending. For example, a temporary
sort-merge plan in q50 can materialize the probe shuffle even if AQE later
returns to a hash join. The minimum file partition count is a suggestion
for splitting input, not a fixed number of scan tasks or shuffle readers.

## Optional scan and shuffle experiments

All three switches below default to false. Record the input files, cache
state, Spark configuration and native library version with each comparison.
Compare the collected rows as well as the physical plans.

* `spark.cudf.sql.broadcast.coalesceSmallScan.enabled` runs a Parquet
  broadcast build in one task when the full relation is smaller than
  32 MiB. For in-memory file indexes the estimate includes
  `spark.sql.files.openCostInBytes` for each file after the first. The scan
  can have deterministic filters and projections.
  Look for `GpuCoalesce 1` under the broadcast exchange. A single task can
  reduce scheduling overhead but also limits scan parallelism.
* `spark.cudf.sql.parquet.compactScanRanges.enabled` combines at least
  three adjacent or overlapping closed ranges on one integral or date
  column. It also combines three or more overlapping closed ranges on a
  decimal or floating-point column within each conjunct. For integral or date
  ranges with additional comparisons, the plan retains the
  original predicate above the range filter. Check both filters in the
  executed plan. Measure the cost of the extra pass when most rows qualify.
* `spark.cudf.shuffle.partitioning.nativeHashRoute.enabled` requires a
  positive `spark.cudf.shuffle.partitioning.gatherTargetSize` and a JNI
  build with `NativePipelineOps.hashPartition`. The bounded gather path
  uses the native permutation for GPU shuffle with up to 16
  integer or long column keys, Spark's default Murmur3 seed and at most
  4096 partitions. Other key expressions and older JNI builds use cuDF
  partitioning. With a shuffle codec enabled, each gather group is compressed
  separately. Empty partitions retain their original indices. Whole partitions
  can exceed the gather target. Row order within each hash partition can
  vary, which can change floating-point reductions.

When using a GPU shuffle codec, set
`spark.cudf.shuffle.compression.minSplitSize` to skip compression for
small partition splits. The threshold applies to each packed split before
compression, including splits produced by bounded gathers. For example,
`8m` leaves splits below 8 MiB packed and compresses larger splits and
those exactly at the threshold. The default of zero preserves compression
for every nonempty split. This setting has no effect without a codec.

For memory comparisons record host spill volume from the executor logs
alongside peak device memory. Pooled device allocations can obscure changes
in the memory used by an individual shuffle.

## Checking grouped joins on Spark 5

For an inner equijoin between a key mapping and grouped measures, inspect
whether the mapping joins to the measures before picking up string columns
from a lookup table. The rule keeps duplicate matches. It can remove a
positive membership check when the inner join enforces membership in the
same filtered groups.

With adaptive UCX pipelining, a grouped Parquet scan can apply HAVING before
the shuffle. The driver checks all row groups of the local, unpartitioned
input. Each group must have a known non-null integer key range disjoint
from every other range. Missing statistics, null keys and overlapping
ranges retain the original exchange. Inspect the final plan for a filter
below the hash exchange and compare the exchange bytes. Include footer
inspection in wall time.

For semi and anti joins on a single integral or date key, the build
side can discard duplicate keys within each scan partition before
shuffling. Look for a key-only aggregate below the exchange. This
requires a filtered scan projecting only the join key and a join
without residual predicates. The probe side retains duplicate rows.

Adaptive planning also compares estimated scan bytes with the default UCX
output queue budget. It looks through attribute projections, null checks
and complete local grouped aggregates. When the estimate exceeds that budget,
a multi-partition exchange uses regular shuffle blocks. This heuristic avoids
stalls when producers fill the streaming queue before readers can drain it.
Check the final exchange mode and GPU idle intervals on both sides of
the join. Scan size estimates can differ from actual shuffle bytes.

## Checking reduction order on Spark 5

Set `spark.cudf.sql.optimizer.integralAccumulation.enabled=true` to test
integer partials with the Spark 5 optimizer extension. The switch defaults to
false and requires GPU SQL and `spark.cudf.sql.variableFloatAgg.enabled`.
Use the same settings for every query in a comparison.

* For sums and averages over double columns and simple double arithmetic
  (addition, subtraction, multiplication), the rule splits values into three
  signed base-2^30 digits. A group qualifies when it has at most 2^33 non-null
  inputs, each has magnitude below 2^30, and each is an exact multiple of
  2^-60. The rule checks every input. GPU reductions read 32-bit digits
  and accumulate into 64-bit buffers. The rule recombines the three sums in
  decimal arithmetic before conversion to double. For averages, the rule divides
  the rounded double sum by the non-null count, matching the order of
  operations in `SUM(x) / COUNT(x)`. A single CASE branch can use equality or
  a prefix test on columns and literals with supported double results.
* For variance and standard deviation over byte, short, and integer columns,
  the rule subtracts the squared sum from the count times the sum of squares
  before converting to double. It supports up to 2^32 non-null inputs per
  group and preserves Spark's behavior for empty groups and singletons.

The rewrite skips filtered and distinct aggregates. It also preserves a
single grouping key paired with a direct sum over a single input scan.
This lets a membership subquery share the aggregation. For groups that fail
the checks, the fallback average shares the double sum and non-null count
with other aggregates on the same input. A zero count produces null. Inspect
the final plan for the additional sums and counts. Compare the raw results
across partition counts. A different floating-point reduction order can
produce different low bits even when both runs print the same values.

### Optional CUDA reduction for integer partials

The experimental CUDA build fuses digit extraction, validation and partial
summation for up to eight measures and up to four single-byte ASCII string
keys. It also accepts ungrouped reductions. It uses a bounded 32-slot
dictionary per input batch. A null, an unsupported key, a full dictionary
with a new key or a value that fails the round-trip check sends the entire
batch back to the regular aggregate. The partials retain the floating-point
fallback sum in case another batch disqualifies the group. The host receives
only the small set of partial buffers. The final merge and rounding are
unchanged.

For a complete exact sum grouped by a single long key, a validation
pass counts runs of ascending keys on the device. Runs of up to 128 rows
can emit aggregate buffers directly into aligned device columns. Unsorted
keys, long runs, nulls, invalid digits or more than 512 MiB of output
select the usual cuDF path. Both paths keep the existing final projection.

For a local Linux CUDA 13 benchmark build, set `PLUGIN_JAR` to a private
copy of the built plugin JAR and `JAVA_HOME` to the build JDK. From the
repository root with the CUDA toolkit on the path, run

```bash
nvcc -std=c++17 -O3 -shared -Xcompiler -fPIC \
  -gencode arch=compute_80,code=compute_80 -gencode arch=compute_120,code=sm_120 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
  sql-plugin/src/main/cpp/ExactReduction.cu -o "$TMPDIR/libcudf_spark_exact.so"
jar uf "$PLUGIN_JAR" -C "$TMPDIR" libcudf_spark_exact.so
```

Use an executable temporary directory. Builds without the embedded library
use the normal GPU implementation. Run `ExactReductionSuite` with the
augmented JAR on the test classpath on a GPU with compute capability 8.0
or later. Check for canceled tests when the library is missing.

### Optional packed Parquet pages for trusted benchmark data

Use a separate, local benchmark JAR only with known-good Snappy input.
The nvCOMP CUDA backend requires valid compressed streams. The decoder
checks the declared expansion size, but a corrupt stream can cause
undefined behavior before a decompressor status is available. Keep this
library out of deployments that accept untrusted or unverified files.

The hybrid reader can decode flat optional numeric and date columns in
Snappy V1 data pages with a single all-defined run. Plain values and
dictionary indexes with full 63-group literal runs and a possibly
shorter tail are supported. The GPU checks every run header and
dictionary index. Small UTF-8 dictionaries use host index expansion on
x86-64 with BMI2. For one-byte entries the GPU replaces each index in
place and writes the offsets directly. Other entries use a gather.
A pair of string columns can share up to 64 MiB of index storage when
at least one column has dictionaries averaging one byte per value.
Unsupported layouts use the existing cuDF materializer. The original
scan still selects row groups, applies output predicates and checks dates.

For the Linux CUDA 13 build, set `NVCOMP_HOME` to the nvCOMP 5.3 installation
with `include` and `lib64` directories. Use the same JDK, private JAR and
temporary directory as in the reduction build above.

```bash
nvcc -std=c++17 -O3 -shared -Xcompiler -fPIC \
  -gencode arch=compute_80,code=compute_80 -gencode arch=compute_120,code=sm_120 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$NVCOMP_HOME/include" \
  sql-plugin/src/main/cpp/PackedPages.cu -L"$NVCOMP_HOME/lib64" -l:libnvcomp.so.5 \
  -o "$TMPDIR/libpacked_pages_trusted.so"
jar uf "$PLUGIN_JAR" -C "$TMPDIR" libpacked_pages_trusted.so
```

Include `$NVCOMP_HOME/lib64` in the executor and test process library
paths. Run `PackedPagesSuite` with this JAR on a GPU with compute
capability 8.0 or later. A standard JAR omits the optional library and
keeps the regular hybrid reader.

## TPC-H hybrid scan profile

Use the following overrides with the Spark 5 UCX managers for a separate
TPC-H session. The profile assumes one executor per GPU and enough host
memory for four pinned pools. Keep aggregate pushdown disabled for TPC-DS
as described above. The optional packed decoder requires trusted inputs
and nvCOMP on the executor library path.

```properties
spark.cudf.memory.gpu.allocFraction 0.73
spark.cudf.memory.gpu.maxAllocFraction 0.82
spark.cudf.memory.host.spillStorageSize 48g
spark.cudf.memory.pinnedPool.parallelInit.threads 1
spark.cudf.memory.pinnedPool.size 19g
spark.cudf.shuffle.partitioning.gatherTargetSize 768m
spark.cudf.shuffle.partitioning.nativeHashRoute.enabled true
spark.cudf.sql.batchSizeBytes 671088640
spark.cudf.sql.broadcast.coalesceSmallScan.enabled true
spark.cudf.sql.concurrentGpuTasks 6
spark.cudf.sql.driverlessBroadcast.enabled true
spark.cudf.sql.expression.native.enabled true
spark.cudf.sql.format.parquet.hybridScan.enabled true
spark.cudf.sql.format.parquet.hybridScan.maxH2DPackSize 192m
spark.cudf.sql.format.parquet.reader.footer.type NATIVE
spark.cudf.sql.format.parquet.reader.type MULTITHREADED
spark.cudf.sql.join.hashTable.reuse false
spark.cudf.sql.metrics.level ESSENTIAL
spark.cudf.sql.multiThreadedRead.numThreads 16
spark.cudf.sql.optimizer.aggPushdownEnabled true
spark.cudf.sql.optimizer.integralAccumulation.enabled true
spark.cudf.sql.parquet.broadcastIn.enabled true
spark.cudf.sql.parquet.compactScanRanges.enabled true
spark.cudf.sql.reader.chunked false
spark.cudf.sql.reader.kvikio.numThreads 8
spark.cudf.sql.window.groupLimit.hashRank.enabled true
spark.executorEnv.CUDA_DEVICE_MAX_CONNECTIONS 32
spark.executorEnv.CUDA_DEVICE_MAX_COPY_CONNECTIONS 32
spark.executorEnv.KVIKIO_NTHREADS 12
spark.executorEnv.UCX_CUDA_IPC_CACHE_MAX_REGIONS 512
spark.executorEnv.UCX_CUDA_IPC_CACHE_MAX_SIZE 32G
spark.executorEnv.UCX_LOG_LEVEL warn
spark.executorEnv.UCX_MEMTYPE_REG_WHOLE_ALLOC_TYPES rocm
spark.executorEnv.UCX_NET_DEVICES lo
spark.executorEnv.UCX_RCACHE_ENABLE try
spark.executorEnv.UCX_RNDV_THRESH 8192
spark.executorEnv.UCX_SOCKADDR_TLS_PRIORITY tcp
spark.executorEnv._JAVA_OPTIONS -XX:ActiveProcessorCount=16
spark.rapids.shuffle.ucx.bounceBuffers.device.count 16
spark.rapids.shuffle.ucx.bounceBuffers.host.count 16
spark.rapids.shuffle.ucx.bounceBuffers.size 32MB
spark.shuffle.checksum.enabled true
spark.sql.adaptive.autoBroadcastJoinThreshold 168m
spark.sql.adaptive.costEvaluator.countLocalSort.enabled true
spark.sql.autoBroadcastJoinThreshold 288m
spark.sql.codegen.factoryMode NO_CODEGEN
spark.sql.codegen.wholeStage false
spark.sql.files.maxPartitionBytes 1232m
spark.sql.files.minPartitionNum 8
spark.sql.optimizer.runtime.bloomFilter.applicationSideScanSizeThreshold 60g
spark.sql.optimizer.runtime.bloomFilter.enabled true
spark.sql.optimizer.runtime.bloomFilter.maxNumBits 33554432
spark.sql.parquet.datetimeRebaseModeInRead EXCEPTION
spark.sql.parquet.int96RebaseModeInRead EXCEPTION
spark.sql.requireAllClusterKeysForDistribution false
spark.sql.shuffle.orderIndependentChecksum.enableFullRetryOnMismatch false
spark.sql.shuffle.orderIndependentChecksum.enabled false
spark.sql.shuffle.partitions 32
spark.task.cpus 4
```

For AppCDS, put the plugin JAR and Spark assembly JARs first on both
extra class paths. Record separate driver and executor class lists with
`-XX:DumpLoadedClassList` on an untimed launch. Use a unique filename per
JVM. Generate each archive with `java -Xshare:dump`, the corresponding
heap size, class path and `-XX:SharedClassListFile`. Set
`-XX:SharedArchiveFile` separately for the driver and executors. Regenerate
both archives after replacing the JAR or changing the JDK.

## Validation on `4d8b67141`

Run the 103 SQL files sequentially after warmup, with the driver set to
`-XX:ActiveProcessorCount=16`. Sum one measured execution per file. Both
variants move selective membership checks before unmatched-row shuffles.
The candidate also filters the fact side before a projected key-only
dimension and retains exact bounds when eliminating verified key joins.

| Build | Total seconds | q23a + q23b | q78 | Pipelined / GPU exchanges |
| --- | ---: | ---: | ---: | ---: |
| Candidate | 173.857 | 8.962 | 3.294 | 108 / 524 |
| Control (`2fd36914b`) | 180.203 | 15.852 | 3.260 | 106 / 524 |
| Candidate | 172.980 | 9.001 | 3.221 | 108 / 524 |

All three matched the 103 counts and sorted digests, including CPU q30
and q54, with no query errors or OOMs. The q54 rows also matched the CPU
in order. The main measured difference was the removal of the customer
shuffle in the q23 scalar subqueries. The control already includes the
q78 change, so these times do not isolate its contribution.

## Historical validation on `3c2cfbef3`

This build includes dense unique broadcast key filtering and a 384 MiB
coalescing cap for pipelined GPU shuffle readers. The 768 MiB global
batch target is unchanged. Only the initial task concurrency changed
between these runs. Dynamic adjustment remained enabled; four is not
a hard limit on concurrent tasks.

| Initial tasks per GPU | Total seconds | Pipelined / GPU exchanges | Spill events |
| ---: | ---: | ---: | ---: |
| 4 | 178.262 | 103 / 527 | 1088 |
| 3 | 181.914 | 103 / 527 | 1232 |
| 4 | 179.324 | 103 / 526 | 1244 |

All three runs matched the 103 sorted hashes and counts and the exact
CPU q30 digest. There were no errors or OOMs. The earlier three-task
best was 179.353 s, just 0.029 s above the four-task repeat. Spill
counts vary; the faster time does not imply lower memory use.

## Earlier results on `8cbc928e5`

These earlier runs used `spark.rapids.sql.concurrentGpuTasks=3`.

Run the same 103 SQL files sequentially after warmup. Compare the sum of
the per-query elapsed times, not application startup time. In the following
interleaved runs only `spark.sql.files.minPartitionNum` changed. The driver
used `-XX:ActiveProcessorCount=16` and broadcasts ran in parallel.

| Minimum scan partitions | Total seconds | Pipelined / GPU exchanges |
| ---: | ---: | ---: |
| 12 | 182.742 | 103 / 527 |
| 8 | 184.905 | 103 / 526 |
| 12 | 183.358 | 103 / 526 |

All three runs matched the reference row counts and sorted result hashes
for all 103 queries with zero errors and zero OOMs. The q30 result matched
the CPU run (100 rows, digest `f562eb66c4ba95df`). This comparison does
not imply identical raw result order. Both 12-partition runs beat the
prior 184.869 s best. The comparison isolates the scan partition setting,
not the effect of counting local sorts. Do not extrapolate it to TPC-H.

A subsequent control run of this same profile completed in **181.739 s**
with 103 of 526 GPU exchanges pipelined. Its 103 row counts and sorted
hashes matched and it reported no errors or OOMs. The two surrounding
runs tested projecting decimal sum buffers instead of aggregating the
same keys twice in q4 and q11. They took 181.792 s and 184.603 s. Keep the
original aggregation: the faster control is a repeat measurement, not
evidence of a speedup from the experimental rewrite.
