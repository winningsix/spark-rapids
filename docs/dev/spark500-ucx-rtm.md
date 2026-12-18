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
  decimal arithmetic before conversion to double. Averages divide that
  rounded sum by the count. A single CASE branch can use equality or
  a prefix test on columns and literals with supported double results.
* For variance and standard deviation over byte, short, and integer columns,
  the rule subtracts the squared sum from the count times the sum of squares
  before converting to double. It supports up to 2^32 non-null inputs per
  group and preserves Spark's behavior for empty groups and singletons.

The rewrite skips filtered and distinct aggregates. It also preserves a
single grouping key paired with a direct sum over a single input scan.
This lets a membership subquery share the aggregation. It retains the original
aggregate for groups that fail the checks, which costs extra work. Inspect
the final plan for the additional sums and counts. Compare the raw results
across partition counts. A different floating-point reduction order can
produce different low bits even when both runs print the same values.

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
