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
```

Counting local
sorts breaks ties between plans with equal shuffle counts. This can keep a
shuffled hash join while its build stage is pending. For example, a temporary
sort-merge plan in q50 can materialize the probe shuffle even if AQE later
returns to a hash join. The minimum file partition count is a suggestion
for splitting input, not a fixed number of scan tasks or shuffle readers.

## Validation on `3c2cfbef3`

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
