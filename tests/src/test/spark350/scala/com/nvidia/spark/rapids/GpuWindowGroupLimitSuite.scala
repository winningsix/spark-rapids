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
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{Ascending, Rand, RowNumber, SortOrder}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.execution.{RangeExec, SortExec}
import org.apache.spark.sql.execution.window.{Final, Partial, WindowGroupLimitExec}

class GpuWindowGroupLimitSuite extends SparkQueryCompareTestSuite {
  test("Partial planning skips small inputs and nondeterministic partition or order keys") {
    val conf = new RapidsConf(Map.empty[String, String])
    val range = Range(0L, 8L, 1L, Some(2))
    val child = RangeExec(range)
    child.setLogicalLink(range)
    val order = Seq(SortOrder(child.output.head, Ascending))
    val partial = WindowGroupLimitExec(Nil, order, RowNumber(), 7, Partial, child)
    def tagged(plan: WindowGroupLimitExec): SparkPlanMeta[WindowGroupLimitExec] = {
      val meta = GpuOverrides.wrapPlan(plan, conf, None)
      meta.tagForGpu()
      meta
    }
    val sorted = tagged(partial).convertIfNeeded().asInstanceOf[GpuWindowGroupLimitExec]
    assert(sorted.partialSorter.isEmpty)
    val local = SortExec(order, global = false, child)
    assert(tagged(partial.copy(limit = 8, child = local)).convertIfNeeded()
      .isInstanceOf[GpuRangeExec])
    assert(tagged(partial.copy(partitionSpec = Seq(Rand(1L)))).shouldThisBeRemoved)
    assert(tagged(partial.copy(orderSpec = Seq(SortOrder(Rand(1L), Ascending))))
      .shouldThisBeRemoved)
    assert(!tagged(partial.copy(limit = 8, mode = Final)).shouldThisBeRemoved)
    val global = partial.copy(child = SortExec(order, global = true, child))
    assert(tagged(global).convertIfNeeded().children.head.isInstanceOf[GpuSortExec])
  }

  private def checkParity(
      sql: String,
      enabled: Boolean,
      batchSize: String = "4k",
      hashRank: Boolean = false): GpuWindowGroupLimitExec = {
    val conf = new SparkConf().set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.shuffle.partitions", "2")
      .set(RapidsConf.METRICS_LEVEL.key, "DEBUG")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, batchSize)
      .set(RapidsConf.ENABLE_PARTIAL_RANK_HASH.key, hashRank.toString)
      .set(RapidsConf.ENABLE_WINDOW_GROUP_LIMIT_OPT.key, enabled.toString)
    val cpu = withCpuSparkSession(_.sql(sql).collect().sortBy(_.getLong(0)), conf)
    withGpuSparkSession({ spark =>
      val df = spark.sql(sql)
      assertResult(cpu.toSeq)(df.collect().sortBy(_.getLong(0)).toSeq)
      val plan = df.queryExecution.executedPlan
      val limits = plan.collect { case l: GpuWindowGroupLimitExec => l }
      val partial = limits.find(_.mode == Partial).getOrElse(fail(plan.toString))
      assert(partial.outputOrdering.isEmpty == enabled)
      assert((partial.requiredChildOrdering == Seq(Nil)) == enabled)
      assert(partial.child.find(_.isInstanceOf[GpuSortExec]).isEmpty == enabled)
      assert(limits.exists(_.mode == Final) != enabled)
      partial
    }, conf)
  }

  for ((fn, order, prune) <- Seq(
      ("rank", "DESC NULLS LAST", true),
      ("dense_rank", "DESC NULLS LAST", false),
      ("rank", "DESC NULLS FIRST", false),
      ("rank", "ASC NULLS LAST", false))) {
    test(s"Partial decimal $fn $order preserves late winners, ties and missing groups") {
      // Each partition has three early 5000s per large group. One later 9999 per
      // partition makes every 5000 (including late ties) a winner at global rank 3.
      // A group in the first partition only has a distinct third score and a late tie.
      val sql = s"""WITH positions AS (
        | SELECT id, id % 600000 AS pos FROM range(0, 1200000, 1, 2)
        |), scores AS (
        | SELECT id,
        |   CASE WHEN id IN (31, 32, 34, 300007) THEN 'single_partition'
        |        WHEN pos IN (18, 120000, 420000) THEN 'small'
        |        WHEN pos IN (140000, 280000) THEN 'late'
        |        WHEN pos = 190000 THEN 'only_nulls'
        |        WHEN pos % 3 = 0 THEN NULL ELSE 'common' END AS grp,
        |   CAST(CASE WHEN id IN (31, 32) THEN 7000 - id
        |             WHEN id IN (34, 300007) THEN 4000
        |             WHEN pos IN (190000, 300001) THEN NULL
        |             WHEN pos IN (1, 2, 3, 4, 6, 9, 300003, 300004) THEN 5000
        |             WHEN pos IN (510000, 510001) THEN 9999
        |             ELSE pos % 1000 END AS DECIMAL(38,2)) AS cost
        | FROM positions
        |)
        |SELECT * FROM (SELECT id, grp, cost,
        | $fn() OVER (PARTITION BY grp ORDER BY cost $order) AS r FROM scores)
        |WHERE r <= 3""".stripMargin
      val partial = checkParity(sql, enabled = true, batchSize = "128m")
      val pruned = partial.metrics("rankRowsPruned").value
      if (prune) {
        // Per partition: 10 high scores, one null score and 6 rows without cutoffs.
        // The extra single-partition group contributes 4 more candidates.
        assertResult(1200000L - 2 * 17 - 4)(pruned)
      } else {
        assertResult(0L)(pruned)
      }
    }
  }

  test("Partial hash rank keeps late ties, null keys and incomplete stripes") {
    val sql = """WITH scores AS (
      | SELECT id, CASE WHEN id % 100000 >= 90000 THEN 'late'
      |                 WHEN id % 2 = 0 THEN 'common' ELSE NULL END AS grp,
      | CAST(CASE WHEN id % 100000 >= 89990 THEN 1001
      |           WHEN id % 19 = 0 THEN NULL ELSE id % 1000 END AS DECIMAL(38,2)) AS cost
      | FROM range(0, 200000, 1, 2))
      |SELECT * FROM (SELECT id, grp, cost,
      | rank() OVER (PARTITION BY grp ORDER BY cost DESC NULLS LAST) AS r FROM scores)
      |WHERE r <= 3""".stripMargin
    val partial = checkParity(sql, enabled = true, batchSize = "128m", hashRank = true)
    assert(partial.metrics("rankRowsPruned").value > 100000L)
  }

  private val functions = Seq("row_number", "rank", "dense_rank")
  for (fn <- functions; enabled <- Seq(true, false)) {
    test(s"GPU $fn matches CPU across batches, groupLimit optimization enabled=$enabled") {
      val key = if (fn == "row_number") "id" else "id DIV 8"
      val sql = s"""SELECT * FROM (SELECT id, $fn() OVER
        | (PARTITION BY id % 4 ORDER BY $key DESC NULLS LAST) AS r
        | FROM range(0, 8192, 1, 2)) WHERE r <= 2""".stripMargin
      val partial = checkParity(sql, enabled)
      if (enabled) {
        // Two partitions, four groups each, two rows per rank with the tied key.
        val rowsPerGroup = if (fn == "dense_rank") 4 else 2
        assertResult(8 * rowsPerGroup)(partial.metrics(GpuMetric.NUM_OUTPUT_ROWS).value)
      }
    }
  }

  for (fn <- functions; t <- Seq("FLOAT", "DOUBLE")) {
    test(s"GPU $fn matches CPU for mixed $t ordering across merges and budget flushes") {
      // Each pair of 512-row range batches shares 32 groups. The late NULL wins;
      // (NaN, -0.0) and (NaN, +0.0) from different batches tie at K = 2.
      val tieBreaker = if (fn == "row_number") ", id DESC" else ""
      val sql = s"""WITH positions AS (
        | SELECT id, (id DIV 1024) * 32 + id % 32 AS p, (id DIV 32) % 32 AS pos
        | FROM range(0, 8192, 1, 2)
        |), order_keys AS (
        | SELECT id, p, CASE WHEN pos = 17 THEN NULL WHEN pos % 16 < 3
        |   THEN CAST('NaN' AS $t) ELSE CAST(1 AS $t) END AS a,
        | CASE pos WHEN 0 THEN CAST('-0.0' AS $t) WHEN 1 THEN NULL
        |   ELSE CAST(pos % 16 AS $t) END AS b FROM positions
        |)
        |SELECT * FROM (SELECT id, $fn() OVER (PARTITION BY p
        | ORDER BY a DESC NULLS FIRST, b ASC NULLS LAST$tieBreaker) AS r FROM order_keys)
        |WHERE r <= 2""".stripMargin
      val partial = checkParity(sql, enabled = true)
      assert(partial.partialSorter.isDefined)
      val batches = partial.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value
      // Flush before the two partitions end, but not after every input batch.
      assert(batches > 2 && batches < partial.child.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value)
      // Independent per-batch filtering would emit four candidates for each of 256 groups.
      assert(partial.metrics(GpuMetric.NUM_OUTPUT_ROWS).value < 256 * 4)
    }
  }
}
