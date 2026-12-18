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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.execution.exchange

import scala.collection.mutable

import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnVector
import org.apache.spark.util.sketch.BloomFilter

private[sql] final case class BroadcastKeyDomain(
    nonNullCount: Int,
    minLong: Long,
    maxLong: Long,
    exactSmallValues: Option[Seq[Long]],
    isDenseRange: Boolean,
    scanRanges: Seq[(Long, Long)])

private[sql] object BroadcastKeyDomain {
  private val MaxExactValues = 32
  private val MaxDistinctValues = 4096
  private val MaxScanRanges = 8
  private val PrefixBits = 8

  def apply(col: ColumnVector, rows: Int): BroadcastKeyDomain = {
    def value(i: Int): Long = col.dataType() match {
      case ByteType => col.getByte(i).toLong
      case ShortType => col.getShort(i).toLong
      case IntegerType | DateType => col.getInt(i).toLong
      case LongType => col.getLong(i)
      case other => throw new IllegalArgumentException(s"Unsupported key type $other")
    }

    var lo = Long.MaxValue
    var hi = Long.MinValue
    var count = 0
    val distinct = mutable.HashSet.empty[Long]
    def visit(f: Long => Unit): Unit = {
      var i = 0
      while (i < rows) {
        if (!col.isNullAt(i)) f(value(i))
        i += 1
      }
    }
    visit { v =>
      count += 1
      lo = math.min(lo, v)
      hi = math.max(hi, v)
      if (distinct.size <= MaxDistinctValues) distinct.add(v)
    }
    val complete = distinct.size <= MaxDistinctValues
    val exact = if (distinct.size <= MaxExactValues) Some(distinct.toSeq.sorted) else None
    val dense = count > 0 && complete && BigInt(hi) - lo + 1 == distinct.size
    val ranges = if (dense || exact.isDefined) {
      Nil
    } else {
      // Bloom-filter aligned key prefixes. A negative rules out a whole interval,
      // so the Parquet reader only needs ordinary range predicates. False positives
      // only widen the scan. Never use these ranges to prove join elimination.
      val shift = math.max(0, (BigInt(hi) - lo).bitLength - PrefixBits)
      val first = lo >> shift
      val last = hi >> shift
      val bloom = BloomFilter.create(last - first + 1, 0.001)
      // A single outlier can make a prefix wider than the entire probe table.
      // Keep exact inner edges of the first and last buckets during insertion.
      var firstMax = lo
      var lastMin = hi
      def insert(v: Long): Unit = {
        val prefix = v >> shift
        bloom.putLong(prefix)
        if (prefix == first) firstMax = math.max(firstMax, v)
        if (prefix == last) lastMin = math.min(lastMin, v)
      }
      if (complete) distinct.foreach(insert) else visit(insert)
      // Retain the largest gaps even when a few isolated prefixes fragment a
      // cluster. Work in offsets so neither the gap size nor a signed endpoint
      // can overflow. Both endpoints are present in the Bloom filter.
      val span = (last - first).toInt + 1
      val gaps = mutable.ArrayBuffer.empty[(Int, Int)]
      var previous = 0
      for (offset <- 1 until span if bloom.mightContainLong(first + offset)) {
        if (offset > previous + 1) gaps += ((previous + 1, offset))
        previous = offset
      }
      val kept = gaps.sortBy { case (start, end) => start - end }
        .take(MaxScanRanges - 1)
      // Only push when at least a quarter of the span can still be skipped.
      if (kept.map { case (start, end) => end - start }.sum * 4 >= span) {
        val intervals = mutable.ArrayBuffer.empty[(Long, Long)]
        var start = lo
        kept.sortBy(_._1).foreach { case (from, until) =>
          val end = if (from == 1) firstMax else ((first + from) << shift) - 1
          intervals += ((start, end))
          start = if (until == span - 1) lastMin else (first + until) << shift
        }
        intervals += ((start, hi))
        intervals.toSeq
      } else {
        Nil
      }
    }
    BroadcastKeyDomain(count, lo, hi, exact, dense, ranges)
  }
}
