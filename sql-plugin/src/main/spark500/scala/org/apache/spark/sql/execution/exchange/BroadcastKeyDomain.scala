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

  // When all distinct keys fit in memory, split on actual gaps. A cluster of
  // distant outliers can otherwise put all useful keys in one Bloom prefix.
  private def compactRanges(keys: Array[Long]): Seq[(Long, Long)] = {
    java.util.Arrays.sort(keys)
    // Signed endpoints can be more than Long.MaxValue apart.
    val gaps = (1 until keys.length).flatMap { i =>
      val missing = BigInt(keys(i)) - keys(i - 1) - 1
      Option.when(missing > 0)((missing, i))
    }
    val kept = gaps.sortBy(-_._1).take(MaxScanRanges - 1)
    // Apply the same quarter-span threshold as for prefix pruning.
    if (kept.map(_._1).sum * 4 < BigInt(keys.last) - keys.head + 1) {
      Nil
    } else {
      val cuts = kept.map(_._2).sorted
      (0 +: cuts).zip(cuts :+ keys.length).map { case (start, end) =>
        (keys(start), keys(end - 1))
      }
    }
  }

  // Two distant clusters can share one prefix when the build has extreme
  // keys on both sides. Track the gap at the highest bit that varies within
  // the prefix. When that bit changes, all previous keys lie on one side.
  private final class PrefixBounds {
    var min = Long.MaxValue
    var max = Long.MinValue
    private var split = 0L
    private var leftMax = Long.MinValue
    private var rightMin = Long.MaxValue

    def add(v: Long): Unit = {
      // A prefix never crosses the sign bit, so the mask is non-negative.
      if (min <= max) {
        val bit = java.lang.Long.highestOneBit(min ^ v)
        if (bit > split) {
          split = bit
          leftMax = if (v < min) v else max
          rightMin = if (v < min) min else v
        } else if ((v & split) == 0) {
          leftMax = math.max(leftMax, v)
        } else {
          rightMin = math.min(rightMin, v)
        }
      }
      min = math.min(min, v)
      max = math.max(max, v)
    }

    def ranges: Seq[(Long, Long)] = {
      // Prefix widths are bounded by 2^(64 - PrefixBits).
      if (split != 0 && (rightMin - leftMax - 1) * 4 >= max - min + 1) {
        Seq((min, leftMax), (rightMin, max))
      } else {
        Seq((min, max))
      }
    }
  }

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
    var secondLo = Long.MaxValue
    var secondHi = Long.MinValue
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
      if (v < lo) {
        secondLo = lo
        lo = v
      } else if (v > lo && v < secondLo) {
        secondLo = v
      }
      if (v > hi) {
        secondHi = hi
        hi = v
      } else if (v < hi && v > secondHi) {
        secondHi = v
      }
      if (distinct.size <= MaxDistinctValues) distinct.add(v)
    }
    val complete = distinct.size <= MaxDistinctValues
    val exact = if (distinct.size <= MaxExactValues) Some(distinct.toSeq.sorted) else None
    val dense = count > 0 && complete && BigInt(hi) - lo + 1 == distinct.size
    val ranges = if (dense || exact.isDefined) {
      Nil
    } else if (complete) {
      compactRanges(distinct.toArray)
    } else {
      // An isolated extreme can force multiple clusters into a single prefix.
      // Reserve a singleton for each gap exceeding a quarter of the total span
      // and spend the same Bloom budget on the remaining keys.
      val quarter = (BigInt(hi) - lo) / 4
      val lower = if (BigInt(secondLo) - lo > quarter) secondLo else lo
      val upper = if (BigInt(hi) - secondHi > quarter) secondHi else hi
      val leftEdge = Option.when(lower != lo)((lo, lo))
      val rightEdge = Option.when(upper != hi)((hi, hi))
      // Bloom-filter aligned key prefixes. A negative rules out a whole interval,
      // so the Parquet reader only needs ordinary range predicates. False positives
      // only widen the scan. Never use these ranges to prove join elimination.
      val shift = math.max(0, (BigInt(upper) - lower).bitLength - PrefixBits)
      val first = lower >> shift
      val last = upper >> shift
      val span = (last - first).toInt + 1
      val bloom = BloomFilter.create(span, 0.001)
      // Outliers on both sides can make even an interior prefix wider than the
      // probe table. Track its observed bounds in the same pass. Alignment adds
      // at most one extra bucket beyond the 2^PrefixBits limit.
      val bounds = Array.fill(span)(new PrefixBounds)
      def insert(v: Long): Unit = if (v >= lower && v <= upper) {
        val prefix = v >> shift
        bloom.putLong(prefix)
        bounds((prefix - first).toInt).add(v)
      }
      visit(insert)
      // Retain the largest gaps even when a few isolated prefixes fragment a
      // cluster. Work in offsets so neither the gap size nor a signed endpoint
      // can overflow. Both endpoints are present in the Bloom filter.
      val gaps = mutable.ArrayBuffer.empty[(Int, Int)]
      var previous = 0
      for (offset <- 1 until span if bloom.mightContainLong(first + offset)) {
        if (offset > previous + 1) gaps += ((previous + 1, offset))
        previous = offset
      }
      val kept = gaps.sortBy { case (start, end) => start - end }
        .take(MaxScanRanges - leftEdge.size - rightEdge.size - 1)
      // Only push when at least a quarter of the span can still be skipped.
      val interior = if (kept.map { case (start, end) => end - start }.sum * 4 >= span) {
        val intervals = mutable.ArrayBuffer.empty[(Long, Long)]
        var start = lower
        kept.sortBy(_._1).foreach { case (from, until) =>
          // Leave a Bloom false positive at its full prefix width.
          val left = bounds(from - 1)
          val right = bounds(until)
          val end = if (left.min <= left.max) left.max
            else ((first + from) << shift) - 1
          intervals += ((start, end))
          start = if (right.min <= right.max) right.min
            else (first + until) << shift
        }
        intervals += ((start, upper))
        // Spend only unused range slots on gaps within a single prefix.
        var spare = MaxScanRanges - leftEdge.size - rightEdge.size - intervals.size
        intervals.toSeq.flatMap { case range @ (l, h) =>
          if (spare > 0 && (l >> shift) == (h >> shift)) {
            val bucket = bounds(((l >> shift) - first).toInt)
            if (bucket.min <= bucket.max) {
              val parts = bucket.ranges
              spare -= parts.size - 1
              parts
            } else Seq(range)
          } else Seq(range)
        }
      } else if (leftEdge.isDefined || rightEdge.isDefined) {
        Seq((lower, upper))
      } else {
        Nil
      }
      leftEdge.toSeq ++ interior ++ rightEdge
    }
    BroadcastKeyDomain(count, lo, hi, exact, dense, ranges)
  }
}
