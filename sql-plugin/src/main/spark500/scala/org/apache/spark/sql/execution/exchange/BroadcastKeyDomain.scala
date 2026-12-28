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

import org.apache.spark.sql.catalyst.expressions.{And, Attribute, EqualTo, Expression, GreaterThanOrEqual, LessThanOrEqual, Literal}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnVector
import org.apache.spark.util.sketch.BloomFilter

private[sql] final case class BroadcastKeyDomain(
    nonNullCount: Int,
    minLong: Long,
    maxLong: Long,
    exactSmallValues: Option[Seq[Long]],
    isDenseRange: Boolean,
    scanRanges: Seq[(Long, Long)],
    runs: Seq[(Long, Long)] = Nil,
    labels: Option[RapidsPipelinedExchangeUtils.LabelSplit] = None) {
  def unique: Boolean = if (isDenseRange) {
    maxLong - minLong == nonNullCount.toLong - 1L
  } else {
    exactSmallValues.exists(_.size == nonNullCount) ||
      (runs.nonEmpty && runs.map { case (lo, hi) => hi - lo + 1L }.sum == nonNullCount)
  }

  // The scan and the proof for join removal must use the same exact predicate.
  def sparsePredicate(key: Attribute): Option[Expression] = {
    import org.apache.spark.sql.catalyst.expressions.{In, Or}
    def lit(v: Long): Literal =
        RapidsPipelinedExchangeUtils.toIntegralOrDateLiteral(v, key.dataType)
    if (runs.nonEmpty) {
      Some(runs.map[Expression] {
        case (lo, hi) if lo == hi => EqualTo(key, lit(lo))
        case (lo, hi) => And(GreaterThanOrEqual(key, lit(lo)), LessThanOrEqual(key, lit(hi)))
      }.reduceLeft(Or))
    } else {
      exactSmallValues.filter(_.nonEmpty).map(values => In(key, values.map(lit)))
    }
  }
}

private[sql] object BroadcastKeyDomain {
  private val MaxExactValues = 32
  private[exchange] val MaxDistinctValues = 4096
  private val MaxScanRanges = 8
  private val PrefixBits = 8

  // Rank gaps by missing keys, including gaps between adjacent Bloom prefixes.
  // The input is sorted and disjoint, with one interval per exact key or cluster.
  private def compactRanges(
      ranges: IndexedSeq[(Long, Long)],
      budget: Int): Seq[(Long, Long)] = {
    // Signed endpoints can be more than Long.MaxValue apart.
    val gaps = (1 until ranges.length).flatMap { i =>
      val missing = BigInt(ranges(i)._1) - ranges(i - 1)._2 - 1
      Option.when(missing > 0)((missing, i))
    }
    val kept = gaps.sortBy(-_._1).take(budget - 1)
    // Only push when at least a quarter of the span can be skipped.
    if (kept.map(_._1).sum * 4 < BigInt(ranges.last._2) - ranges.head._1 + 1) {
      Nil
    } else {
      val cuts = kept.map(_._2).sorted
      (0 +: cuts).zip(cuts :+ ranges.length).map { case (start, end) =>
        (ranges(start)._1, ranges(end - 1)._2)
      }
    }
  }

  // Two distant clusters can share one prefix when the build has extreme
  // keys on both sides. Track the gap at the highest bit that varies within
  // the prefix. When that bit changes, all previous keys lie on one side.
  private final class HalfBounds {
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

  // An additional cluster can straddle the highest differing bit and hide a
  // large gap in either half. Keep one more split per half, without another
  // pass over the broadcast or increasing the scan predicate budget.
  private final class PrefixBounds {
    private var left = new HalfBounds
    private var right = new HalfBounds
    private var split = 0L

    def nonEmpty: Boolean = left.min <= left.max

    def add(v: Long): Unit = {
      val bit = if (nonEmpty) java.lang.Long.highestOneBit(left.min ^ v) else 0L
      if (bit > split) {
        // The previous halves now form one half. The old split is still
        // its highest differing bit, so only the right endpoints are needed.
        if (split != 0) {
          left.add(right.min)
          left.add(right.max)
        }
        split = bit
        if (v < left.min) {
          right = left
          left = new HalfBounds
        } else {
          right = new HalfBounds
        }
      }
      if ((v & split) == 0) left.add(v) else right.add(v)
    }

    def ranges: Seq[(Long, Long)] =
      if (split == 0) left.ranges else left.ranges ++ right.ranges
  }

  // Different partitions may extend the same run from either end. Check
  // ordering before adding or subtracting one at signed key boundaries.
  private final class Run(var low: Long, var high: Long) {
    def include(v: Long): Boolean = {
      if (v < low && v + 1 == low) low = v
      if (v > high && v - 1 == high) high = v
      low <= v && v <= high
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
    val tableCap = 16384
    val tableMask = tableCap - 1
    val distinctKeys = new Array[Long](tableCap)
    val distinctUsed = new java.util.BitSet(tableCap)
    var distinctSize = 0
    def addDistinct(v: Long): Unit = if (distinctSize <= MaxDistinctValues) {
      var mix = v * 0x9e3779b97f4a7c15L
      mix ^= (mix >>> 32)
      var slot = mix.toInt & tableMask
      var present = false
      while (distinctUsed.get(slot) && !present) {
        if (distinctKeys(slot) == v) {
          present = true
        } else {
          slot = (slot + 1) & tableMask
        }
      }
      if (!present) {
        distinctUsed.set(slot)
        distinctKeys(slot) = v
        distinctSize += 1
      }
    }
    def collectDistinctArray(): Array[Long] = {
      val arr = new Array[Long](distinctSize)
      var idx = 0
      var s = distinctUsed.nextSetBit(0)
      while (s >= 0) {
        arr(idx) = distinctKeys(s)
        idx += 1
        s = distinctUsed.nextSetBit(s + 1)
      }
      arr
    }
    // Clustered input can have many distinct keys but very few contiguous
    // runs. Save those runs during the first pass, even if partitions arrive
    // out of order. Stop tracking as soon as the scan budget is exhausted.
    val runs = mutable.ArrayBuffer.empty[Run]
    def visit(f: Long => Unit): Unit = {
      var i = 0
      while (i < rows) {
        if (!col.isNullAt(i)) f(value(i))
        i += 1
      }
    }
    visit { v =>
      if (runs.size <= MaxScanRanges) {
        // Try the most recent run first for sorted input. A ninth disjoint
        // run tells the second pass to use Bloom prefixes instead.
        var i = runs.size - 1
        while (i >= 0 && !runs(i).include(v)) i -= 1
        if (i < 0) runs += new Run(v, v)
      }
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
      addDistinct(v)
    }
    val complete = distinctSize <= MaxDistinctValues
    val sortedDistinct: Array[Long] = if (complete && distinctSize > 0) {
      val arr = collectDistinctArray()
      java.util.Arrays.sort(arr)
      arr
    } else {
      Array.emptyLongArray
    }
    val exact = if (distinctSize <= MaxExactValues) Some(sortedDistinct.toSeq) else None
    val dense = count > 0 && complete && BigInt(hi) - lo + 1 == distinctSize
    val ranges = if (dense || exact.isDefined) {
      Nil
    } else if (complete) {
      compactRanges(sortedDistinct.iterator.map(k => (k, k)).toIndexedSeq, MaxScanRanges)
    } else if (runs.size <= MaxScanRanges) {
      // Partitions may repeat or overlap a previous run. Merge their union
      // before ranking gaps, retaining the outer endpoint for nested runs.
      // These intervals only prune scans and never imply join uniqueness.
      val sorted = runs.map(r => (r.low, r.high)).sortBy(_._1)
      val merged = sorted.foldLeft(Vector.empty[(Long, Long)]) {
        case (acc, (low, high)) if acc.nonEmpty && low <= acc.last._2 =>
          acc.init :+ (acc.last._1, math.max(acc.last._2, high))
        case (acc, run) => acc :+ run
      }
      compactRanges(merged, MaxScanRanges)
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
      val occupied = (0 until span).flatMap { offset =>
        val prefix = first + offset
        val bucket = bounds(offset)
        if (!bloom.mightContainLong(prefix)) {
          Nil
        } else if (bucket.nonEmpty) {
          bucket.ranges
        } else {
          // Keep a false positive at full width. The first and last prefixes
          // contain real keys, so the next boundary cannot overflow here.
          Seq((prefix << shift, ((prefix + 1) << shift) - 1))
        }
      }
      val budget = MaxScanRanges - leftEdge.size - rightEdge.size
      val compact = compactRanges(occupied, budget)
      val interior = if (compact.isEmpty && budget < MaxScanRanges) {
        Seq((lower, upper))
      } else {
        compact
      }
      leftEdge.toSeq ++ interior ++ rightEdge
    }
    // Only the complete distinct set can prove exact row membership.
    val exactRuns = if (complete && !dense && exact.isEmpty) {
      RapidsPipelinedExchangeUtils.compactBroadcastRuns(sortedDistinct.toSeq)
    } else {
      Nil
    }
    BroadcastKeyDomain(count, lo, hi, exact, dense, ranges, exactRuns)
  }
}
