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

package com.nvidia.spark.rapids

import java.math.{BigDecimal => JBigDecimal, BigInteger => JBigInteger}
import java.time.LocalDate
import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.language.existentials
import scala.util.control.NonFatal

import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.VersionParser
import org.apache.parquet.column.impl.ColumnReaderImpl
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.io.api.{Binary, PrimitiveConverter}

import org.apache.spark.internal.Logging
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.TableIdentifier
import org.apache.spark.sql.catalyst.catalog.{CatalogColumnStat, CatalogStatistics, CatalogStorageFormat, CatalogTable, CatalogTableType}
import org.apache.spark.sql.catalyst.expressions.SubqueryExpression
import org.apache.spark.sql.catalyst.plans.logical.{LogicalPlan, SubqueryAlias}
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types._

/**
 * Populates exact row counts and column-level CBO statistics from Parquet file footers and a
 * bounded first-row-group dictionary/value sketch onto `LogicalRelation` nodes created via
 * `spark.read.parquet(...)` (temp views without Hive metastore `ANALYZE TABLE` metadata) when
 * `spark.sql.cbo.enabled=true`.
 */
case class ParquetFooterStatsRule(session: SparkSession)
  extends Rule[LogicalPlan] with Logging {

  import ParquetFooterStatsRule._

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (!session.sessionState.conf.cboEnabled || plan.isStreaming) {
      plan
    } else {
      enrichPlan(plan, None)
    }
  }

  private def enrichPlan(plan: LogicalPlan, aliasHint: Option[String]): LogicalPlan = {
    val withSubs = if (plan.containsPattern(PLAN_EXPRESSION)) {
      plan.transformExpressions {
        case sub: SubqueryExpression =>
          sub.withNewPlan(enrichPlan(sub.plan, None))
      }
    } else {
      plan
    }
    withSubs match {
      case sa @ SubqueryAlias(ident, child) =>
        val updatedChild = enrichPlan(child, Some(ident.name))
        if (updatedChild eq child) sa else sa.copy(child = updatedChild)
      case lr: LogicalRelation
          if lr.resolved && lr.catalogTable.flatMap(_.stats.flatMap(_.rowCount)).isEmpty =>
        lr.relation match {
          case fs: HadoopFsRelation if fs.fileFormat.isInstanceOf[ParquetFileFormat] =>
            getOrComputeStats(session, fs) match {
              case Some(stats) =>
                val tblName = lr.catalogTable.map(_.identifier)
                  .orElse(aliasHint.map(TableIdentifier(_)))
                  .getOrElse {
                    val leaf = fs.location.rootPaths.headOption
                      .map(_.getName).filter(_.nonEmpty).getOrElse("parquet_relation")
                    TableIdentifier(leaf)
                  }
                val newTable = lr.catalogTable match {
                  case Some(existing) => existing.copy(stats = Some(stats))
                  case None =>
                    CatalogTable(
                      identifier = tblName,
                      tableType = CatalogTableType.EXTERNAL,
                      storage = CatalogStorageFormat.empty,
                      schema = fs.dataSchema,
                      provider = Some("parquet"),
                      stats = Some(stats))
                }
                lr.copy(catalogTable = Some(newTable))
              case None =>
                lr
            }
          case _ =>
            lr
        }
      case other =>
        var changed = false
        val newChildren = other.children.map { c =>
          val nc = enrichPlan(c, None)
          if (nc ne c) {
            changed = true
          }
          nc
        }
        if (changed) other.withNewChildren(newChildren) else other
    }
  }
}

object ParquetFooterStatsRule extends Logging {
  private val MAX_FOOTER_FILES: Int = 256
  private val MAX_SAMPLE_VALUES: Int = 16384
  private val LOW_CARDINALITY_RATIO_DIVISOR: Int = 4
  private val HIGH_CARDINALITY_RUN_RATIO: Double = 0.85

  private val statsCache = new ConcurrentHashMap[String, CatalogStatistics]()
  private val boundsCache = new ConcurrentHashMap[(String, String), Option[(Long, Long)]]()

  def lookupLongBounds(fs: HadoopFsRelation, colName: String): Option[(Long, Long)] = {
    val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
    if (rootKey.isEmpty) {
      None
    } else {
      val cacheKey = (rootKey, colName)
      val cached = boundsCache.get(cacheKey)
      if (cached != null) {
        cached
      } else {
        val computed = for {
          stats <- getOrComputeStats(fs.sparkSession, fs)
          dt <- fs.dataSchema.fields.find(_.name == colName).map(_.dataType)
          cs <- stats.colStats.get(colName)
          minStr <- cs.min
          maxStr <- cs.max
          bounds <- parseLongBounds(dt, minStr, maxStr)
        } yield bounds
        boundsCache.putIfAbsent(cacheKey, computed)
        computed
      }
    }
  }

  private def parseLongBounds(
      dt: DataType,
      minStr: String,
      maxStr: String): Option[(Long, Long)] = {
    try {
      dt match {
        case ByteType | ShortType | IntegerType | LongType =>
          Some((minStr.toLong, maxStr.toLong))
        case DateType =>
          Some((LocalDate.parse(minStr).toEpochDay, LocalDate.parse(maxStr).toEpochDay))
        case _ =>
          None
      }
    } catch {
      case NonFatal(_) => None
    }
  }

  private final class ColAcc(val field: StructField) {
    var nulls: Long = 0L
    var uncompressedBytes: Long = 0L
    var hasMinMax: Boolean = false
    var minLong: Long = Long.MaxValue
    var maxLong: Long = Long.MinValue
    var minDouble: Double = Double.PositiveInfinity
    var maxDouble: Double = Double.NegativeInfinity
    var minDecimal: JBigDecimal = _
    var maxDecimal: JBigDecimal = _
    var sampleTotal: Int = 0
    var sampleDistinct: Int = 0
  }

  private def getOrComputeStats(
      session: SparkSession,
      fs: HadoopFsRelation): Option[CatalogStatistics] = {
    val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
    if (rootKey.isEmpty) {
      None
    } else {
      val cached = statsCache.get(rootKey)
      if (cached != null) {
        Some(cached)
      } else {
        try {
          val hadoopConf = session.sessionState.newHadoopConfWithOptions(fs.options)
          val computed = computeStatsFromParquet(hadoopConf, fs)
          computed.foreach(s => statsCache.putIfAbsent(rootKey, s))
          computed
        } catch {
          case NonFatal(e) =>
            logWarning(s"Failed to derive Parquet footer stats for $rootKey", e)
            None
        }
      }
    }
  }

  private def computeStatsFromParquet(
      hadoopConf: Configuration,
      fs: HadoopFsRelation): Option[CatalogStatistics] = {
    val allFiles = fs.location.inputFiles
    if (allFiles.isEmpty) {
      Some(CatalogStatistics(BigInt(0), Some(BigInt(0)), Map.empty))
    } else {
      val selectedFiles = if (allFiles.length <= MAX_FOOTER_FILES) {
        allFiles.toSeq
      } else {
        val step = allFiles.length.toDouble / MAX_FOOTER_FILES
        (0 until MAX_FOOTER_FILES).map { i =>
          allFiles(math.min(allFiles.length - 1, (i * step).toInt))
        }
      }
      val scaleFiles: Double = allFiles.length.toDouble / selectedFiles.size.toDouble
      val fieldsByName = fs.dataSchema.fields.map(f => f.name -> new ColAcc(f)).toMap

      val footerList = new java.util.concurrent.ConcurrentLinkedQueue[
        (Path, org.apache.parquet.hadoop.metadata.ParquetMetadata)]()
      java.util.Arrays.stream(selectedFiles.toArray[String]).parallel().forEach(
        new java.util.function.Consumer[String] {
          override def accept(uri: String): Unit = {
            try {
              val p = new Path(uri)
              val inputFile = HadoopInputFile.fromPath(p, hadoopConf)
              Arm.withResource(ParquetFileReader.open(inputFile)) { r =>
                footerList.add((p, r.getFooter))
              }
            } catch {
              case NonFatal(_) =>
            }
          }
        })
      val footers = footerList.asScala.toSeq

      if (footers.isEmpty) {
        None
      } else {
        var sampledRows = 0L
        footers.foreach { case (_, footer) =>
          footer.getBlocks.asScala.foreach { block =>
            sampledRows += block.getRowCount
            block.getColumns.asScala.foreach { colMeta =>
              val pathArr = colMeta.getPath.toArray
              if (pathArr.length == 1) {
                fieldsByName.get(pathArr(0)).foreach { acc =>
                  acc.uncompressedBytes += math.max(0L, colMeta.getTotalUncompressedSize)
                  val st = colMeta.getStatistics
                  if (st != null) {
                    if (st.isNumNullsSet) {
                      acc.nulls += math.max(0L, st.getNumNulls)
                    }
                    if (!st.isEmpty && st.hasNonNullValue) {
                      updateMinMax(acc, st)
                    }
                  }
                }
              }
            }
          }
        }

        val totalRowsLong = math.max(sampledRows, math.round(sampledRows * scaleFiles))
        val totalRows = BigInt(totalRowsLong)

        // Sample dictionary size or first MAX_SAMPLE_VALUES values from the first non-empty file
        sampleFirstRowGroup(hadoopConf, footers.head._1, fieldsByName)

        var rowWidthSum = 8L
        val colStatsMap = mutable.HashMap.empty[String, CatalogColumnStat]
        fieldsByName.foreach { case (colName, acc) =>
          val dt = acc.field.dataType
          val scaledNulls = BigInt(math.min(totalRowsLong, math.round(acc.nulls * scaleFiles)))
          val nonNullRows = (totalRows - scaledNulls).max(BigInt(0))
          val (avgLen, maxLen) = computeLengths(dt, acc.uncompressedBytes, sampledRows)
          rowWidthSum += avgLen

          val (minStr, maxStr) = formatMinMax(dt, acc, nonNullRows)
          val ndv: BigInt = if (nonNullRows <= 0) {
            BigInt(0)
          } else {
            estimateNdv(dt, acc, totalRowsLong, nonNullRows)
          }
          val clampedNdv = if (nonNullRows <= 0) {
            BigInt(0)
          } else {
            ndv.max(BigInt(1)).min(nonNullRows)
          }
          colStatsMap.put(
            colName,
            CatalogColumnStat(
              distinctCount = Some(clampedNdv),
              min = minStr,
              max = maxStr,
              nullCount = Some(scaledNulls),
              avgLen = Some(avgLen),
              maxLen = Some(maxLen)))
        }

        val estBytes = (totalRows * BigInt(rowWidthSum)).max(BigInt(fs.location.sizeInBytes))
        Some(CatalogStatistics(
          sizeInBytes = estBytes,
          rowCount = Some(totalRows),
          colStats = colStatsMap.toMap))
      }
    }
  }

  private def updateMinMax(
      acc: ColAcc,
      st: org.apache.parquet.column.statistics.Statistics[_]): Unit = {
    acc.field.dataType match {
      case ByteType | ShortType | IntegerType | DateType =>
        val vMin = st.genericGetMin match {
          case n: Number => Some(n.longValue())
          case _ => None
        }
        val vMax = st.genericGetMax match {
          case n: Number => Some(n.longValue())
          case _ => None
        }
        for (lo <- vMin; hi <- vMax) {
          acc.hasMinMax = true
          acc.minLong = math.min(acc.minLong, lo)
          acc.maxLong = math.max(acc.maxLong, hi)
        }
      case LongType =>
        val vMin = st.genericGetMin match {
          case n: Number => Some(n.longValue())
          case _ => None
        }
        val vMax = st.genericGetMax match {
          case n: Number => Some(n.longValue())
          case _ => None
        }
        for (lo <- vMin; hi <- vMax) {
          acc.hasMinMax = true
          acc.minLong = math.min(acc.minLong, lo)
          acc.maxLong = math.max(acc.maxLong, hi)
        }
      case FloatType | DoubleType =>
        val vMin = st.genericGetMin match {
          case n: Number => Some(n.doubleValue())
          case _ => None
        }
        val vMax = st.genericGetMax match {
          case n: Number => Some(n.doubleValue())
          case _ => None
        }
        for (lo <- vMin; hi <- vMax if !lo.isNaN && !hi.isNaN) {
          acc.hasMinMax = true
          acc.minDouble = math.min(acc.minDouble, lo)
          acc.maxDouble = math.max(acc.maxDouble, hi)
        }
      case dec: DecimalType =>
        val loOpt = extractDecimal(st.genericGetMin, dec.scale)
        val hiOpt = extractDecimal(st.genericGetMax, dec.scale)
        for (lo <- loOpt; hi <- hiOpt) {
          if (!acc.hasMinMax) {
            acc.hasMinMax = true
            acc.minDecimal = lo
            acc.maxDecimal = hi
          } else {
            if (lo.compareTo(acc.minDecimal) < 0) acc.minDecimal = lo
            if (hi.compareTo(acc.maxDecimal) > 0) acc.maxDecimal = hi
          }
        }
      case _ =>
    }
  }

  private def extractDecimal(raw: Any, scale: Int): Option[JBigDecimal] = raw match {
    case n: java.lang.Long => Some(JBigDecimal.valueOf(n.longValue(), scale))
    case n: java.lang.Integer => Some(JBigDecimal.valueOf(n.longValue(), scale))
    case b: Binary =>
      val bytes = b.getBytes
      if (bytes != null && bytes.nonEmpty) {
        Some(new JBigDecimal(new JBigInteger(bytes), scale))
      } else {
        None
      }
    case _ => None
  }

  private def sampleFirstRowGroup(
      hadoopConf: Configuration,
      firstPath: Path,
      fieldsByName: Map[String, ColAcc]): Unit = {
    try {
      val inputFile = HadoopInputFile.fromPath(firstPath, hadoopConf)
      Arm.withResource(ParquetFileReader.open(inputFile)) { reader =>
        val schema = reader.getFooter.getFileMetaData.getSchema
        val createdBy = VersionParser.parse(reader.getFooter.getFileMetaData.getCreatedBy)
        val pages = reader.readNextRowGroup()
        if (pages != null) {
          val rgRows = pages.getRowCount
          val limit = math.min(rgRows, MAX_SAMPLE_VALUES.toLong).toInt
          schema.getColumns.asScala.foreach { colDesc =>
            val pathArr = colDesc.getPath
            if (pathArr.length == 1) {
              fieldsByName.get(pathArr(0)).foreach { acc =>
                try {
                  val pageReader = pages.getPageReader(colDesc)
                  if (pageReader != null) {
                    val seen = new java.util.HashSet[Long](1024)
                    var nonNull = 0
                    val conv = new PrimitiveConverter {
                      override def addInt(value: Int): Unit = {
                        nonNull += 1
                        seen.add(value.toLong)
                      }
                      override def addLong(value: Long): Unit = {
                        nonNull += 1
                        seen.add(value)
                      }
                      override def addDouble(value: Double): Unit = {
                        nonNull += 1
                        seen.add(java.lang.Double.doubleToRawLongBits(value))
                      }
                      override def addFloat(value: Float): Unit = {
                        nonNull += 1
                        seen.add(java.lang.Float.floatToIntBits(value).toLong)
                      }
                      override def addBoolean(value: Boolean): Unit = {
                        nonNull += 1
                        seen.add(if (value) 1L else 0L)
                      }
                      override def addBinary(value: Binary): Unit = {
                        nonNull += 1
                        val bytes = value.getBytes
                        var h = 1125899906842597L
                        var idx = 0
                        while (idx < bytes.length) {
                          h = 31L * h + (bytes(idx) & 0xffL)
                          idx += 1
                        }
                        seen.add(h)
                      }
                    }
                    val cr = new ColumnReaderImpl(colDesc, pageReader, conv, createdBy)
                    val maxDef = colDesc.getMaxDefinitionLevel
                    var r = 0
                    while (r < limit) {
                      if (cr.getCurrentDefinitionLevel == maxDef) {
                        cr.writeCurrentValueToConverter()
                      }
                      cr.consume()
                      r += 1
                    }
                    acc.sampleTotal = nonNull
                    acc.sampleDistinct = seen.size()
                  }
                } catch {
                  case NonFatal(_) =>
                }
              }
            }
          }
        }
      }
    } catch {
      case NonFatal(_) =>
    }
  }

  private def computeLengths(
      dt: DataType,
      uncompressedBytes: Long,
      sampledRows: Long): (Long, Long) = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | DateType | FloatType |
         LongType | DoubleType | TimestampType | _: DecimalType =>
      val s = math.max(1L, dt.defaultSize.toLong)
      (s, s)
    case StringType | BinaryType =>
      val avg = if (sampledRows > 0 && uncompressedBytes > 0) {
        math.max(1L, math.min(4096L, uncompressedBytes / sampledRows))
      } else {
        math.max(1L, dt.defaultSize.toLong)
      }
      (avg, math.max(avg, avg * 2L))
    case _ =>
      val s = math.max(1L, dt.defaultSize.toLong)
      (s, s)
  }

  private def formatMinMax(
      dt: DataType,
      acc: ColAcc,
      nonNullRows: BigInt): (Option[String], Option[String]) = {
    if (!acc.hasMinMax || nonNullRows <= 0) {
      (None, None)
    } else {
      dt match {
        case ByteType | ShortType | IntegerType | LongType =>
          (Some(acc.minLong.toString), Some(acc.maxLong.toString))
        case DateType =>
          (Some(LocalDate.ofEpochDay(acc.minLong).toString),
           Some(LocalDate.ofEpochDay(acc.maxLong).toString))
        case FloatType | DoubleType =>
          (Some(acc.minDouble.toString), Some(acc.maxDouble.toString))
        case _: DecimalType if acc.minDecimal != null && acc.maxDecimal != null =>
          (Some(acc.minDecimal.toPlainString), Some(acc.maxDecimal.toPlainString))
        case _ =>
          (None, None)
      }
    }
  }

  private def estimateNdv(
      dt: DataType,
      acc: ColAcc,
      totalRowsLong: Long,
      nonNullRows: BigInt): BigInt = {
    dt match {
      case BooleanType =>
        BigInt(math.max(1, acc.sampleDistinct).min(2))
      case ByteType | ShortType | IntegerType | LongType | DateType if acc.hasMinMax =>
        val span = (BigInt(acc.maxLong) - BigInt(acc.minLong) + BigInt(1)).max(BigInt(1))
        if (acc.sampleTotal > 0 && totalRowsLong <= acc.sampleTotal.toLong) {
          BigInt(acc.sampleDistinct)
        } else if (span <= nonNullRows &&
            acc.sampleTotal > 0 &&
            acc.sampleDistinct.toDouble < acc.sampleTotal.toDouble * HIGH_CARDINALITY_RUN_RATIO &&
            span > BigInt(acc.sampleTotal)) {
          // Clustered foreign key (e.g. `l_orderkey` with ~4 lineitems per order) or uniform FK:
          // if span <= nonNullRows / 2 (e.g. `l_partkey` 200M, `l_suppkey` 10M, `o_custkey` 150M),
          // `span` itself is the exact domain cardinality; if `span >= nonNullRows / 2` (sparse PK
          // like `l_orderkey` 1..6B with 1.5B orders), scale by local run multiplicity!
          if (span * 2 <= nonNullRows) {
            span
          } else {
            val ratio = acc.sampleDistinct.toDouble / acc.sampleTotal.toDouble
            BigInt(math.max(1L, math.round(nonNullRows.toDouble * ratio))).min(span)
          }
        } else {
          span.min(nonNullRows)
        }
      case _ =>
        if (acc.sampleTotal <= 0) {
          nonNullRows
        } else if (totalRowsLong <= acc.sampleTotal.toLong) {
          BigInt(acc.sampleDistinct)
        } else if (acc.sampleDistinct * LOW_CARDINALITY_RATIO_DIVISOR < acc.sampleTotal) {
          BigInt(acc.sampleDistinct)
        } else {
          val ratio = acc.sampleDistinct.toDouble / acc.sampleTotal.toDouble
          BigInt(math.max(acc.sampleDistinct.toLong, math.round(nonNullRows.toDouble * ratio)))
        }
    }
  }
}
