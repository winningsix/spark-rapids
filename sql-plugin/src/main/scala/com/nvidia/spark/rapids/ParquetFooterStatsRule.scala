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

import java.io.ByteArrayOutputStream
import java.math.{BigDecimal => JBigDecimal, BigInteger => JBigInteger}
import java.nio.{ByteBuffer, ByteOrder}
import java.time.LocalDate
import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.language.existentials
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.shims.parquet.{GpuParquetUtilsShims, ParquetKeyReaderFactory}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.VersionParser
import org.apache.parquet.bytes.{BytesInput, BytesUtils}
import org.apache.parquet.column.Encoding
import org.apache.parquet.column.impl.ColumnReaderImpl
import org.apache.parquet.column.page.{DataPage, DataPageV1, DictionaryPage, PageReader}
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.io.api.{Binary, PrimitiveConverter}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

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
    if (plan.isStreaming) {
      plan
    } else {
      maybeWarmSessionPlanningAsync(session)
      val seen = enrichFixedPointCache.get()
      if (seen.containsKey(plan)) {
        plan
      } else if (!session.sessionState.conf.cboEnabled) {
        if (seen.size() >= 64) seen.clear()
        seen.put(plan, java.lang.Boolean.TRUE)
        prewarmPlanRelationsAsync(session, plan)
        plan
      } else {
        prewarmInnerRelationsAsync(session, plan)
        val res = enrichPlan(plan, None)
        if (seen.size() >= 64) seen.clear()
        seen.put(res, java.lang.Boolean.TRUE)
        res
      }
    }
  }

  private def enrichPlan(plan: LogicalPlan, aliasHint: Option[String]): LogicalPlan = {
    val withSubs = if (plan.containsPattern(PLAN_EXPRESSION)) {
      plan.transformExpressions {
        case sub: SubqueryExpression =>
          val np = enrichPlan(sub.plan, None)
          if (np eq sub.plan) sub else sub.withNewPlan(np)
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
  private val MAX_FOOTER_FILES: Int = 32
  private val MAX_SAMPLE_VALUES: Int = 16384
  private val LOW_CARDINALITY_RATIO_DIVISOR: Int = 4
  private val HIGH_CARDINALITY_RUN_RATIO: Double = 0.85

  private val enrichFixedPointCache =
    ThreadLocal.withInitial[java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean]](
      () => new java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean](64))
  private val statsCache = new ConcurrentHashMap[String, CatalogStatistics]()
  private val unfilteredFooterCache =
    new ConcurrentHashMap[String, org.apache.parquet.hadoop.metadata.ParquetMetadata]()
  private val boundsCache = new ConcurrentHashMap[(String, String), Option[(Long, Long)]]()
  private val denseUniqueRangeCache =
    new ConcurrentHashMap[(String, String), Option[(Long, Long)]]()
  private val verifiedUniqueColCache =
    new ConcurrentHashMap[(String, String), java.lang.Boolean]()
  private val nonUniqueSampleCols =
    new ConcurrentHashMap[(String, String), java.lang.Boolean]()
  private val zeroNullColCache =
    new ConcurrentHashMap[(String, String), java.lang.Boolean]()
  private val disjointColCache =
    new ConcurrentHashMap[(String, String, DataType), java.lang.Boolean]()
  private val inFlightStats =
    new ConcurrentHashMap[String,
      java.util.concurrent.CompletableFuture[Option[CatalogStatistics]]]()
  private val inFlightDenseUnique =
    new ConcurrentHashMap[(String, String),
      java.util.concurrent.CompletableFuture[Option[(Long, Long)]]]()
  private val inFlightGenUnique =
    new ConcurrentHashMap[(String, String),
      java.util.concurrent.CompletableFuture[java.lang.Boolean]]()
  private val prewarmSubmittedRoots =
    new ConcurrentHashMap[String, java.lang.Boolean]()
  private val sessionPlanWarmed = new java.util.concurrent.atomic.AtomicBoolean(false)
  private val MAX_DENSE_PK_ROWS: Long = 32000000L
  private val MAX_EAGER_PREWARM_STATS_BYTES: Long = 1024L * 1024L * 1024L
  private val MAX_EAGER_PREWARM_PK_ROWS: Long = 15000000L
  private val MAX_STRING_UNIQUE_ROWS: Long = 16000000L

  def clearCaches(): Unit = {
    enrichFixedPointCache.get().clear()
    PushSelectiveDimJoinBelowFactJoinRule.clearCache()
    SafeMergeSubplansLogicalRule.clearCache()
    statsCache.clear()
    unfilteredFooterCache.clear()
    boundsCache.clear()
    denseUniqueRangeCache.clear()
    verifiedUniqueColCache.clear()
    nonUniqueSampleCols.clear()
    zeroNullColCache.clear()
    disjointColCache.clear()
    inFlightStats.clear()
    inFlightDenseUnique.clear()
    inFlightGenUnique.clear()
    prewarmSubmittedRoots.clear()
    sessionPlanWarmed.set(false)
  }

  def lookupOrComputeDisjoint(
      key: (String, String, DataType))(
      compute: => Boolean): Boolean = {
    val hit = disjointColCache.get(key)
    if (hit != null) {
      hit.booleanValue()
    } else {
      val ok = compute
      disjointColCache.putIfAbsent(key, java.lang.Boolean.valueOf(ok))
      ok
    }
  }

  def getOrReadCachedFooter(
      p: Path,
      hadoopConf: Configuration): org.apache.parquet.hadoop.metadata.ParquetMetadata =
    getOrReadUnfilteredFooter(p, hadoopConf)

  def lookupColumnDistinctCount(
      fs: HadoopFsRelation,
      colName: String): Option[BigInt] = {
    getOrComputeStats(fs.sparkSession, fs)
      .flatMap(_.colStats.get(colName))
      .flatMap(_.distinctCount)
  }

  private def toInputFile(
      p: Path,
      hadoopConf: Configuration): org.apache.parquet.io.InputFile = {
    val uri = p.toUri
    if (uri.getScheme == "file") {
      new org.apache.parquet.io.LocalInputFile(java.nio.file.Paths.get(uri))
    } else {
      HadoopInputFile.fromPath(p, hadoopConf)
    }
  }

  private def getOrReadUnfilteredFooter(
      p: Path,
      hadoopConf: Configuration): org.apache.parquet.hadoop.metadata.ParquetMetadata = {
    val key = com.nvidia.spark.rapids.parquet.DimensionCache.identify(p)
      .map(id => s"${id.path}|${id.size}|${id.modified.toMillis}|${id.inode}")
      .orNull
    if (key != null) {
      val hit = unfilteredFooterCache.get(key)
      if (hit != null) {
        hit
      } else {
        val inFile = toInputFile(p, hadoopConf)
        val meta = GpuParquetUtilsShims.readUnfilteredFooter(inFile)
        if (unfilteredFooterCache.size() < 8192) {
          unfilteredFooterCache.putIfAbsent(key, meta)
        }
        meta
      }
    } else {
      val inFile = toInputFile(p, hadoopConf)
      GpuParquetUtilsShims.readUnfilteredFooter(inFile)
    }
  }

  private val snappyThreadScratch = new ThreadLocal[(Array[Byte], Array[Byte])] {
    override def initialValue(): (Array[Byte], Array[Byte]) =
      (new Array[Byte](1 << 20), new Array[Byte](1 << 20))
  }

  private[rapids] def warmupDriver(): Unit = {
    ParquetKeyReaderFactory.warmup()
    val _ = org.xerial.snappy.Snappy.maxCompressedLength(16)
  }

  private def isPureDictionaryChunk(
      cm: org.apache.parquet.hadoop.metadata.ColumnChunkMetaData): Boolean = {
    cm != null && cm.hasDictionaryPage &&
      !cm.getEncodings.contains(Encoding.PLAIN) &&
      !cm.getEncodings.contains(Encoding.DELTA_BINARY_PACKED) &&
      !cm.getEncodings.contains(Encoding.DELTA_BYTE_ARRAY) &&
      !cm.getEncodings.contains(Encoding.DELTA_LENGTH_BYTE_ARRAY)
  }

  private def hasInsufficientFirstRgDict(
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      colName: String): Boolean = {
    try {
      val uri = path.toUri
      if (uri.getScheme != "file" || meta.getBlocks.isEmpty) {
        false
      } else {
        val blk0 = meta.getBlocks.get(0)
        val rgRows = blk0.getRowCount
        blk0.getColumns.asScala.find { c =>
          val pa = c.getPath.toArray
          pa.length == 1 && pa(0) == colName
        }.exists { cm =>
          if (!isPureDictionaryChunk(cm) || cm.getDictionaryPageOffset <= 0L ||
              cm.getDictionaryPageOffset >= cm.getFirstDataPageOffset) {
            false
          } else {
            Arm.withResource(java.nio.channels.FileChannel.open(
                java.nio.file.Paths.get(uri),
                java.nio.file.StandardOpenOption.READ)) { fc =>
              val hb = ByteBuffer.allocate(256)
              val n = fc.read(hb, cm.getDictionaryPageOffset)
              if (n <= 0) {
                false
              } else {
                val ph = org.apache.parquet.format.Util.readPageHeader(
                  new java.io.ByteArrayInputStream(hb.array(), 0, n))
                ph.getType == org.apache.parquet.format.PageType.DICTIONARY_PAGE &&
                  ph.getDictionary_page_header != null &&
                  ph.getDictionary_page_header.getNum_values.toLong < rgRows
              }
            }
          }
        }
      }
    } catch {
      case NonFatal(_) => false
    }
  }

  private def canScanLocalSnappyIntegralFile(
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      colName: String): Boolean = {
    val uri = path.toUri
    if (uri.getScheme != "file" || ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN) {
      false
    } else {
      val fullSchema = meta.getFileMetaData.getSchema
      fullSchema.getColumns.asScala.find { cd =>
        val pa = cd.getPath
        pa.length == 1 && pa(0) == colName
      }.exists { colDesc =>
        val pt = colDesc.getPrimitiveType.getPrimitiveTypeName
        val bpkOk = pt == PrimitiveTypeName.INT32 || pt == PrimitiveTypeName.INT64
        val blocks = meta.getBlocks.asScala
        bpkOk && colDesc.getMaxRepetitionLevel == 0 && blocks.nonEmpty && blocks.forall { blk =>
          val rgRows = blk.getRowCount
          blk.getColumns.asScala.find { c =>
            val pa = c.getPath.toArray
            pa.length == 1 && pa(0) == colName
          }.exists { cm =>
            cm.getCodec == org.apache.parquet.hadoop.metadata.CompressionCodecName.SNAPPY &&
              cm.getStartingPos > 0L &&
              cm.getTotalSize > 0L && cm.getTotalSize <= (1L << 28) &&
              cm.getValueCount == rgRows && rgRows > 0L
          }
        }
      }
    }
  }

  private def scanLocalSnappyIntegralFile(
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      colName: String,
      addKey: Long => Boolean): Option[Boolean] = {
    if (!canScanLocalSnappyIntegralFile(path, meta, colName)) {
      None
    } else {
      val fullSchema = meta.getFileMetaData.getSchema
      val colDesc = fullSchema.getColumns.asScala.find { cd =>
        val pa = cd.getPath
        pa.length == 1 && pa(0) == colName
      }.get
      val maxDef = colDesc.getMaxDefinitionLevel
      val bpk = if (colDesc.getPrimitiveType.getPrimitiveTypeName == PrimitiveTypeName.INT32) {
        Integer.BYTES
      } else {
        java.lang.Long.BYTES
      }
      val blocks = meta.getBlocks.asScala
      try {
        Arm.withResource(java.nio.channels.FileChannel.open(
            java.nio.file.Paths.get(path.toUri),
            java.nio.file.StandardOpenOption.READ)) { fc =>
          import org.apache.spark.unsafe.Platform
          val baseOff = Platform.BYTE_ARRAY_OFFSET.toLong
          var (compScratch, rawScratch) = snappyThreadScratch.get()
          var blkIdx = 0
          while (blkIdx < blocks.size) {
            val blk = blocks(blkIdx)
            val rgRows = blk.getRowCount
            val cm = blk.getColumns.asScala.find { c =>
              val pa = c.getPath.toArray
              pa.length == 1 && pa(0) == colName
            }.get
            val cSize = cm.getTotalSize.toInt
            if (compScratch.length < cSize) {
              compScratch = new Array[Byte](math.max(cSize, compScratch.length * 2))
              snappyThreadScratch.set((compScratch, rawScratch))
            }
            val dst = ByteBuffer.wrap(compScratch, 0, cSize)
            var fPos = cm.getStartingPos
            while (dst.hasRemaining) {
              val n = fc.read(dst, fPos)
              if (n <= 0) return None
              fPos += n
            }
            val bais = new java.io.ByteArrayInputStream(compScratch, 0, cSize)
            var dictRaw: Array[Byte] = null
            var dSize = 0
            if (cm.hasDictionaryPage) {
              if (bais.available() <= 0) return None
              val dph0 = org.apache.parquet.format.Util.readPageHeader(bais)
              if (dph0.isSetCrc ||
                  dph0.getType != org.apache.parquet.format.PageType.DICTIONARY_PAGE) {
                return None
              }
              val dictHdr = dph0.getDictionary_page_header
              if (dictHdr == null ||
                  (dictHdr.getEncoding != org.apache.parquet.format.Encoding.PLAIN &&
                    dictHdr.getEncoding != org.apache.parquet.format.Encoding.PLAIN_DICTIONARY)) {
                return None
              }
              dSize = dictHdr.getNum_values
              if (dSize <= 0) return None
              if (dSize.toLong < rgRows && isPureDictionaryChunk(cm)) {
                return Some(false)
              }
              val dComp = dph0.getCompressed_page_size
              val dUncomp = dph0.getUncompressed_page_size
              if (dComp <= 0 || dUncomp != dSize.toLong * bpk || dComp > bais.available()) {
                return None
              }
              val dOff = cSize - bais.available()
              dictRaw = new Array[Byte](dUncomp)
              if (org.xerial.snappy.Snappy.uncompress(
                  compScratch, dOff, dComp, dictRaw, 0) != dUncomp) {
                return None
              }
              if (bais.skip(dComp.toLong) != dComp.toLong) return None
            }
            var sumRows = 0L
            while (bais.available() > 0) {
              val ph = org.apache.parquet.format.Util.readPageHeader(bais)
              if (ph.isSetCrc ||
                  ph.getType != org.apache.parquet.format.PageType.DATA_PAGE) {
                return None
              }
              val dph = ph.getData_page_header
              if (dph == null || dph.getNum_values <= 0) return None
              val compLen = ph.getCompressed_page_size
              val uncompLen = ph.getUncompressed_page_size
              if (compLen <= 0 || uncompLen <= 0 || uncompLen > (1 << 26) ||
                  compLen > bais.available()) {
                return None
              }
              val payloadOff = cSize - bais.available()
              if (rawScratch.length < uncompLen) {
                rawScratch = new Array[Byte](math.max(uncompLen, rawScratch.length * 2))
                snappyThreadScratch.set((compScratch, rawScratch))
              }
              if (org.xerial.snappy.Snappy.uncompress(
                  compScratch, payloadOff, compLen, rawScratch, 0) != uncompLen) {
                return None
              }
              if (bais.skip(compLen.toLong) != compLen.toLong) return None
              val in = ByteBuffer.wrap(rawScratch, 0, uncompLen).order(ByteOrder.LITTLE_ENDIAN)
              val pRows = dph.getNum_values
              val allPresent = maxDef == 0 ||
                (maxDef == 1 &&
                  dph.getDefinition_level_encoding == org.apache.parquet.format.Encoding.RLE &&
                  checkAllPresentRleHeader(in, pRows))
              if (!allPresent) return None
              val enc = dph.getEncoding
              if (enc == org.apache.parquet.format.Encoding.PLAIN) {
                if (in.remaining() != pRows.toLong * bpk) return None
                var off = in.position()
                val endOff = off + in.remaining()
                if (bpk == Integer.BYTES) {
                  while (off < endOff) {
                    if (!addKey(Platform.getInt(rawScratch, baseOff + off).toLong)) {
                      return Some(false)
                    }
                    off += 4
                  }
                } else {
                  while (off < endOff) {
                    if (!addKey(Platform.getLong(rawScratch, baseOff + off))) {
                      return Some(false)
                    }
                    off += 8
                  }
                }
              } else if ((enc == org.apache.parquet.format.Encoding.RLE_DICTIONARY ||
                  enc == org.apache.parquet.format.Encoding.PLAIN_DICTIONARY) && dictRaw != null) {
                if (!in.hasRemaining) return None
                val bitWidth = in.get() & 0xff
                if (bitWidth > 32) return None
                if (bitWidth == 0) {
                  if (pRows > 1) return Some(false)
                  val kv0 = if (bpk == Integer.BYTES) {
                    Platform.getInt(dictRaw, baseOff).toLong
                  } else {
                    Platform.getLong(dictRaw, baseOff)
                  }
                  if (!addKey(kv0)) return Some(false)
                } else {
                  val dec = new org.apache.parquet.column.values.rle
                    .RunLengthBitPackingHybridDecoder(
                      bitWidth,
                      new java.io.ByteArrayInputStream(rawScratch, in.position(), in.remaining()))
                  var i = 0
                  if (bpk == Integer.BYTES) {
                    while (i < pRows) {
                      val id = dec.readInt()
                      if (id < 0 || id >= dSize) return None
                      val kv = Platform.getInt(dictRaw, baseOff + (id.toLong << 2)).toLong
                      if (!addKey(kv)) return Some(false)
                      i += 1
                    }
                  } else {
                    while (i < pRows) {
                      val id = dec.readInt()
                      if (id < 0 || id >= dSize) return None
                      val kv = Platform.getLong(dictRaw, baseOff + (id.toLong << 3))
                      if (!addKey(kv)) return Some(false)
                      i += 1
                    }
                  }
                }
              } else {
                return None
              }
              sumRows += pRows.toLong
            }
            if (sumRows != rgRows) return None
            blkIdx += 1
          }
          Some(true)
        }
      } catch {
        case NonFatal(_) => None
      }
    }
  }

  private def readLocalSnappyPlainFile(
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      colName: String): Option[(org.apache.parquet.column.ColumnDescriptor,
        Array[Array[(ByteBuffer, Int)]])] = {
    val uri = path.toUri
    if (uri.getScheme != "file") {
      None
    } else {
      val fullSchema = meta.getFileMetaData.getSchema
      val colDescOpt = fullSchema.getColumns.asScala.find { cd =>
        val pa = cd.getPath
        pa.length == 1 && pa(0) == colName
      }
      colDescOpt.flatMap { colDesc =>
        if (colDesc.getMaxRepetitionLevel != 0) {
          None
        } else {
          val maxDef = colDesc.getMaxDefinitionLevel
          val blocks = meta.getBlocks.asScala
          val chunkMetas = blocks.flatMap { blk =>
            blk.getColumns.asScala.find { c =>
              val pa = c.getPath.toArray
              pa.length == 1 && pa(0) == colName
            }.map(cm => (blk.getRowCount, cm))
          }
          if (chunkMetas.size != blocks.size || chunkMetas.isEmpty ||
              !chunkMetas.forall { case (rgRows, cm) =>
                !cm.hasDictionaryPage &&
                  cm.getCodec == org.apache.parquet.hadoop.metadata.CompressionCodecName.SNAPPY &&
                  cm.getFirstDataPageOffset > 0L &&
                  cm.getTotalSize > 0L && cm.getTotalSize <= (1L << 28) &&
                  cm.getValueCount == rgRows && rgRows > 0L
              }) {
            None
          } else {
            try {
              Arm.withResource(java.nio.channels.FileChannel.open(
                  java.nio.file.Paths.get(uri),
                  java.nio.file.StandardOpenOption.READ)) { fc =>
                val rgOut = new Array[Array[(ByteBuffer, Int)]](chunkMetas.size)
                var rgIdx = 0
                var (compScratch, rawScratch) = snappyThreadScratch.get()
                while (rgIdx < chunkMetas.size) {
                  val (rgRows, cm) = chunkMetas(rgIdx)
                  val cSize = cm.getTotalSize.toInt
                  val useSharedComp = chunkMetas.size == 1
                  val compressed = if (useSharedComp) {
                    if (compScratch.length < cSize) {
                      compScratch = new Array[Byte](math.max(cSize, compScratch.length * 2))
                      snappyThreadScratch.set((compScratch, rawScratch))
                    }
                    compScratch
                  } else {
                    new Array[Byte](cSize)
                  }
                  val dst = ByteBuffer.wrap(compressed, 0, cSize)
                  var fPos = cm.getFirstDataPageOffset
                  while (dst.hasRemaining) {
                    val n = fc.read(dst, fPos)
                    if (n <= 0) return None
                    fPos += n
                  }
                  val bais = new java.io.ByteArrayInputStream(compressed, 0, cSize)
                  val slices = mutable.ArrayBuffer.empty[(ByteBuffer, Int)]
                  var sumRows = 0L
                  while (bais.available() > 0) {
                    val ph = org.apache.parquet.format.Util.readPageHeader(bais)
                    if (ph.isSetCrc ||
                        ph.getType != org.apache.parquet.format.PageType.DATA_PAGE) {
                      return None
                    }
                    val dph = ph.getData_page_header
                    if (dph == null ||
                        dph.getEncoding != org.apache.parquet.format.Encoding.PLAIN ||
                        dph.getNum_values <= 0) {
                      return None
                    }
                    val compLen = ph.getCompressed_page_size
                    val uncompLen = ph.getUncompressed_page_size
                    if (compLen <= 0 || uncompLen <= 0 || uncompLen > (1 << 26) ||
                        compLen > bais.available()) {
                      return None
                    }
                    val payloadOff = cSize - bais.available()
                    val useSharedRaw = chunkMetas.size == 1 && slices.isEmpty &&
                      compLen == bais.available()
                    val raw = if (useSharedRaw) {
                      if (rawScratch.length < uncompLen) {
                        rawScratch = new Array[Byte](math.max(uncompLen, rawScratch.length * 2))
                        snappyThreadScratch.set((compScratch, rawScratch))
                      }
                      rawScratch
                    } else {
                      new Array[Byte](uncompLen)
                    }
                    if (org.xerial.snappy.Snappy.uncompress(
                        compressed, payloadOff, compLen, raw, 0) != uncompLen) {
                      return None
                    }
                    if (bais.skip(compLen.toLong) != compLen.toLong) return None
                    val in = ByteBuffer.wrap(raw, 0, uncompLen).order(ByteOrder.LITTLE_ENDIAN)
                    val pRows = dph.getNum_values
                    val allPresent = maxDef == 0 ||
                      (maxDef == 1 &&
                        dph.getDefinition_level_encoding ==
                          org.apache.parquet.format.Encoding.RLE &&
                        checkAllPresentRleHeader(in, pRows))
                    if (!allPresent) return None
                    slices += ((in.slice().order(ByteOrder.BIG_ENDIAN), pRows))
                    sumRows += pRows.toLong
                  }
                  if (sumRows != rgRows || slices.isEmpty) return None
                  rgOut(rgIdx) = slices.toArray
                  rgIdx += 1
                }
                Some((colDesc, rgOut))
              }
            } catch {
              case NonFatal(_) => None
            }
          }
        }
      }
    }
  }

  private def checkAllPresentRleHeader(in: ByteBuffer, pRows: Int): Boolean = {
    if (in.remaining() < 6) {
      false
    } else {
      val runLen = in.getInt()
      var v = pRows << 1
      var expectedBytes = 2
      var tmp = v
      while ((tmp & ~0x7f) != 0) {
        expectedBytes += 1
        tmp >>>= 7
      }
      if (runLen != expectedBytes || in.remaining() < runLen) {
        false
      } else {
        var ok = true
        while ((v & ~0x7f) != 0 && ok) {
          if (in.get() != ((v & 0x7f) | 0x80).toByte) ok = false
          v >>>= 7
        }
        if (ok && in.get() != (v & 0x7f).toByte) ok = false
        if (ok && in.get() != 1.toByte) ok = false
        ok
      }
    }
  }

  private def isHexAlphaWord(w: Long): Boolean = {
    (w & 0x8080808080808080L) == 0L &&
      ((w + 0x3f3f3f3f3f3f3f3fL) & 0x8080808080808080L) == 0x8080808080808080L &&
      ((0xd0d0d0d0d0d0d0d0L - w) & 0x8080808080808080L) == 0x8080808080808080L
  }

  private def scanLocalSnappyPlainPages(
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      colName: String)(
      consumePage: (Array[Byte], Int, Int, Int) => Boolean): Boolean = {
    val uri = path.toUri
    if (uri.getScheme != "file" || ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN) {
      false
    } else {
      val fullSchema = meta.getFileMetaData.getSchema
      val colDescOpt = fullSchema.getColumns.asScala.find { cd =>
        val pa = cd.getPath
        pa.length == 1 && pa(0) == colName
      }
      colDescOpt.exists { colDesc =>
        if (colDesc.getMaxRepetitionLevel != 0 ||
            colDesc.getPrimitiveType.getPrimitiveTypeName != PrimitiveTypeName.BINARY) {
          false
        } else {
          val maxDef = colDesc.getMaxDefinitionLevel
          val blocks = meta.getBlocks.asScala
          val chunkMetas = blocks.flatMap { blk =>
            blk.getColumns.asScala.find { c =>
              val pa = c.getPath.toArray
              pa.length == 1 && pa(0) == colName
            }.map(cm => (blk.getRowCount, cm))
          }
          if (chunkMetas.size != blocks.size || chunkMetas.isEmpty ||
              !chunkMetas.forall { case (rgRows, cm) =>
                !cm.hasDictionaryPage &&
                  cm.getCodec == org.apache.parquet.hadoop.metadata.CompressionCodecName.SNAPPY &&
                  cm.getFirstDataPageOffset > 0L &&
                  cm.getTotalSize > 0L && cm.getTotalSize <= (1L << 28) &&
                  cm.getValueCount == rgRows && rgRows > 0L
              }) {
            false
          } else {
            try {
              Arm.withResource(java.nio.channels.FileChannel.open(
                  java.nio.file.Paths.get(uri),
                  java.nio.file.StandardOpenOption.READ)) { fc =>
                var (compScratch, rawScratch) = snappyThreadScratch.get()
                var rgIdx = 0
                while (rgIdx < chunkMetas.size) {
                  val (rgRows, cm) = chunkMetas(rgIdx)
                  val cSize = cm.getTotalSize.toInt
                  if (compScratch.length < cSize) {
                    compScratch = new Array[Byte](math.max(cSize, compScratch.length * 2))
                    snappyThreadScratch.set((compScratch, rawScratch))
                  }
                  val dst = ByteBuffer.wrap(compScratch, 0, cSize)
                  var fPos = cm.getFirstDataPageOffset
                  while (dst.hasRemaining) {
                    val n = fc.read(dst, fPos)
                    if (n <= 0) return false
                    fPos += n
                  }
                  val bais = new java.io.ByteArrayInputStream(compScratch, 0, cSize)
                  var sumRows = 0L
                  while (bais.available() > 0) {
                    val ph = org.apache.parquet.format.Util.readPageHeader(bais)
                    if (ph.isSetCrc ||
                        ph.getType != org.apache.parquet.format.PageType.DATA_PAGE) {
                      return false
                    }
                    val dph = ph.getData_page_header
                    if (dph == null ||
                        dph.getEncoding != org.apache.parquet.format.Encoding.PLAIN ||
                        dph.getNum_values <= 0) {
                      return false
                    }
                    val compLen = ph.getCompressed_page_size
                    val uncompLen = ph.getUncompressed_page_size
                    if (compLen <= 0 || uncompLen <= 0 || uncompLen > (1 << 26) ||
                        compLen > bais.available()) {
                      return false
                    }
                    val payloadOff = cSize - bais.available()
                    if (rawScratch.length < uncompLen) {
                      rawScratch = new Array[Byte](math.max(uncompLen, rawScratch.length * 2))
                      snappyThreadScratch.set((compScratch, rawScratch))
                    }
                    if (org.xerial.snappy.Snappy.uncompress(
                        compScratch, payloadOff, compLen, rawScratch, 0) != uncompLen) {
                      return false
                    }
                    if (bais.skip(compLen.toLong) != compLen.toLong) return false
                    val in = ByteBuffer.wrap(rawScratch, 0, uncompLen)
                      .order(ByteOrder.LITTLE_ENDIAN)
                    val pRows = dph.getNum_values
                    val allPresent = maxDef == 0 ||
                      (maxDef == 1 &&
                        dph.getDefinition_level_encoding ==
                          org.apache.parquet.format.Encoding.RLE &&
                        checkAllPresentRleHeader(in, pRows))
                    if (!allPresent) return false
                    val dataStart = in.position()
                    val dataLen = in.remaining()
                    if (!consumePage(rawScratch, dataStart, dataLen, pRows)) return false
                    sumRows += pRows.toLong
                  }
                  if (sumRows != rgRows) return false
                  rgIdx += 1
                }
                true
              }
            } catch {
              case NonFatal(_) => false
            }
          }
        }
      }
    }
  }

  private def openKeyReader(
      readers: ParquetKeyReaderFactory,
      hadoopConf: Configuration,
      path: Path,
      meta: org.apache.parquet.hadoop.metadata.ParquetMetadata): ParquetFileReader = {
    readers.open(toInputFile(path, hadoopConf), meta)
  }

  def makeMinimalFkFilter(
      keepSide: LogicalPlan,
      fk: org.apache.spark.sql.catalyst.expressions.Attribute,
      lo: Long,
      hi: Long): org.apache.spark.sql.catalyst.expressions.Expression = {
    import org.apache.spark.sql.catalyst.expressions.{And, GreaterThanOrEqual, IsNotNull, LessThanOrEqual, Literal}
    // Sampled footer bounds are cost estimates, not a proof that every fact
    // key matches. Keep the exact domain check when removing the join.
    val (loLit, hiLit) = fk.dataType match {
      case IntegerType => (Literal(lo.toInt, IntegerType), Literal(hi.toInt, IntegerType))
      case _ => (Literal(lo, LongType), Literal(hi, LongType))
    }
    And(IsNotNull(fk), And(GreaterThanOrEqual(fk, loLit), LessThanOrEqual(fk, hiLit)))
  }

  def lookupVerifiedUniqueColumn(fs: HadoopFsRelation, colName: String): Boolean = {
    if (lookupVerifiedDenseUniqueRange(fs, colName).isDefined) {
      true
    } else {
      val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
      if (rootKey.isEmpty || fs.partitionSchema.nonEmpty) {
        false
      } else {
        val cacheKey = (rootKey, colName)
        if (nonUniqueSampleCols.get(cacheKey) == java.lang.Boolean.TRUE) {
          false
        } else {
          val cached = verifiedUniqueColCache.get(cacheKey)
          if (cached != null) {
            cached.booleanValue()
          } else {
            val fut = new java.util.concurrent.CompletableFuture[java.lang.Boolean]()
            val prev = inFlightGenUnique.putIfAbsent(cacheKey, fut)
            if (prev != null) {
              prev.join().booleanValue()
            } else {
              try {
                val ok = verifyFixedAsciiStringUnique(fs, colName)
                val boxed = java.lang.Boolean.valueOf(ok)
                verifiedUniqueColCache.putIfAbsent(cacheKey, boxed)
                fut.complete(boxed)
                ok
              } catch {
                case t: Throwable =>
                  fut.completeExceptionally(t)
                  throw t
              } finally {
                inFlightGenUnique.remove(cacheKey, fut)
              }
            }
          }
        }
      }
    }
  }

  // Peek at pages without taking a second copy of the column. Replay them to
  // ColumnReaderImpl for dictionaries and unsupported layouts.
  private final class KeyPages(source: PageReader) extends PageReader {
    private val dictionary = source.readDictionaryPage()
    private val replayQueue = new java.util.ArrayDeque[DataPage]()
    private val firstInit = source.readPage()
    if (firstInit != null) replayQueue.addLast(firstInit)

    override def readDictionaryPage(): DictionaryPage = dictionary
    override def getTotalValueCount(): Long = source.getTotalValueCount
    override def readPage(): DataPage = {
      if (!replayQueue.isEmpty) {
        replayQueue.removeFirst()
      } else {
        source.readPage()
      }
    }

    def plainPages(rows: Long, maxDef: Int): Option[Array[(ByteBuffer, Int)]] = {
      if (dictionary != null || rows <= 0 || rows != getTotalValueCount()) {
        None
      } else {
        replayQueue.peekFirst() match {
          case p: DataPageV1
              if p.getValueCount == rows && p.getValueEncoding == Encoding.PLAIN =>
            val page = p.getBytes.toInputStream.slice(Math.toIntExact(p.getBytes.size()))
            val in = page.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            val allPresent = maxDef == 0 ||
              (maxDef == 1 && p.getDlEncoding == Encoding.RLE && {
                val run = new ByteArrayOutputStream(8)
                BytesUtils.writeUnsignedVarInt(p.getValueCount << 1, run)
                run.write(1)
                in.remaining() >= 4 + run.size() &&
                  in.getInt() == run.size() &&
                  run.toByteArray.forall(b => in.get() == b)
              })
            if (allPresent) {
              val _ = replayQueue.removeFirst()
              Some(Array((in.slice().order(ByteOrder.BIG_ENDIAN), p.getValueCount)))
            } else {
              val _ = replayQueue.removeFirst()
              replayQueue.addFirst(new DataPageV1(
                BytesInput.from(page), p.getValueCount, p.getUncompressedSize,
                p.getStatistics, p.getRlEncoding, p.getDlEncoding, p.getValueEncoding))
              None
            }
          case _ =>
            val rawPages = mutable.ArrayBuffer.empty[DataPage]
            val slices = mutable.ArrayBuffer.empty[(ByteBuffer, Int)]
            var sumRows = 0L
            var ok = true
            var next = readPage()
            while (next != null) {
              rawPages += next
              if (ok) {
                next match {
                  case p: DataPageV1
                      if p.getValueCount > 0 && p.getValueEncoding == Encoding.PLAIN =>
                    val page = p.getBytes.toInputStream.slice(Math.toIntExact(p.getBytes.size()))
                    val in = page.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                    val allPresent = maxDef == 0 ||
                      (maxDef == 1 && p.getDlEncoding == Encoding.RLE && {
                        val run = new ByteArrayOutputStream(8)
                        BytesUtils.writeUnsignedVarInt(p.getValueCount << 1, run)
                        run.write(1)
                        in.remaining() >= 4 + run.size() &&
                          in.getInt() == run.size() &&
                          run.toByteArray.forall(b => in.get() == b)
                      })
                    rawPages(rawPages.length - 1) = new DataPageV1(
                      BytesInput.from(page), p.getValueCount, p.getUncompressedSize,
                      p.getStatistics, p.getRlEncoding, p.getDlEncoding, p.getValueEncoding)
                    if (allPresent) {
                      slices += ((in.slice().order(ByteOrder.BIG_ENDIAN), p.getValueCount))
                      sumRows += p.getValueCount.toLong
                    } else {
                      ok = false
                    }
                  case _ =>
                    ok = false
                }
              }
              next = source.readPage()
            }
            if (ok && sumRows == rows && slices.nonEmpty) {
              Some(slices.toArray)
            } else {
              rawPages.foreach(replayQueue.addLast)
              None
            }
        }
      }
    }
  }

  private final class LongBucketBuf(initCap: Int) {
    var data: Array[Long] = new Array[Long](math.max(16, initCap))
    var len: Int = 0

    def add1(v0: Long): Unit = {
      if (len >= data.length) {
        data = java.util.Arrays.copyOf(data, data.length << 1)
      }
      data(len) = v0
      len += 1
    }

    def add2(v0: Long, v1: Long): Unit = {
      if (len + 1 >= data.length) {
        data = java.util.Arrays.copyOf(data, math.max(16, data.length << 1))
      }
      data(len) = v0
      data(len + 1) = v1
      len += 2
    }
  }

  private def verifyFixedAsciiStringUnique(
      fs: HadoopFsRelation,
      colName: String): Boolean = {
    val isString = fs.dataSchema.fields.find(_.name == colName).exists(_.dataType == StringType)
    val allFiles = fs.location.inputFiles
    val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
    val cachedStats = Option(statsCache.get(rootKey))
    if (!isString || allFiles.isEmpty) {
      false
    } else if (cachedStats.exists { st =>
        st.rowCount.exists(rc => rc <= 0 || rc > BigInt(MAX_STRING_UNIQUE_ROWS) * 2) ||
          st.colStats.get(colName).exists(_.nullCount.exists(_ > 0))
      }) {
      false
    } else {
      try {
        val hadoopConf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
        // Footer bounds only predict whether we can omit a common first word. Check
        // every decoded key against that word before trusting the uniqueness proof.
        def firstWord(value: Any): Option[Long] = value match {
          case b: Binary if b.length() >= java.lang.Long.BYTES =>
            Some(b.toByteBuffer.order(java.nio.ByteOrder.BIG_ENDIAN).getLong())
          case _ => None
        }
        def secondWord16(value: Any): Option[Long] = value match {
          case b: Binary if b.length() == 16 =>
            val bb = b.toByteBuffer.order(java.nio.ByteOrder.BIG_ENDIAN)
            Some(bb.getLong(bb.position() + 8))
          case _ => None
        }
        val pathsQueue = new java.util.concurrent.ConcurrentLinkedQueue[
          (Path, org.apache.parquet.hadoop.metadata.ParquetMetadata,
            Long, Option[Long], Option[Long])]()
        val okFooters = new java.util.concurrent.atomic.AtomicBoolean(true)

        java.util.Arrays.stream(allFiles).parallel().forEach { fileStr =>
          if (okFooters.get()) {
            val p = new Path(fileStr)
            val meta = getOrReadUnfilteredFooter(p, hadoopConf)
            var fRows = 0L
            var prefix = Option.empty[Long]
            var hexSample = Option.empty[Long]
            meta.getBlocks.asScala.foreach { blk =>
              val colOpt = blk.getColumns.asScala.find { c =>
                val pa = c.getPath.toArray
                pa.length == 1 && pa(0) == colName
              }
              colOpt match {
                case Some(cm) =>
                  val st = cm.getStatistics
                  if (st == null || st.getNumNulls != 0L) {
                    okFooters.set(false)
                  } else if (blk.getRowCount > 0L) {
                    val lower = firstWord(st.genericGetMin)
                    val loMin = secondWord16(st.genericGetMin).filter(isHexAlphaWord)
                    val loMax = secondWord16(st.genericGetMax).filter(isHexAlphaWord)
                    if (fRows == 0L) {
                      prefix = lower
                      hexSample = if (loMin.isDefined && loMax.isDefined) loMin else None
                    }
                    if (prefix != lower || prefix != firstWord(st.genericGetMax)) prefix = None
                    if (loMin.isEmpty || loMax.isEmpty) hexSample = None
                  }
                case None =>
                  okFooters.set(false)
              }
              fRows += blk.getRowCount
            }
            if (fRows > 0L) pathsQueue.add((p, meta, fRows, prefix, hexSample))
          }
        }

        val entries = pathsQueue.asScala.toArray
        val totalRows = entries.map(_._3).sum
        if (!okFooters.get() || totalRows <= 0L || totalRows > MAX_STRING_UNIQUE_ROWS) {
          false
        } else {
          val prefix = entries.head._4
          val compact = prefix.isDefined && entries.forall(_._4 == prefix)
          val first = prefix.getOrElse(0L)
          if (compact && totalRows >= 4096L && totalRows <= (1L << 24) &&
              entries.forall(_._5.isDefined)) {
            val n0 = entries.head._5.get - 0x4141414141414141L
            val allMatchTail = entries.forall(e =>
              ((e._5.get - 0x4141414141414141L) & 0x000000000000ffffL) ==
                (n0 & 0x000000000000ffffL))
            val allMatchHead = !allMatchTail && entries.forall(e =>
              ((e._5.get - 0x4141414141414141L) & 0xffff000000000000L) ==
                (n0 & 0xffff000000000000L))
            if (allMatchTail || allMatchHead) {
              val (fixedMask, fixedVal) = if (allMatchTail) {
                (0x000000000000ffffL, n0 & 0x000000000000ffffL)
              } else {
                (0xffff000000000000L, n0 & 0xffff000000000000L)
              }
              val atomicBits = new java.util.concurrent.atomic.AtomicLongArray(1 << 18)
              val formatOk = new java.util.concurrent.atomic.AtomicBoolean(true)
              val dupFound = new java.util.concurrent.atomic.AtomicBoolean(false)
              val fastRows = new java.util.concurrent.atomic.AtomicLong(0L)
              java.util.stream.IntStream.range(0, entries.length).parallel().forEach { file =>
                if (formatOk.get() && !dupFound.get()) {
                  val path = entries(file)._1
                  val meta = entries(file)._2
                  val fExpected = entries(file)._3
                  var localRows = 0L
                  val scanned = scanLocalSnappyPlainPages(path, meta, colName) {
                    (arr, startOff, dataLen, pRows) =>
                      if (dataLen != pRows * 20) {
                        false
                      } else {
                        import org.apache.spark.unsafe.Platform
                        val base = Platform.BYTE_ARRAY_OFFSET.toLong
                        var off = startOff
                        val endOff = startOff + dataLen
                        var r = 0
                        var pageOk = true
                        while (r < pRows && pageOk && !dupFound.get()) {
                          val sLen = Platform.getInt(arr, base + off)
                          if (sLen != 16) {
                            pageOk = false
                          } else {
                            val hi = java.lang.Long.reverseBytes(
                              Platform.getLong(arr, base + off + 4))
                            val lo = java.lang.Long.reverseBytes(
                              Platform.getLong(arr, base + off + 12))
                            if (hi != first || !isHexAlphaWord(lo)) {
                              pageOk = false
                            } else {
                              val nibs = lo - 0x4141414141414141L
                              if ((nibs & fixedMask) != fixedVal) {
                                pageOk = false
                              } else {
                                val x = if (allMatchTail) {
                                  nibs >>> 16
                                } else {
                                  nibs & 0x00000f0f0f0f0f0fL
                                }
                                val p1 = (x | (x >>> 4)) & 0x00ff00ff00ffL
                                val p2 = (p1 | (p1 >>> 8)) & 0x0000ffff0000ffffL
                                val idx = ((p2 | (p2 >>> 16)) & 0xffffffL).toInt
                                val wIdx = idx >>> 6
                                val bit = 1L << (idx & 63)
                                var cur = atomicBits.get(wIdx)
                                while ((cur & bit) == 0L &&
                                    !atomicBits.compareAndSet(wIdx, cur, cur | bit)) {
                                  cur = atomicBits.get(wIdx)
                                }
                                if ((cur & bit) != 0L) {
                                  dupFound.set(true)
                                } else {
                                  localRows += 1L
                                }
                              }
                            }
                          }
                          off += 20
                          r += 1
                        }
                        pageOk && (dupFound.get() || off == endOff)
                      }
                  }
                  if (!scanned) {
                    formatOk.set(false)
                  } else if (!dupFound.get()) {
                    if (localRows != fExpected) formatOk.set(false)
                    else fastRows.addAndGet(localRows)
                  }
                }
              }
              if (formatOk.get()) {
                return !dupFound.get() && fastRows.get() == totalRows
              }
            }
          }
          val words = if (compact) 1 else 2
          val numBuckets = 1024
          val bucketShift = 54
          val estThreadPerBucket = math.max(16,
            ((totalRows / (16L * numBuckets)) + 16L).toInt * words)
          val allThreadBuckets =
            new java.util.concurrent.ConcurrentLinkedQueue[Array[LongBucketBuf]]()
          val threadLocalBuckets = new ThreadLocal[Array[LongBucketBuf]] {
            override def initialValue(): Array[LongBucketBuf] = {
              val arr = Array.fill(numBuckets)(new LongBucketBuf(estThreadPerBucket))
              allThreadBuckets.add(arr)
              arr
            }
          }
          val validData = new java.util.concurrent.atomic.AtomicBoolean(true)
          val expectedLen = new java.util.concurrent.atomic.AtomicInteger(-1)
          val decodedCount = new java.util.concurrent.atomic.AtomicLong(0L)

          val readers = new ParquetKeyReaderFactory
          java.util.stream.IntStream.range(0, entries.length).parallel().forEach { file =>
            val path = entries(file)._1
            val meta = entries(file)._2
            val fRowsExpected = entries(file)._3
            val localBuckets = threadLocalBuckets.get()
            var localRows = 0L
            var knownLen = expectedLen.get()
            if (validData.get()) {
              def insert(hi: Long, lo: Long): Unit = {
                if (localRows >= fRowsExpected || (compact && hi != first)) {
                  validData.set(false)
                  return
                }
                var mix = hi ^ java.lang.Long.rotateLeft(lo, 31)
                mix = (mix ^ (mix >>> 33)) * 0xff51afd7ed558ccdL
                val b = (mix >>> bucketShift).toInt
                if (compact) {
                  localBuckets(b).add1(lo)
                } else {
                  localBuckets(b).add2(lo, hi)
                }
                localRows += 1L
              }

              def resolveExpectedLen(len: Int): Boolean = {
                if (knownLen == len) {
                  true
                } else if (len < 1 || len > 16) {
                  false
                } else {
                  if (expectedLen.get() == -1) expectedLen.compareAndSet(-1, len)
                  knownLen = expectedLen.get()
                  knownLen == len
                }
              }

              def addKey(bytes: ByteBuffer, len: Int): Boolean = {
                val start = bytes.position()
                if (!resolveExpectedLen(len)) {
                  false
                } else {
                  if (len == java.lang.Long.BYTES) {
                    insert(bytes.getLong(start), 0L)
                  } else if (len > java.lang.Long.BYTES) {
                    insert(bytes.getLong(start),
                      bytes.getLong(start + len - java.lang.Long.BYTES))
                  } else {
                    var hi = 0L
                    var bi = 0
                    while (bi < len) {
                      hi = (hi << 8) | (bytes.get(start + bi) & 0xffL)
                      bi += 1
                    }
                    insert(hi, 0L)
                  }
                  true
                }
              }

              readLocalSnappyPlainFile(path, meta, colName) match {
                case Some((colDesc, rgPages))
                    if colDesc.getPrimitiveType.getPrimitiveTypeName ==
                      PrimitiveTypeName.BINARY =>
                  var bad = false
                  var rgi = 0
                  while (rgi < rgPages.length && !bad && validData.get()) {
                    val pageArr = rgPages(rgi)
                    var pi = 0
                    while (pi < pageArr.length && !bad && validData.get()) {
                      val (bytes, pRows) = pageArr(pi)
                      if (bytes.hasArray) {
                        import org.apache.spark.unsafe.Platform
                        val arr = bytes.array()
                        val base = Platform.BYTE_ARRAY_OFFSET.toLong
                        var off = bytes.arrayOffset() + bytes.position()
                        val endOff = off + bytes.remaining()
                        var r = 0
                        while (r < pRows && !bad) {
                          if (off + 4 > endOff) {
                            bad = true
                          } else {
                            val len = Platform.getInt(arr, base + off)
                            off += 4
                            if (len < 1 || off + len > endOff || !resolveExpectedLen(len)) {
                              bad = true
                            } else {
                              if (len == 16) {
                                val hi = java.lang.Long.reverseBytes(
                                  Platform.getLong(arr, base + off))
                                val lo = java.lang.Long.reverseBytes(
                                  Platform.getLong(arr, base + off + 8))
                                insert(hi, lo)
                              } else if (len == 8) {
                                val hi = java.lang.Long.reverseBytes(
                                  Platform.getLong(arr, base + off))
                                insert(hi, 0L)
                              } else if (len > 8) {
                                val hi = java.lang.Long.reverseBytes(
                                  Platform.getLong(arr, base + off))
                                val lo = java.lang.Long.reverseBytes(
                                  Platform.getLong(arr, base + off + len - 8))
                                insert(hi, lo)
                              } else {
                                var hi = 0L
                                var bi = 0
                                while (bi < len) {
                                  hi = (hi << 8) | (arr(off + bi) & 0xffL)
                                  bi += 1
                                }
                                insert(hi, 0L)
                              }
                              off += len
                            }
                          }
                          r += 1
                        }
                        if (off != endOff) bad = true
                      } else {
                        var r = 0
                        while (r < pRows && !bad && validData.get()) {
                          if (bytes.remaining() < 4) {
                            bad = true
                          } else {
                            val len = Integer.reverseBytes(bytes.getInt())
                            if (bytes.remaining() < len || !addKey(bytes, len)) {
                              bad = true
                            } else {
                              bytes.position(bytes.position() + len)
                            }
                          }
                          r += 1
                        }
                        if (bytes.hasRemaining) bad = true
                      }
                      pi += 1
                    }
                    rgi += 1
                  }
                  if (bad || localRows != fRowsExpected) validData.set(false)
                  else decodedCount.addAndGet(localRows)

                case _ =>
                  Arm.withResource(openKeyReader(readers, hadoopConf, path, meta)) { reader =>
                    val fullSchema = reader.getFooter.getFileMetaData.getSchema
                    val createdBy =
                      VersionParser.parse(reader.getFooter.getFileMetaData.getCreatedBy)
                    val colDescOpt = fullSchema.getColumns.asScala.find { cd =>
                      val pa = cd.getPath
                      pa.length == 1 && pa(0) == colName
                    }
                    colDescOpt match {
                      case None =>
                        validData.set(false)
                      case Some(colDesc) =>
                        val idx = fullSchema.getFieldIndex(colName)
                        val projSchema = new org.apache.parquet.schema.MessageType(
                          fullSchema.getName, fullSchema.getType(idx))
                        reader.setRequestedSchema(projSchema)
                        val maxDef = colDesc.getMaxDefinitionLevel
                        var rgOrd = 0
                        var pages = reader.readNextRowGroup()
                        while (pages != null && validData.get()) {
                          val rgRows = pages.getRowCount
                          val blkCm = if (rgOrd < meta.getBlocks.size()) {
                            meta.getBlocks.get(rgOrd).getColumns.asScala.find { c =>
                              val pa = c.getPath.toArray
                              pa.length == 1 && pa(0) == colName
                            }.orNull
                          } else null
                          rgOrd += 1
                          val pr = new KeyPages(pages.getPageReader(colDesc))
                          val dict = pr.readDictionaryPage()
                          if (dict != null && dict.getDictionarySize < rgRows &&
                              isPureDictionaryChunk(blkCm)) {
                            validData.set(false)
                          } else {
                            var bad = false
                            val binary = colDesc.getPrimitiveType.getPrimitiveTypeName ==
                              PrimitiveTypeName.BINARY
                            val plain = if (binary && colDesc.getMaxRepetitionLevel == 0) {
                              pr.plainPages(rgRows, maxDef)
                            } else {
                              None
                            }
                            plain match {
                              case Some(pageArr) =>
                                var pi = 0
                                while (pi < pageArr.length && !bad && validData.get()) {
                                  val (bytes, pRows) = pageArr(pi)
                                  var r = 0
                                  while (r < pRows && !bad && validData.get()) {
                                    if (bytes.remaining() < 4) {
                                      bad = true
                                    } else {
                                      val len = Integer.reverseBytes(bytes.getInt())
                                      if (!addKey(bytes, len)) bad = true
                                      if (!bad) bytes.position(bytes.position() + len)
                                    }
                                    r += 1
                                  }
                                  if (bytes.hasRemaining) bad = true
                                  pi += 1
                                }
                              case None =>
                                val conv = new PrimitiveConverter {
                                  override def addBinary(value: Binary): Unit = {
                                    if (!addKey(
                                        value.toByteBuffer.order(ByteOrder.BIG_ENDIAN),
                                        value.length())) {
                                      bad = true
                                    }
                                  }
                                }
                                val cr = new ColumnReaderImpl(colDesc, pr, conv, createdBy)
                                var r = 0L
                                while (r < rgRows && !bad && validData.get()) {
                                  if (cr.getCurrentDefinitionLevel != maxDef) {
                                    bad = true
                                  } else {
                                    cr.writeCurrentValueToConverter()
                                  }
                                  cr.consume()
                                  r += 1L
                                }
                            }
                            if (bad) validData.set(false)
                          }
                          pages = if (validData.get()) reader.readNextRowGroup() else null
                        }
                        if (localRows != fRowsExpected) validData.set(false)
                        else decodedCount.addAndGet(localRows)
                    }
                  }
              }
            }
          }

          if (!validData.get() || decodedCount.get() != totalRows) {
            false
          } else {
            val fileBuckets = allThreadBuckets.asScala.toArray
            java.util.stream.IntStream.range(0, numBuckets).parallel().allMatch { b =>
              if (!validData.get()) {
                false
              } else {
                var nKeys = 0
                var f = 0
                while (f < fileBuckets.length) {
                  nKeys += fileBuckets(f)(b).len / words
                  f += 1
                }
                if (nKeys <= 1) {
                  true
                } else if (compact) {
                  val keys = new Array[Long](nKeys)
                  var outPos = 0
                  var fi = 0
                  while (fi < fileBuckets.length) {
                    val buf = fileBuckets(fi)(b)
                    val lim = buf.len
                    if (lim > 0) {
                      System.arraycopy(buf.data, 0, keys, outPos, lim)
                      outPos += lim
                    }
                    fileBuckets(fi)(b) = null
                    fi += 1
                  }
                  java.util.Arrays.sort(keys)
                  var ok = true
                  var idx = 1
                  while (idx < nKeys && ok) {
                    if (keys(idx) == keys(idx - 1)) {
                      ok = false
                      validData.set(false)
                    }
                    idx += 1
                  }
                  ok
                } else {
                  val rawCap = java.lang.Integer.highestOneBit(nKeys * 2) << 1
                  val cap = math.max(16, rawCap)
                  val mask = cap - 1
                  val occupied = new java.util.BitSet(cap)
                  val tableLo = new Array[Long](cap)
                  val tableHi = if (compact) null else new Array[Long](cap)
                  var ok = true
                  var fi = 0
                  while (fi < fileBuckets.length && ok && validData.get()) {
                    val buf = fileBuckets(fi)(b)
                    val arr = buf.data
                    val lim = buf.len
                    var pos = 0
                    while (pos < lim && ok) {
                      val lo = arr(pos)
                      val hi = if (compact) first else arr(pos + 1)
                      var mix = (lo ^ java.lang.Long.rotateLeft(hi, 27)) * 0xc4ceb9fe1a85ec53L
                      mix ^= (mix >>> 33)
                      var slot = (mix.toInt ^ (mix >>> 32).toInt) & mask
                      while (occupied.get(slot) && ok) {
                        if (tableLo(slot) == lo && (compact || tableHi(slot) == hi)) {
                          ok = false
                          validData.set(false)
                        } else {
                          slot = (slot + 1) & mask
                        }
                      }
                      if (ok) {
                        occupied.set(slot)
                        tableLo(slot) = lo
                        if (!compact) tableHi(slot) = hi
                      }
                      pos += words
                    }
                    fi += 1
                  }
                  ok
                }
              }
            } && validData.get()
          }
        }
      } catch {
        case NonFatal(_) => false
      }
    }
  }

  def lookupVerifiedDenseUniqueRange(
      fs: HadoopFsRelation,
      colName: String): Option[(Long, Long)] = {
    val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
    if (rootKey.isEmpty || fs.partitionSchema.nonEmpty) {
      None
    } else {
      val cacheKey = (rootKey, colName)
      val cached = denseUniqueRangeCache.get(cacheKey)
      if (cached != null) {
        cached
      } else {
        val fut = new java.util.concurrent.CompletableFuture[Option[(Long, Long)]]()
        val prev = inFlightDenseUnique.putIfAbsent(cacheKey, fut)
        if (prev != null) {
          prev.join()
        } else {
          try {
            val computed = verifyDenseUniqueParquetRange(fs, colName)
            denseUniqueRangeCache.putIfAbsent(cacheKey, computed)
            fut.complete(computed)
            computed
          } catch {
            case t: Throwable =>
              fut.completeExceptionally(t)
              throw t
          } finally {
            inFlightDenseUnique.remove(cacheKey, fut)
          }
        }
      }
    }
  }

  private def verifyDenseUniqueParquetRange(
      fs: HadoopFsRelation,
      colName: String): Option[(Long, Long)] = {
    val fieldOpt = fs.dataSchema.fields.find(_.name == colName)
    val isIntegral = fieldOpt.exists { f =>
      f.dataType == IntegerType || f.dataType == LongType
    }
    val allFiles = fs.location.inputFiles
    if (!isIntegral || allFiles.isEmpty) {
      None
    } else if (getOrComputeStats(fs.sparkSession, fs).exists { st =>
        st.rowCount.exists(rc => rc <= 0 || rc > BigInt(MAX_DENSE_PK_ROWS) * 2) ||
          st.colStats.get(colName).exists { cs =>
            cs.nullCount.exists(_ > 0) || (for {
              dt <- fieldOpt.map(_.dataType)
              loStr <- cs.min
              hiStr <- cs.max
              (lo, hi) <- parseLongBounds(dt, loStr, hiStr)
            } yield hi < lo || BigInt(hi) - BigInt(lo) + 1 > BigInt(MAX_DENSE_PK_ROWS))
              .getOrElse(false)
          }
      }) {
      None
    } else {
      try {
        val hadoopConf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
        val footerMeta = new java.util.concurrent.ConcurrentLinkedQueue[
          (Path, org.apache.parquet.hadoop.metadata.ParquetMetadata, Long, Long, Long)]()
        val okFooters = new java.util.concurrent.atomic.AtomicBoolean(true)

        java.util.Arrays.stream(allFiles).parallel().forEach { fileStr =>
          if (okFooters.get()) {
            val p = new Path(fileStr)
            val meta = getOrReadUnfilteredFooter(p, hadoopConf)
            var fRows = 0L
            var fMin = Long.MaxValue
            var fMax = Long.MinValue
            val blocks = meta.getBlocks.asScala
            blocks.foreach { blk =>
              fRows += blk.getRowCount
              val colOpt = blk.getColumns.asScala.find { c =>
                val pa = c.getPath.toArray
                pa.length == 1 && pa(0) == colName
              }
              colOpt match {
                case Some(cm) =>
                  val st = cm.getStatistics
                  if (st == null || !st.hasNonNullValue || st.getNumNulls != 0L) {
                    okFooters.set(false)
                  } else {
                    val lo = st.genericGetMin match {
                      case n: Number => n.longValue()
                      case _ => okFooters.set(false); 0L
                    }
                    val hi = st.genericGetMax match {
                      case n: Number => n.longValue()
                      case _ => okFooters.set(false); -1L
                    }
                    fMin = math.min(fMin, lo)
                    fMax = math.max(fMax, hi)
                  }
                case None =>
                  okFooters.set(false)
              }
            }
            if (fRows > 0L) {
              footerMeta.add((p, meta, fRows, fMin, fMax))
            }
          }
        }

        val entries = footerMeta.asScala.toArray.sortBy(_._4)
        if (!okFooters.get() || entries.isEmpty) {
          None
        } else {
          val totalRows = entries.map(_._3).sum
          val globalMin = entries.map(_._4).min
          val globalMax = entries.map(_._5).max
          val span = globalMax - globalMin + 1L
          if (totalRows <= 0L || totalRows > MAX_DENSE_PK_ROWS || span != totalRows) {
            None
          } else {
            // When files tile the key range, each worker can prove uniqueness in its
            // own interval. Still check every decoded value against that interval.
            // Interleaved files need the shared bitmap to detect cross-file duplicates.
            val tiled = entries.forall { case (_, _, rows, lo, hi) =>
              lo <= hi && hi - lo + 1L == rows
            } && entries.iterator.zip(entries.iterator.drop(1)).forall { case (a, b) =>
              a._5 < b._4
            }
            val sharedAtomicBits = if (tiled) {
              null
            } else {
              new java.util.concurrent.atomic.AtomicLongArray(((span + 63L) >>> 6).toInt)
            }
            val validData = new java.util.concurrent.atomic.AtomicBoolean(true)
            val readRowsSum = new java.util.concurrent.atomic.AtomicLong(0L)

            val readers = new ParquetKeyReaderFactory
            if (entries.length == 1 && entries(0)._2.getBlocks.size() > 1 &&
                !canScanLocalSnappyIntegralFile(entries(0)._1, entries(0)._2, colName)) {
              val (path, meta, _, _, _) = entries(0)
              val numRgs = meta.getBlocks.size()
              val fullSchema = meta.getFileMetaData.getSchema
              val createdBy = VersionParser.parse(meta.getFileMetaData.getCreatedBy)
              val colDescOpt = fullSchema.getColumns.asScala.find { cd =>
                val pa = cd.getPath
                pa.length == 1 && pa(0) == colName
              }
              colDescOpt match {
                case None =>
                  validData.set(false)
                case Some(colDesc) =>
                  val idx = fullSchema.getFieldIndex(colName)
                  val projSchema = new org.apache.parquet.schema.MessageType(
                    fullSchema.getName, fullSchema.getType(idx))
                  val maxDef = colDesc.getMaxDefinitionLevel
                  val rgBounds = meta.getBlocks.asScala.map { blk =>
                    val stOpt = blk.getColumns.asScala.find { c =>
                      val pa = c.getPath.toArray
                      pa.length == 1 && pa(0) == colName
                    }.flatMap(cm => Option(cm.getStatistics))
                    val lo = stOpt.map(_.genericGetMin).collect {
                      case n: Number => n.longValue()
                    }.getOrElse(0L)
                    val hi = stOpt.map(_.genericGetMax).collect {
                      case n: Number => n.longValue()
                    }.getOrElse(-1L)
                    (blk.getRowCount, lo, hi)
                  }.toArray
                  val rgSorted = rgBounds.sortBy(_._2)
                  val rgTiled = rgBounds.forall { case (rows, lo, hi) =>
                    rows > 0L && lo <= hi && hi - lo + 1L == rows
                  } && rgSorted.iterator.zip(rgSorted.iterator.drop(1)).forall { case (a, b) =>
                    a._3 < b._2
                  }
                  if (hasInsufficientFirstRgDict(path, meta, colName)) {
                    validData.set(false)
                  } else {
                  val sharedBitsOpt = if (rgTiled) None else Some(new java.util.BitSet(span.toInt))
                  java.util.stream.IntStream.range(0, numRgs).parallel().forEach { rgIdx =>
                    if (validData.get()) {
                      val (rgExpectedRows, rgLo, _) = rgBounds(rgIdx)
                      val localBase = if (rgTiled) rgLo else globalMin
                      val localWidth = if (rgTiled) rgExpectedRows else span
                      val rgBits = new java.util.BitSet(localWidth.toInt)
                      var rgCount = 0L
                      var dupOrOut = false
                      Arm.withResource(openKeyReader(readers, hadoopConf, path, meta)) { reader =>
                        reader.setRequestedSchema(projSchema)
                        val pages = reader.readRowGroup(rgIdx)
                        if (pages == null) {
                          dupOrOut = true
                        } else {
                          val rgRows = pages.getRowCount
                          val pr = pages.getPageReader(colDesc)
                          def addRgKey(value: Long): Unit = {
                            val off = value - localBase
                            if (off < 0L || off >= localWidth || rgBits.get(off.toInt)) {
                              dupOrOut = true
                            } else {
                              rgBits.set(off.toInt)
                              rgCount += 1L
                            }
                          }
                          val dictPage = pr.readDictionaryPage()
                          val bpk = colDesc.getPrimitiveType.getPrimitiveTypeName match {
                            case PrimitiveTypeName.INT32 => Integer.BYTES
                            case PrimitiveTypeName.INT64 => java.lang.Long.BYTES
                            case _ => 0
                          }
                          if (dictPage != null && bpk != 0 && colDesc.getMaxRepetitionLevel == 0) {
                            val dSize = dictPage.getDictionarySize
                            val blkCm = meta.getBlocks.get(rgIdx).getColumns.asScala.find { c =>
                              val pa = c.getPath.toArray
                              pa.length == 1 && pa(0) == colName
                            }.orNull
                            if (dSize.toLong < rgRows && isPureDictionaryChunk(blkCm)) {
                              dupOrOut = true
                              validData.set(false)
                            } else {
                              val dict = dictPage.getEncoding.initDictionary(colDesc, dictPage)
                              val usedWords = new Array[Long](((dSize.toLong + 63L) >>> 6).toInt)
                              var remRows = 0L
                              var dp = if (dSize.toLong < rgRows) null else pr.readPage()
                              var fallback = dSize.toLong < rgRows
                              while (dp != null && !dupOrOut && !fallback) {
                                dp match {
                                  case v1: DataPageV1
                                      if v1.getValueEncoding.usesDictionary &&
                                         (maxDef == 0 ||
                                           (maxDef == 1 && v1.getDlEncoding == Encoding.RLE)) =>
                                    val pRows = v1.getValueCount
                                    val in = v1.getBytes.toInputStream
                                    val allPres = maxDef == 0 || {
                                      var v = pRows << 1
                                      var expBytes = 2
                                      var tmp = v
                                      while ((tmp & ~0x7f) != 0) {
                                        expBytes += 1
                                        tmp >>>= 7
                                      }
                                      if (in.available() < 4 + expBytes ||
                                          BytesUtils.readIntLittleEndian(in) != expBytes) {
                                        false
                                      } else {
                                        var ok = true
                                        while ((v & ~0x7f) != 0 && ok) {
                                          if (in.read() != ((v & 0x7f) | 0x80)) ok = false
                                          v >>>= 7
                                        }
                                        if (ok && in.read() != (v & 0x7f)) ok = false
                                        if (ok && in.read() != 1) ok = false
                                        ok
                                      }
                                    }
                                    if (!allPres) {
                                      fallback = true
                                    } else {
                                      val vr = v1.getValueEncoding.getDictionaryBasedValuesReader(
                                        colDesc, org.apache.parquet.column.ValuesType.VALUES, dict)
                                      vr.initFromPage(pRows, in)
                                      var i = 0
                                      while (i < pRows && !dupOrOut) {
                                        val id = vr.readValueDictionaryId()
                                        if (id < 0 || id >= dSize) {
                                          dupOrOut = true
                                        } else {
                                          val wIdx = id >>> 6
                                          val bit = 1L << (id & 63)
                                          val prev = usedWords(wIdx)
                                          if ((prev & bit) != 0L) {
                                            dupOrOut = true
                                          } else {
                                            usedWords(wIdx) = prev | bit
                                          }
                                        }
                                        i += 1
                                      }
                                      remRows += pRows.toLong
                                    }
                                  case _ =>
                                    fallback = true
                                }
                                dp = if (!dupOrOut && !fallback) pr.readPage() else null
                              }
                              if (!fallback && !dupOrOut && remRows == rgRows) {
                                var di = 0
                                while (di < dSize && !dupOrOut) {
                                  if ((usedWords(di >>> 6) & (1L << (di & 63))) != 0L) {
                                    val kv = if (bpk == Integer.BYTES) {
                                      dict.decodeToInt(di).toLong
                                    } else {
                                      dict.decodeToLong(di)
                                    }
                                    addRgKey(kv)
                                  }
                                  di += 1
                                }
                              }
                              if (fallback) {
                                rgBits.clear()
                                rgCount = 0L
                                Arm.withResource(
                                    openKeyReader(readers, hadoopConf, path, meta)) { r2 =>
                                  r2.setRequestedSchema(projSchema)
                                  val p2 = r2.readRowGroup(rgIdx)
                                  val conv = new PrimitiveConverter {
                                    override def addInt(value: Int): Unit = addRgKey(value.toLong)
                                    override def addLong(value: Long): Unit = addRgKey(value)
                                  }
                                  val cr = new ColumnReaderImpl(
                                    colDesc, p2.getPageReader(colDesc), conv, createdBy)
                                  var r = 0L
                                  while (r < rgRows && !dupOrOut) {
                                    if (cr.getCurrentDefinitionLevel != maxDef) dupOrOut = true
                                    else cr.writeCurrentValueToConverter()
                                    cr.consume()
                                    r += 1L
                                  }
                                }
                              } else if (remRows != rgRows) {
                                dupOrOut = true
                              }
                            }
                          } else {
                            val replay = new PageReader {
                              override def readDictionaryPage(): DictionaryPage = dictPage
                              override def getTotalValueCount: Long = pr.getTotalValueCount
                              override def readPage(): DataPage = pr.readPage()
                            }
                            val conv = new PrimitiveConverter {
                              override def addInt(value: Int): Unit = addRgKey(value.toLong)
                              override def addLong(value: Long): Unit = addRgKey(value)
                            }
                            val cr = new ColumnReaderImpl(colDesc, replay, conv, createdBy)
                            var r = 0L
                            while (r < rgRows && !dupOrOut) {
                              if (cr.getCurrentDefinitionLevel != maxDef) {
                                dupOrOut = true
                              } else {
                                cr.writeCurrentValueToConverter()
                              }
                              cr.consume()
                              r += 1L
                            }
                          }
                        }
                      }
                      if (dupOrOut || (rgTiled && rgCount != localWidth)) {
                        validData.set(false)
                      } else {
                        readRowsSum.addAndGet(rgCount)
                        sharedBitsOpt.foreach { sharedBits =>
                          sharedBits.synchronized {
                            if (sharedBits.intersects(rgBits)) validData.set(false)
                            else sharedBits.or(rgBits)
                          }
                        }
                      }
                    }
                  }
                  sharedBitsOpt.foreach { sharedBits =>
                    if (sharedBits.cardinality().toLong != totalRows) {
                      validData.set(false)
                    } else if (sharedAtomicBits != null) {
                      val words = sharedBits.toLongArray
                      var wi = 0
                      while (wi < words.length) {
                        sharedAtomicBits.set(wi, words(wi))
                        wi += 1
                      }
                    }
                  }
                  }
              }
            } else {
            java.util.stream.IntStream.range(0, entries.length).parallel().forEach { file =>
              val entry = entries(file)
              val path = entry._1
              val meta = entry._2
              if (validData.get()) {
                val lower = if (tiled) entry._4 else globalMin
                val width = if (tiled) entry._3 else span
                val localWords = if (tiled) new Array[Long](((width + 63L) >>> 6).toInt) else null
                var localCount = 0L
                def addKey(value: Long): Boolean = {
                  val off = value - lower
                  if (off < 0L || off >= width) {
                    false
                  } else {
                    val idx = off.toInt
                    val wIdx = idx >>> 6
                    val bit = 1L << (idx & 63)
                    if (tiled) {
                      val prev = localWords(wIdx)
                      if ((prev & bit) != 0L) {
                        false
                      } else {
                        localWords(wIdx) = prev | bit
                        localCount += 1L
                        true
                      }
                    } else {
                      var cur = sharedAtomicBits.get(wIdx)
                      while ((cur & bit) == 0L &&
                          !sharedAtomicBits.compareAndSet(wIdx, cur, cur | bit)) {
                        cur = sharedAtomicBits.get(wIdx)
                      }
                      if ((cur & bit) != 0L) {
                        false
                      } else {
                        localCount += 1L
                        true
                      }
                    }
                  }
                }

                scanLocalSnappyIntegralFile(path, meta, colName, addKey) match {
                  case Some(ok) =>
                    if (!ok) validData.set(false)
                  case None =>
                    val fastOpt = readLocalSnappyPlainFile(path, meta, colName).flatMap {
                      case (colDesc, rgPages) =>
                        val bpk = colDesc.getPrimitiveType.getPrimitiveTypeName match {
                          case PrimitiveTypeName.INT32 => Integer.BYTES
                          case PrimitiveTypeName.INT64 => java.lang.Long.BYTES
                          case _ => 0
                        }
                        if (bpk == 0) None else Some((bpk, rgPages))
                    }

                    fastOpt match {
                  case Some((bytesPerKey, rgPages)) =>
                    var dupOrOut = false
                    var rgi = 0
                    while (rgi < rgPages.length && !dupOrOut && validData.get()) {
                      val pageArr = rgPages(rgi)
                      var pi = 0
                      while (pi < pageArr.length && !dupOrOut && validData.get()) {
                        val (bytes, pRows) = pageArr(pi)
                        if (bytes.remaining() != pRows.toLong * bytesPerKey) {
                          dupOrOut = true
                        } else if (ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN &&
                            bytes.hasArray) {
                          import org.apache.spark.unsafe.Platform
                          val arr = bytes.array()
                          val base = Platform.BYTE_ARRAY_OFFSET.toLong
                          var off = bytes.arrayOffset() + bytes.position()
                          val endOff = off + bytes.remaining()
                          if (bytesPerKey == Integer.BYTES) {
                            while (off < endOff && !dupOrOut) {
                              if (!addKey(Platform.getInt(arr, base + off).toLong)) {
                                dupOrOut = true
                              }
                              off += 4
                            }
                          } else {
                            while (off < endOff && !dupOrOut) {
                              if (!addKey(Platform.getLong(arr, base + off))) {
                                dupOrOut = true
                              }
                              off += 8
                            }
                          }
                        } else {
                          bytes.order(ByteOrder.LITTLE_ENDIAN)
                          if (bytesPerKey == Integer.BYTES) {
                            while (bytes.hasRemaining && !dupOrOut) {
                              if (!addKey(bytes.getInt().toLong)) dupOrOut = true
                            }
                          } else {
                            while (bytes.hasRemaining && !dupOrOut) {
                              if (!addKey(bytes.getLong())) dupOrOut = true
                            }
                          }
                        }
                        pi += 1
                      }
                      rgi += 1
                    }
                    if (dupOrOut) validData.set(false)

                  case None =>
                    if (hasInsufficientFirstRgDict(path, meta, colName)) {
                      validData.set(false)
                    } else {
                    Arm.withResource(openKeyReader(readers, hadoopConf, path, meta)) { reader =>
                      val fullSchema = reader.getFooter.getFileMetaData.getSchema
                      val createdBy =
                        VersionParser.parse(reader.getFooter.getFileMetaData.getCreatedBy)
                      val colDescOpt = fullSchema.getColumns.asScala.find { cd =>
                        val pa = cd.getPath
                        pa.length == 1 && pa(0) == colName
                      }
                      colDescOpt match {
                        case None =>
                          validData.set(false)
                        case Some(colDesc) =>
                          val idx = fullSchema.getFieldIndex(colName)
                          val projSchema =
                            new org.apache.parquet.schema.MessageType(
                              fullSchema.getName, fullSchema.getType(idx))
                          reader.setRequestedSchema(projSchema)
                          val maxDef = colDesc.getMaxDefinitionLevel
                          val bytesPerKey = colDesc.getPrimitiveType.getPrimitiveTypeName match {
                            case PrimitiveTypeName.INT32 => Integer.BYTES
                            case PrimitiveTypeName.INT64 => java.lang.Long.BYTES
                            case _ => 0
                          }
                          var pages = reader.readNextRowGroup()
                          while (pages != null && validData.get()) {
                            val rgRows = pages.getRowCount
                            val pr = new KeyPages(pages.getPageReader(colDesc))
                            var dupOrOut = false
                            val plain = if (bytesPerKey != 0 &&
                                colDesc.getMaxRepetitionLevel == 0) {
                              pr.plainPages(rgRows, maxDef)
                            } else {
                              None
                            }
                            plain match {
                              case Some(pageArr) =>
                                var pi = 0
                                while (pi < pageArr.length && !dupOrOut) {
                                  val (bytes, pRows) = pageArr(pi)
                                  bytes.order(ByteOrder.LITTLE_ENDIAN)
                                  if (bytes.remaining() != pRows.toLong * bytesPerKey) {
                                    dupOrOut = true
                                  } else if (bytesPerKey == Integer.BYTES) {
                                    while (bytes.hasRemaining && !dupOrOut) {
                                      if (!addKey(bytes.getInt().toLong)) dupOrOut = true
                                    }
                                  } else {
                                    while (bytes.hasRemaining && !dupOrOut) {
                                      if (!addKey(bytes.getLong())) dupOrOut = true
                                    }
                                  }
                                  pi += 1
                                }
                              case None =>
                                val conv = new PrimitiveConverter {
                                  override def addInt(value: Int): Unit = {
                                    if (!addKey(value.toLong)) dupOrOut = true
                                  }
                                  override def addLong(value: Long): Unit = {
                                    if (!addKey(value)) dupOrOut = true
                                  }
                                }
                                val cr = new ColumnReaderImpl(colDesc, pr, conv, createdBy)
                                var r = 0L
                                while (r < rgRows && !dupOrOut) {
                                  if (cr.getCurrentDefinitionLevel != maxDef) {
                                    dupOrOut = true
                                  } else {
                                    cr.writeCurrentValueToConverter()
                                  }
                                  cr.consume()
                                  r += 1L
                                }
                            }
                            if (dupOrOut) validData.set(false)
                            pages = if (validData.get()) reader.readNextRowGroup() else null
                          }
                      }
                    }
                    }
                }
                }
                if (validData.get()) {
                  if (tiled && localCount != width) {
                    validData.set(false)
                  } else {
                    readRowsSum.addAndGet(localCount)
                  }
                }
              }
            }
            }

            if (validData.get() && readRowsSum.get() == totalRows) {
              val cardOk = if (sharedAtomicBits == null) {
                true
              } else {
                var card = 0L
                var wi = 0
                val nWords = sharedAtomicBits.length()
                while (wi < nWords) {
                  card += java.lang.Long.bitCount(sharedAtomicBits.get(wi))
                  wi += 1
                }
                card == totalRows
              }
              if (cardOk) Some((globalMin, globalMax)) else None
            } else {
              None
            }
          }
        }
      } catch {
        case NonFatal(_) => None
      }
    }
  }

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

  def lookupParquetRowCount(fs: HadoopFsRelation): Option[BigInt] = {
    getOrComputeStats(fs.sparkSession, fs).flatMap(_.rowCount)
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
        val fut = new java.util.concurrent.CompletableFuture[Option[CatalogStatistics]]()
        val prev = inFlightStats.putIfAbsent(rootKey, fut)
        if (prev != null) {
          prev.join()
        } else {
          try {
            val hadoopConf = session.sessionState.newHadoopConfWithOptions(fs.options)
            val computed = computeStatsFromParquet(hadoopConf, fs)
            computed.foreach(s => statsCache.putIfAbsent(rootKey, s))
            fut.complete(computed)
            computed
          } catch {
            case NonFatal(e) =>
              logWarning(s"Failed to derive Parquet footer stats for $rootKey", e)
              fut.complete(None)
              None
          } finally {
            inFlightStats.remove(rootKey, fut)
          }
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
              footerList.add((p, getOrReadUnfilteredFooter(p, hadoopConf)))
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
        sampleFirstRowGroup(hadoopConf, footers.head._1, footers.head._2, fieldsByName)
        val rootKeyForSample = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
        if (rootKeyForSample.nonEmpty && fs.partitionSchema.isEmpty) {
          fieldsByName.foreach { case (colName, acc) =>
            if (acc.sampleTotal > 1 && acc.sampleDistinct < acc.sampleTotal) {
              nonUniqueSampleCols.putIfAbsent((rootKeyForSample, colName), java.lang.Boolean.TRUE)
            }
          }
        }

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
        val resultStats = CatalogStatistics(
          sizeInBytes = estBytes,
          rowCount = Some(totalRows),
          colStats = colStatsMap.toMap)
        if (rootKeyForSample.nonEmpty) {
          statsCache.putIfAbsent(rootKeyForSample, resultStats)
        }
        maybePrewarmSessionAndKeysAsync(fs, rootKeyForSample, totalRowsLong, fieldsByName)
        Some(resultStats)
      }
    }
  }

  private val prewarmExecutor = java.util.concurrent.Executors.newFixedThreadPool(
    8,
    new java.util.concurrent.ThreadFactory {
      private val seq = new java.util.concurrent.atomic.AtomicInteger(0)
      override def newThread(r: Runnable): Thread = {
        val t = new Thread(r, s"rapids-driver-meta-prewarm-${seq.getAndIncrement()}")
        t.setDaemon(true)
        t
      }
    })

  def hasVerifiedZeroNulls(
      fs: HadoopFsRelation,
      colName: String): Boolean = {
    if (!fs.fileFormat.isInstanceOf[ParquetFileFormat] || fs.partitionSchema.nonEmpty) {
      false
    } else {
      val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
      if (rootKey.isEmpty) {
        false
      } else {
        val cKey = (rootKey, colName)
        val cached = zeroNullColCache.get(cKey)
        if (cached != null) {
          cached.booleanValue()
        } else if (java.lang.Boolean.TRUE == verifiedUniqueColCache.get(cKey) ||
            Option(denseUniqueRangeCache.get(cKey)).exists(_.isDefined)) {
          zeroNullColCache.putIfAbsent(cKey, java.lang.Boolean.TRUE)
          true
        } else if (Option(statsCache.get(rootKey))
            .flatMap(_.colStats.get(colName))
            .flatMap(_.nullCount)
            .exists(_ > 0)) {
          zeroNullColCache.putIfAbsent(cKey, java.lang.Boolean.FALSE)
          false
        } else {
          val allFiles = fs.location.inputFiles
          val res = allFiles.nonEmpty && allFiles.length <= 512 && {
            try {
              val hadoopConf = fs.sparkSession.sessionState.newHadoopConfWithOptions(fs.options)
              java.util.Arrays.stream(allFiles).parallel().allMatch(
                new java.util.function.Predicate[String] {
                  override def test(uri: String): Boolean = {
                    try {
                      val meta = getOrReadUnfilteredFooter(new Path(uri), hadoopConf)
                      meta != null && meta.getBlocks.asScala.forall { blk =>
                        blk.getRowCount == 0L || blk.getColumns.asScala.exists { cm =>
                          val pa = cm.getPath.toArray
                          pa.length == 1 && pa(0) == colName && {
                            val st = cm.getStatistics
                            st != null && st.isNumNullsSet && st.getNumNulls == 0L
                          }
                        }
                      }
                    } catch {
                      case NonFatal(_) => false
                    }
                  }
                })
            } catch {
              case NonFatal(_) => false
            }
          }
          zeroNullColCache.putIfAbsent(cKey, java.lang.Boolean.valueOf(res))
          res
        }
      }
    }
  }

  private def maybeWarmSessionPlanningAsync(session: SparkSession): Unit = {
    if (session != null &&
        !session.sparkContext.isLocal &&
        sessionPlanWarmed.compareAndSet(false, true)) {
      prewarmExecutor.submit(new Runnable {
        override def run(): Unit = {
          try {
            com.nvidia.spark.rapids.shims.SparkShimImpl.warmupSessionPlan(session)
          } catch {
            case NonFatal(_) =>
          }
        }
      })
    }
  }

  private def prewarmInnerRelationsAsync(session: SparkSession, plan: LogicalPlan): Unit = {
    if (session != null && !session.sparkContext.isLocal) {
      plan.innerChildren.foreach {
        case lp: LogicalPlan => prewarmPlanRelationsAsync(session, lp)
        case _ =>
      }
    }
  }

  private def prewarmPlanRelationsAsync(session: SparkSession, plan: LogicalPlan): Unit = {
    if (session != null && !session.sparkContext.isLocal) {
      def visit(lp: LogicalPlan): Unit = {
        lp match {
          case lr: LogicalRelation if lr.resolved =>
            lr.relation match {
              case fs: HadoopFsRelation
                  if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                     fs.partitionSchema.isEmpty =>
                val rk = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
                if (rk.nonEmpty &&
                    prewarmSubmittedRoots.putIfAbsent(rk, java.lang.Boolean.TRUE) == null) {
                  prewarmExecutor.submit(new Runnable {
                    override def run(): Unit = {
                      try {
                        org.apache.spark.sql.rapids.GpuFileSourceScanExec
                          .prewarmUnpartitionedSplits(session, fs)
                        if (fs.location.sizeInBytes <= MAX_EAGER_PREWARM_STATS_BYTES) {
                          val _ = getOrComputeStats(session, fs)
                        }
                      } catch {
                        case NonFatal(_) =>
                      }
                    }
                  })
                }
              case _ =>
            }
          case _ =>
        }
        lp.children.foreach(visit)
        lp.innerChildren.foreach {
          case innerLp: LogicalPlan => visit(innerLp)
          case _ =>
        }
        if (lp.containsPattern(PLAN_EXPRESSION)) {
          lp.expressions.foreach(_.foreach {
            case sub: SubqueryExpression if sub.plan.resolved => visit(sub.plan)
            case _ =>
          })
        }
      }
      visit(plan)
    }
  }

  private def maybePrewarmSessionAndKeysAsync(
      fs: HadoopFsRelation,
      rootKey: String,
      totalRowsLong: Long,
      fieldsByName: Map[String, ColAcc]): Unit = {
    val session = fs.sparkSession
    if (session != null && !session.sparkContext.isLocal) {
      if (rootKey.nonEmpty && fs.partitionSchema.isEmpty) {
        prewarmExecutor.submit(new Runnable {
          override def run(): Unit = {
            try {
              org.apache.spark.sql.rapids.GpuFileSourceScanExec
                .prewarmUnpartitionedSplits(session, fs)
            } catch {
              case NonFatal(_) =>
            }
          }
        })
      }
      if (rootKey.nonEmpty && fs.partitionSchema.isEmpty &&
          totalRowsLong > 0L && totalRowsLong <= MAX_EAGER_PREWARM_PK_ROWS) {
        fieldsByName.foreach { case (colName, acc) =>
          if (acc.nulls == 0L && (acc.sampleTotal <= 1 || acc.sampleDistinct == acc.sampleTotal)) {
            val dt = acc.field.dataType
            val isDenseIntCand = (dt == IntegerType || dt == LongType) &&
              acc.hasMinMax && acc.maxLong >= acc.minLong && {
                val sp = acc.maxLong - acc.minLong + 1L
                sp >= totalRowsLong && sp <= MAX_DENSE_PK_ROWS && sp <= totalRowsLong * 4L
              }
            val isStringKeyCand = dt == StringType &&
              totalRowsLong <= MAX_STRING_UNIQUE_ROWS &&
              (colName.endsWith("_id") || colName.endsWith("id"))
            if (isDenseIntCand && !denseUniqueRangeCache.containsKey((rootKey, colName))) {
              prewarmExecutor.submit(new Runnable {
                override def run(): Unit = {
                  try {
                    val _ = lookupVerifiedDenseUniqueRange(fs, colName)
                  } catch {
                    case NonFatal(_) =>
                  }
                }
              })
            } else if (isStringKeyCand &&
                !verifiedUniqueColCache.containsKey((rootKey, colName))) {
              prewarmExecutor.submit(new Runnable {
                override def run(): Unit = {
                  try {
                    val _ = lookupVerifiedUniqueColumn(fs, colName)
                  } catch {
                    case NonFatal(_) =>
                  }
                }
              })
            }
          }
        }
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

  private def readSamplePageReaderFromChannel(
      fc: java.nio.channels.FileChannel,
      cm: org.apache.parquet.hadoop.metadata.ColumnChunkMetaData,
      limit: Int): Option[PageReader] = {
    try {
      val codec = cm.getCodec
      val isSnappy = codec == org.apache.parquet.hadoop.metadata.CompressionCodecName.SNAPPY
      val isUncomp = codec == org.apache.parquet.hadoop.metadata.CompressionCodecName.UNCOMPRESSED
      if ((!isSnappy && !isUncomp) || cm.getTotalSize <= 0L) {
        None
      } else {
        val startOff = if (cm.hasDictionaryPage && cm.getDictionaryPageOffset > 0L &&
            cm.getDictionaryPageOffset < cm.getFirstDataPageOffset) {
          cm.getDictionaryPageOffset
        } else {
          cm.getFirstDataPageOffset
        }
        if (startOff <= 0L) {
          None
        } else {
          val chunkEnd = startOff + cm.getTotalSize
          var pos = startOff
          var dictPage: DictionaryPage = null
          val dataPages = new java.util.ArrayDeque[DataPage]()
          var collectedValues = 0L
          val hdrBuf = new Array[Byte](512)
          while (pos < chunkEnd && collectedValues < limit.toLong) {
            val hdrReadLen = math.min(hdrBuf.length.toLong, chunkEnd - pos).toInt
            val hDst = ByteBuffer.wrap(hdrBuf, 0, hdrReadLen)
            var hPos = pos
            while (hDst.hasRemaining) {
              val n = fc.read(hDst, hPos)
              if (n <= 0) return None
              hPos += n
            }
            val bais = new java.io.ByteArrayInputStream(hdrBuf, 0, hdrReadLen)
            val ph = org.apache.parquet.format.Util.readPageHeader(bais)
            val hdrLen = hdrReadLen - bais.available()
            val compLen = ph.getCompressed_page_size
            val uncompLen = ph.getUncompressed_page_size
            if (ph.isSetCrc || compLen <= 0 || uncompLen <= 0 || uncompLen > (1 << 26) ||
                pos + hdrLen + compLen > chunkEnd) {
              return None
            }
            val compBytes = new Array[Byte](compLen)
            val cDst = ByteBuffer.wrap(compBytes)
            var cPos = pos + hdrLen
            while (cDst.hasRemaining) {
              val n = fc.read(cDst, cPos)
              if (n <= 0) return None
              cPos += n
            }
            val rawBytes = if (isUncomp) {
              if (compLen != uncompLen) return None
              compBytes
            } else {
              val out = new Array[Byte](uncompLen)
              if (org.xerial.snappy.Snappy.uncompress(compBytes, 0, compLen, out, 0) != uncompLen) {
                return None
              }
              out
            }
            ph.getType match {
              case org.apache.parquet.format.PageType.DICTIONARY_PAGE =>
                val dh = ph.getDictionary_page_header
                if (dh == null || dictPage != null) return None
                dictPage = new DictionaryPage(
                  BytesInput.from(rawBytes),
                  uncompLen,
                  dh.getNum_values,
                  Encoding.valueOf(dh.getEncoding.name()))
              case org.apache.parquet.format.PageType.DATA_PAGE =>
                val dh = ph.getData_page_header
                if (dh == null || dh.getNum_values <= 0) return None
                dataPages.addLast(new DataPageV1(
                  BytesInput.from(rawBytes),
                  dh.getNum_values,
                  uncompLen,
                  cm.getStatistics,
                  Encoding.valueOf(dh.getRepetition_level_encoding.name()),
                  Encoding.valueOf(dh.getDefinition_level_encoding.name()),
                  Encoding.valueOf(dh.getEncoding.name())))
                collectedValues += dh.getNum_values.toLong
              case _ =>
                return None
            }
            pos += hdrLen.toLong + compLen.toLong
          }
          if (dataPages.isEmpty) {
            None
          } else {
            val totalVals = cm.getValueCount
            val finalDict = dictPage
            Some(new PageReader {
              override def readDictionaryPage(): DictionaryPage = finalDict
              override def getTotalValueCount: Long = totalVals
              override def readPage(): DataPage = dataPages.pollFirst()
            })
          }
        }
      }
    } catch {
      case NonFatal(_) => None
    }
  }

  private def sampleColumnFromPageReader(
      colDesc: org.apache.parquet.column.ColumnDescriptor,
      pageReader: PageReader,
      createdBy: VersionParser.ParsedVersion,
      limit: Int,
      acc: ColAcc): Unit = {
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

  private def sampleFirstRowGroup(
      hadoopConf: Configuration,
      firstPath: Path,
      firstMeta: org.apache.parquet.hadoop.metadata.ParquetMetadata,
      fieldsByName: Map[String, ColAcc]): Unit = {
    try {
      val blocks = firstMeta.getBlocks
      if (blocks.isEmpty) return
      val rg0 = blocks.get(0)
      val rgRows = rg0.getRowCount
      if (rgRows <= 0L) return
      val limit = math.min(rgRows, MAX_SAMPLE_VALUES.toLong).toInt
      val schema = firstMeta.getFileMetaData.getSchema
      val createdBy = VersionParser.parse(firstMeta.getFileMetaData.getCreatedBy)
      val uri = firstPath.toUri
      val readers = new ParquetKeyReaderFactory

      if (uri.getScheme == "file") {
        val chunkByCol = rg0.getColumns.asScala.flatMap { cm =>
          val pa = cm.getPath.toArray
          if (pa.length == 1) Some(pa(0) -> cm) else None
        }.toMap
        val targets = schema.getColumns.asScala.flatMap { colDesc =>
          val pa = colDesc.getPath
          if (pa.length == 1) {
            fieldsByName.get(pa(0)).map(acc => (pa(0), colDesc, acc))
          } else {
            None
          }
        }.toArray

        Arm.withResource(java.nio.channels.FileChannel.open(
            java.nio.file.Paths.get(uri),
            java.nio.file.StandardOpenOption.READ)) { fc =>
          java.util.stream.IntStream.range(0, targets.length).parallel().forEach { ti =>
            val (colName, colDesc, acc) = targets(ti)
            try {
              val fastPrOpt = chunkByCol.get(colName).flatMap { cm =>
                readSamplePageReaderFromChannel(fc, cm, limit)
              }
              fastPrOpt match {
                case Some(pr) =>
                  sampleColumnFromPageReader(colDesc, pr, createdBy, limit, acc)
                case None =>
                  Arm.withResource(openKeyReader(readers, hadoopConf, firstPath, firstMeta)) { r =>
                    val fIdx = schema.getFieldIndex(colName)
                    val pSchema = new org.apache.parquet.schema.MessageType(
                      schema.getName, schema.getType(fIdx))
                    r.setRequestedSchema(pSchema)
                    val pages = r.readRowGroup(0)
                    if (pages != null) {
                      val pr = pages.getPageReader(colDesc)
                      if (pr != null) {
                        sampleColumnFromPageReader(colDesc, pr, createdBy, limit, acc)
                      }
                    }
                  }
              }
            } catch {
              case NonFatal(_) =>
            }
          }
        }
      } else {
        Arm.withResource(openKeyReader(readers, hadoopConf, firstPath, firstMeta)) { reader =>
          val pages = reader.readNextRowGroup()
          if (pages != null) {
            schema.getColumns.asScala.foreach { colDesc =>
              val pathArr = colDesc.getPath
              if (pathArr.length == 1) {
                fieldsByName.get(pathArr(0)).foreach { acc =>
                  try {
                    val pageReader = pages.getPageReader(colDesc)
                    if (pageReader != null) {
                      sampleColumnFromPageReader(colDesc, pageReader, createdBy, limit, acc)
                    }
                  } catch {
                    case NonFatal(_) =>
                  }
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

/**
 * Pushes selective small Parquet dimension inner joins (e.g. filtered `date_dim` / `time_dim` /
 * `item` in comma-join SQL queries such as TPC-DS Q50, Q17, Q25, Q29) past unfiltered dimensions
 * and directly onto the referenced fact branch of a pure equi-join, without reordering fact-fact
 * joins or touching non-equi joins.
 */
object PushSelectiveDimJoinBelowFactJoinRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{And, Attribute, EqualTo, Expression, IsNotNull}
  import org.apache.spark.sql.catalyst.plans.Inner
  import org.apache.spark.sql.catalyst.plans.logical.{Filter, Join, JoinHint, Project}

  private val MAX_SMALL_DIM_BYTES: Long = 64L * 1024L * 1024L
  private val MAX_SNOWFLAKE_MID_DIM_BYTES: Long = 1024L * 1024L * 1024L
  private val MIN_LARGE_FACT_BYTES: Long = 2L * 1024L * 1024L * 1024L

  private def hasSelectiveExpr(e: Expression): Boolean = e match {
    case And(l, r) => hasSelectiveExpr(l) || hasSelectiveExpr(r)
    case _: IsNotNull => false
    case _ => true
  }

  private def pureParquetScanBytesWithLimit(p: LogicalPlan, maxBytes: Long): Option[Long] =
    p match {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation
              if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                 fs.location.sizeInBytes > 0L &&
                 fs.location.sizeInBytes <= maxBytes =>
            Some(fs.location.sizeInBytes)
          case _ => None
        }
      case Filter(_, child) => pureParquetScanBytesWithLimit(child, maxBytes)
      case Project(_, child) => pureParquetScanBytesWithLimit(child, maxBytes)
      case SubqueryAlias(_, child) => pureParquetScanBytesWithLimit(child, maxBytes)
      case _ => None
    }

  private def pureParquetScanBytes(p: LogicalPlan): Option[Long] =
    pureParquetScanBytesWithLimit(p, MAX_SMALL_DIM_BYTES)

  private def smallJoinedDimSubtreeBytes(p: LogicalPlan): Option[Long] = p match {
    case lr: LogicalRelation =>
      pureParquetScanBytes(lr)
    case Filter(_, child) => smallJoinedDimSubtreeBytes(child)
    case Project(_, child) => smallJoinedDimSubtreeBytes(child)
    case SubqueryAlias(_, child) => smallJoinedDimSubtreeBytes(child)
    case Join(l, r, Inner, Some(c), h)
        if h.leftHint.isEmpty && h.rightHint.isEmpty && isPureEquiAttrCond(c) =>
      for {
        lb <- smallJoinedDimSubtreeBytes(l)
        rb <- smallJoinedDimSubtreeBytes(r)
        if lb + rb <= MAX_SMALL_DIM_BYTES
      } yield lb + rb
    case _ => None
  }

  private def hasAnySelectiveFilter(p: LogicalPlan): Boolean = p.exists {
    case Filter(cond, _) => hasSelectiveExpr(cond)
    case _ => false
  }

  private def isSelectiveSmallParquetDim(p: LogicalPlan): Boolean = {
    pureParquetScanBytes(p).isDefined && hasAnySelectiveFilter(p)
  }

  // A projected dimension key can be cheap to probe even if its Parquet files
  // are wide. Filtering the fact first also exposes the key join to the
  // existing verified-PK rule when the parent groups by that key.
  private def isKeyOnlyDimension(p: LogicalPlan): Boolean = {
    p.output.size == 1 && p.deterministic && !hasAnySelectiveFilter(p) &&
      pureParquetScanBytesWithLimit(p, MAX_SNOWFLAKE_MID_DIM_BYTES).isDefined &&
      !p.exists {
        case Project(cols, _) => !cols.forall(_.isInstanceOf[Attribute])
        case _ => false
      }
  }

  private def fitsSnowflakeMidDim(p: LogicalPlan): Boolean = {
    pureParquetScanBytesWithLimit(p, MAX_SNOWFLAKE_MID_DIM_BYTES).isDefined &&
      !hasAnySelectiveFilter(p) && {
        val bcBytes = math.max(1L, conf.autoBroadcastJoinThreshold)
        val rawWidth = p.output.map(a => math.max(1L, a.dataType.defaultSize.toLong)).sum
        val colWidth = math.max(1L, rawWidth)
        p.stats.rowCount.exists { rows =>
          rows > 0 && (rows * BigInt(colWidth)) <= BigInt(bcBytes)
        }
      }
  }

  private def isSelectiveSmallDimSubtree(p: LogicalPlan): Boolean = {
    smallJoinedDimSubtreeBytes(p).isDefined && hasAnySelectiveFilter(p)
  }

  private def isPureEquiAttrCond(e: Expression): Boolean = e match {
    case And(l, r) => isPureEquiAttrCond(l) && isPureEquiAttrCond(r)
    case EqualTo(_: Attribute, _: Attribute) => true
    case _ => false
  }

  private def factScanAndFilterSummary(p: LogicalPlan): (Int, Boolean) = {
    var cnt = 0
    var hasSel = false
    p.foreach {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation if fs.location.sizeInBytes >= MIN_LARGE_FACT_BYTES =>
            cnt += 1
          case _ =>
        }
      case Filter(cond, _) if !hasSel && hasSelectiveExpr(cond) =>
        hasSel = true
      case _ =>
    }
    (cnt, hasSel)
  }

  private def extractInnerEquiJoin(
      p: LogicalPlan): Option[(LogicalPlan, LogicalPlan, Expression, JoinHint)] =
    p match {
      case Join(l, r, Inner, Some(c), h)
          if h.leftHint.isEmpty && h.rightHint.isEmpty && isPureEquiAttrCond(c) =>
        Some((l, r, c, h))
      case Project(projList, Join(l, r, Inner, Some(c), h))
          if projList.forall(_.isInstanceOf[Attribute]) &&
             h.leftHint.isEmpty &&
             h.rightHint.isEmpty &&
             isPureEquiAttrCond(c) =>
        Some((l, r, c, h))
      case _ => None
    }

  private def optimizeTree(plan: LogicalPlan): LogicalPlan = {
    val subSeen = optSubtreeCache.get()
    def step(lp: LogicalPlan): LogicalPlan = {
      if (subSeen.containsKey(lp)) {
        lp
      } else {
        lp match {
          case _ if !lp.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.JOIN) =>
            lp
          case pr @ Project(outerAttrs, Project(innerAttrs, child))
              if innerAttrs.forall(_.isInstanceOf[Attribute]) =>
            val ch = step(child)
            val _ = pr
            Project(outerAttrs, ch)
          case jOuter @ Join(rawLeft, rawRight, Inner, Some(cOuter), hOuter) =>
            val leftSide = step(rawLeft)
            val smallDim = step(rawRight)
            val updatedBase =
              if ((leftSide eq rawLeft) && (smallDim eq rawRight)) jOuter
              else jOuter.copy(left = leftSide, right = smallDim)
            if (hOuter.leftHint.isEmpty &&
                hOuter.rightHint.isEmpty &&
                isSelectiveSmallDimSubtree(smallDim) &&
                isPureEquiAttrCond(cOuter)) {
              extractInnerEquiJoin(leftSide) match {
                case Some((l1, l2, cInner, hInner)) =>
                  val (f1, sel1) = factScanAndFilterSummary(l1)
                  val (f2, sel2) = factScanAndFilterSummary(l2)
                  if (f1 >= 1 &&
                      fitsSnowflakeMidDim(l2) &&
                      cOuter.references.nonEmpty &&
                      cOuter.references.subsetOf(l2.outputSet ++ smallDim.outputSet) &&
                      !cOuter.references.exists(l1.outputSet.contains)) {
                    val snowflaked = Join(l2, smallDim, Inner, Some(cOuter), JoinHint.NONE)
                    Project(updatedBase.output, Join(l1, snowflaked, Inner, Some(cInner), hInner))
                  } else if (fitsSnowflakeMidDim(l1) &&
                      f2 >= 1 &&
                      cOuter.references.nonEmpty &&
                      cOuter.references.subsetOf(l1.outputSet ++ smallDim.outputSet) &&
                      !cOuter.references.exists(l2.outputSet.contains)) {
                    val snowflaked = Join(l1, smallDim, Inner, Some(cOuter), JoinHint.NONE)
                    Project(updatedBase.output, Join(snowflaked, l2, Inner, Some(cInner), hInner))
                  // Each side of a composite fact join can have a different selective
                  // lookup. An earlier lookup on one fact must not prevent filtering
                  // another before its shuffle. Keep the join to preserve duplicate keys.
                  } else if (cInner.isInstanceOf[And] &&
                      smallDim.output.size == 1 && isSelectiveSmallParquetDim(smallDim) &&
                      cOuter.isInstanceOf[EqualTo] && cOuter.references.size == 2 &&
                      cOuter.references.exists(smallDim.outputSet.contains) &&
                      smallDim.outputSet.intersect(l1.outputSet ++ l2.outputSet).isEmpty &&
                      f1 >= 1 && f2 >= 1 &&
                      updatedBase.deterministic) {
                    val (left, right) = if (cOuter.references.exists(l1.outputSet.contains)) {
                      (Join(l1, smallDim, Inner, Some(cOuter), JoinHint.NONE), l2)
                    } else {
                      (l1, Join(l2, smallDim, Inner, Some(cOuter), JoinHint.NONE))
                    }
                    Project(updatedBase.output, Join(left, right, Inner, Some(cInner), hInner))
                  } else if (isSelectiveSmallParquetDim(smallDim) &&
                      ((pureParquetScanBytes(l2).isDefined && !isSelectiveSmallParquetDim(l2)) ||
                       (isKeyOnlyDimension(l2) && smallDim.deterministic && f1 == 1) ||
                       (f1 == 1 && f2 == 1 && !sel1 && !sel2)) &&
                      cOuter.references.nonEmpty &&
                      cOuter.references.subsetOf(l1.outputSet ++ smallDim.outputSet) &&
                      !cOuter.references.exists(l2.outputSet.contains)) {
                    val pushed = Join(l1, smallDim, Inner, Some(cOuter), JoinHint.NONE)
                    Project(updatedBase.output, Join(pushed, l2, Inner, Some(cInner), hInner))
                  } else if (isSelectiveSmallParquetDim(smallDim) &&
                      f1 == 1 && f2 == 1 && !sel1 && !sel2 &&
                      cOuter.references.nonEmpty &&
                      cOuter.references.subsetOf(l2.outputSet ++ smallDim.outputSet) &&
                      !cOuter.references.exists(l1.outputSet.contains)) {
                    val pushed = Join(l2, smallDim, Inner, Some(cOuter), JoinHint.NONE)
                    Project(updatedBase.output, Join(l1, pushed, Inner, Some(cInner), hInner))
                  } else {
                    if (subSeen.size() >= 256) subSeen.clear()
                    subSeen.put(updatedBase, java.lang.Boolean.TRUE)
                    updatedBase
                  }
                case None =>
                  if (subSeen.size() >= 256) subSeen.clear()
                  subSeen.put(updatedBase, java.lang.Boolean.TRUE)
                  updatedBase
              }
            } else {
              if (subSeen.size() >= 256) subSeen.clear()
              subSeen.put(updatedBase, java.lang.Boolean.TRUE)
              updatedBase
            }
          case other =>
            val mapped = other.mapChildren(step)
            if (mapped eq other) {
              if (subSeen.size() >= 256) subSeen.clear()
              subSeen.put(other, java.lang.Boolean.TRUE)
            }
            mapped
        }
      }
    }

    var cur = plan
    var iter = 0
    while (iter < 8) {
      val next = step(cur)
      if (next fastEquals cur) {
        iter = 8
      } else {
        cur = next
        iter += 1
      }
    }
    if (!cur.containsPattern(PLAN_EXPRESSION)) {
      cur
    } else {
      cur.transformAllExpressionsWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
        case sub: SubqueryExpression if sub.plan.resolved =>
          val np = optimizeTree(sub.plan)
          if (np eq sub.plan) sub else sub.withNewPlan(np)
      }
    }
  }

  private val optFixedPointCache =
    ThreadLocal.withInitial[java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean]](
      () => new java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean](64))

  private val optSubtreeCache =
    ThreadLocal.withInitial[java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean]](
      () => new java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean](256))

  def clearCache(): Unit = {
    optFixedPointCache.get().clear()
    optSubtreeCache.get().clear()
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.trees.TreePattern.{AGGREGATE, JOIN, UNION}
    import org.apache.spark.sql.execution.adaptive.LogicalQueryStage
    if (plan.isStreaming || !plan.resolved) {
      plan
    } else {
      val seen = optFixedPointCache.get()
      if (seen.containsKey(plan)) {
        plan
      } else if (!plan.containsPattern(PLAN_EXPRESSION) &&
          !plan.containsPattern(UNION) &&
          plan.exists(_.isInstanceOf[LogicalQueryStage]) &&
          !plan.exists {
            case lr: LogicalRelation =>
              lr.relation match {
                case fs: HadoopFsRelation => fs.location.sizeInBytes <= MAX_SNOWFLAKE_MID_DIM_BYTES
                case _ => true
              }
            case _ => false
          }) {
        if (seen.size() >= 64) seen.clear()
        seen.put(plan, java.lang.Boolean.TRUE)
        plan
      } else {
        val hasSub = plan.containsPattern(PLAN_EXPRESSION)
        val unionCollapsed =
          if (plan.containsPattern(UNION) || hasSub) {
            EliminateBijectionKeyJoinSpineRule.collapseSingleBranchUnions(plan)
          } else {
            plan
          }
        val hasAgg = unionCollapsed.containsPattern(AGGREGATE) ||
          unionCollapsed.containsPattern(PLAN_EXPRESSION)
        val distinctElided =
          if (hasAgg) elideIdempotentDistinctOnVerifiedUniqueKey(unionCollapsed)
          else unionCollapsed
        val fdPruned =
          if (hasAgg) PruneFunctionallyDependentGroupingKeysRule(distinctElided)
          else distinctElided
        val hasJoin = fdPruned.containsPattern(JOIN) || fdPruned.containsPattern(PLAN_EXPRESSION)
        val res = if (!hasJoin) {
          fdPruned
        } else {
          val bijSimplified = EliminateBijectionKeyJoinSpineRule(fdPruned)
          val constPruned =
            if (bijSimplified eq fdPruned) fdPruned
            else PruneFunctionallyDependentGroupingKeysRule(bijSimplified)
          val pushed = optimizeTree(constPruned)
          EliminateVerifiedDensePKJoinRule(pushed)
        }
        if (seen.size() >= 64) seen.clear()
        seen.put(res, java.lang.Boolean.TRUE)
        res
      }
    }
  }

  private def elideIdempotentDistinctOnVerifiedUniqueKey(plan: LogicalPlan): LogicalPlan = {
    import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, ExprId}
    import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Project}

    def traceUniqueBaseKey(p: LogicalPlan, targetId: ExprId): Boolean = p match {
      case lr: LogicalRelation =>
        lr.output.find(_.exprId == targetId).exists { rawAttr =>
          lr.relation match {
            case fs: HadoopFsRelation
                if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                   fs.partitionSchema.isEmpty &&
                   fs.location.sizeInBytes > 0L =>
              ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, rawAttr.name).isDefined
            case _ => false
          }
        }
      case Filter(cond, ch) if cond.deterministic =>
        traceUniqueBaseKey(ch, targetId)
      case SubqueryAlias(_, ch) =>
        traceUniqueBaseKey(ch, targetId)
      case Project(projList, ch) =>
        val mappedOpt = projList.find(_.exprId == targetId).flatMap {
          case a: Attribute => Some(a.exprId)
          case Alias(a: Attribute, _) => Some(a.exprId)
          case _ => None
        }
        mappedOpt.exists(traceUniqueBaseKey(ch, _))
      case _ => false
    }

    val rewritten = plan.transformUp {
      case agg: Aggregate
          if agg.groupingExpressions.length == 1 &&
             agg.aggregateExpressions.length == 1 &&
             agg.groupingExpressions.head.isInstanceOf[Attribute] =>
        val k = agg.groupingExpressions.head.asInstanceOf[Attribute]
        val out = agg.aggregateExpressions.head
        val sameKey = out match {
          case a: Attribute => a.exprId == k.exprId
          case Alias(a: Attribute, _) => a.exprId == k.exprId
          case _ => false
        }
        if (sameKey && traceUniqueBaseKey(agg.child, k.exprId)) {
          Project(Seq(out), agg.child)
        } else {
          agg
        }
    }
    rewritten.transformAllExpressionsWithPruning(_.containsPattern(PLAN_EXPRESSION)) {
      case sub: SubqueryExpression if sub.plan.resolved =>
        val np = elideIdempotentDistinctOnVerifiedUniqueKey(sub.plan)
        if (np eq sub.plan) sub else sub.withNewPlan(np)
    }
  }
}

/**
 * Rewrites a multi-branch `Inner` join spine `Project(topProj, spine)` whose `m >= 2` grouped
 * `Aggregate` branches each inner-join the same unfiltered Parquet dimension `dim` on `fk_i = pk_i`
 * and group/equi-join on a verified unique business key `bk` of `dim` (such as `customer`
 * `c_customer_sk <-> c_customer_id` in TPC-DS Q4, Q11, Q74): replaces all `m` inner `dim` joins
 * with `[lo, hi]` range filters on `fk_i`, executes all `Aggregate`s and spine joins directly on
 * integer `fk_i` (co-partitioned with zero re-shuffle), and joins `dim` at most once at the top if
 * `topProj` projects attributes of `dim` from one anchor branch.
 */
object EliminateBijectionKeyJoinSpineRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, AttributeSet, EqualTo, ExprId, Expression, IsNotNull, KnownNotNull, Literal, NamedExpression}
  import org.apache.spark.sql.catalyst.plans.Inner
  import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, HintInfo, Join, JoinHint, LocalRelation, Project, SHUFFLE_HASH, Union}

  private val MAX_BIJ_DIM_BYTES: Long = 2L * 1024L * 1024L * 1024L

  private def isProvablyEmptyBranch(p: LogicalPlan): Boolean = p match {
    case lr: LocalRelation => !lr.isStreaming && lr.data.isEmpty
    case Filter(Literal(false, _), _) | Filter(Literal(null, _), _) => true
    case Project(_, ch) => isProvablyEmptyBranch(ch)
    case Filter(_, ch) => isProvablyEmptyBranch(ch)
    case SubqueryAlias(_, ch) => isProvablyEmptyBranch(ch)
    case Join(l, r, Inner, _, _) => isProvablyEmptyBranch(l) || isProvablyEmptyBranch(r)
    case agg: Aggregate if agg.groupingExpressions.nonEmpty => isProvablyEmptyBranch(agg.child)
    case u: Union => u.children.forall(isProvablyEmptyBranch)
    case _ => false
  }

  def collapseSingleBranchUnions(plan: LogicalPlan): LogicalPlan = {
    val mapped = plan.transformUp {
      case u @ Union(children, false, false) if children.size >= 2 =>
        val nonEmpty = children.filterNot(isProvablyEmptyBranch)
        if (nonEmpty.size == 1 && nonEmpty.head.output.size == u.output.size) {
          val sole = nonEmpty.head
          val projList: Seq[NamedExpression] = u.output.zip(sole.output).map {
            case (uo, co) =>
              if (uo.exprId == co.exprId && uo.nullable == co.nullable) {
                co
              } else {
                val safeCo: Expression =
                  if (!uo.nullable && co.nullable) KnownNotNull(co) else co
                Alias(safeCo, uo.name)(exprId = uo.exprId, qualifier = uo.qualifier)
              }
          }
          if (projList.forall(_.isInstanceOf[Attribute])) sole else Project(projList, sole)
        } else {
          u
        }
    }
    mapped.transformAllExpressionsWithPruning(
      _.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION)) {
      case sub: SubqueryExpression =>
        val np = collapseSingleBranchUnions(sub.plan)
        if (np eq sub.plan) sub else sub.withNewPlan(np)
    }
  }

  private final case class BijectionBranch(
      rootSubtree: LogicalPlan,
      agg: Aggregate,
      outerFiltersInAggTerms: Seq[Expression],
      nonDimNodeOutputs: Seq[(Attribute, Attribute)],
      replacedAggChild: LogicalPlan,
      rawDimLr: LogicalRelation,
      fs: HadoopFsRelation,
      rootKey: String,
      fkAttr: Attribute,
      pkRawAttr: Attribute,
      bkRawAttr: Attribute,
      outBkAttr: Attribute,
      outDimMap: Map[ExprId, Attribute])

  private def splitConj(e: Expression): Seq[Expression] = e match {
    case And(l, r) => splitConj(l) ++ splitConj(r)
    case other => Seq(other)
  }

  private def extractRawDimRelation(
      p: LogicalPlan,
      pkInJoin: Attribute)
    : Option[(LogicalRelation, HadoopFsRelation, Attribute, Seq[Expression])] =
    p match {
      case lr: LogicalRelation if lr.outputSet.contains(pkInJoin) =>
        lr.relation match {
          case fs: HadoopFsRelation
              if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                 fs.partitionSchema.isEmpty &&
                 fs.location.sizeInBytes > 0L &&
                 fs.location.sizeInBytes <= MAX_BIJ_DIM_BYTES =>
            lr.output.find(_.exprId == pkInJoin.exprId).map(rawPk => (lr, fs, rawPk, Nil))
          case _ => None
        }
      case Project(projList, ch)
          if projList.forall(_.isInstanceOf[Attribute]) && p.outputSet.contains(pkInJoin) =>
        extractRawDimRelation(ch, pkInJoin)
      case Filter(cond, ch) =>
        extractRawDimRelation(ch, pkInJoin).map {
          case (lr, fs, rawPk, prevConds) => (lr, fs, rawPk, prevConds ++ splitConj(cond))
        }
      case SubqueryAlias(_, ch) =>
        extractRawDimRelation(ch, pkInJoin)
      case _ =>
        None
    }

  private def parseBijectionBranch(node: LogicalPlan): Option[BijectionBranch] = {
    def peelToAgg(
        cur: LogicalPlan,
        outerMap: Map[ExprId, Attribute],
        accConds: Seq[Expression]): Option[(Aggregate, Map[ExprId, Attribute], Seq[Expression])] =
      cur match {
        case a: Aggregate =>
          Some((a, outerMap, accConds))
        case Filter(c, ch) =>
          peelToAgg(ch, outerMap, accConds ++ splitConj(c))
        case Project(pList, ch)
            if pList.forall {
              case _: Attribute | Alias(_: Attribute, _) | Alias(KnownNotNull(_: Attribute), _) =>
                true
              case _ => false
            } =>
          val stepMap: Map[ExprId, Attribute] = pList.collect {
            case a: Attribute => a.exprId -> a
            case al @ Alias(a: Attribute, _) => al.exprId -> a
            case al @ Alias(KnownNotNull(a: Attribute), _) => al.exprId -> a
          }.toMap
          val nextOuterMap = outerMap.flatMap {
            case (origId, curAttr) => stepMap.get(curAttr.exprId).map(origId -> _)
          }
          val pushedConds = accConds.map(_.transform {
            case a: Attribute if stepMap.contains(a.exprId) => stepMap(a.exprId)
          })
          if (pushedConds.forall(_.references.subsetOf(ch.outputSet))) {
            peelToAgg(ch, nextOuterMap, pushedConds)
          } else {
            None
          }
        case SubqueryAlias(_, ch) =>
          peelToAgg(ch, outerMap, accConds)
        case _ =>
          None
      }

    val initMap: Map[ExprId, Attribute] = node.output.map(a => a.exprId -> a).toMap
    peelToAgg(node, initMap, Nil).flatMap { case (agg, outerToAgg, outerCondsInAgg) =>
      final case class ExtractedDimJoin(
          replacedTree: LogicalPlan,
          lr: LogicalRelation,
          fs: HadoopFsRelation,
          fk: Attribute,
          rawPk: Attribute,
          dimFilterConds: Seq[Expression])

      def tryDirectSides(
          keepSide: LogicalPlan,
          dimSide: LogicalPlan,
          fk: Attribute,
          pk: Attribute): Option[ExtractedDimJoin] = {
        if (!keepSide.outputSet.contains(fk) || !dimSide.outputSet.contains(pk) ||
            (fk.dataType != LongType && fk.dataType != IntegerType)) {
          None
        } else {
          for {
            (lr, fs, rawPk, dimFilterConds) <- extractRawDimRelation(dimSide, pk)
            if dimFilterConds.forall(_.isInstanceOf[IsNotNull]) &&
               lr.outputSet.exists(b =>
                 b.exprId != rawPk.exprId &&
                   agg.groupingExpressions.exists {
                     case ga: Attribute => ga.exprId == b.exprId
                     case _ => false
                   })
            (lo, hi) <- ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, rawPk.name)
            if fk.dataType != IntegerType || (lo >= Int.MinValue && hi <= Int.MaxValue)
          } yield {
            ExtractedDimJoin(
              replacedTree = Filter(
                ParquetFooterStatsRule.makeMinimalFkFilter(keepSide, fk, lo, hi),
                keepSide),
              lr = lr,
              fs = fs,
              fk = fk,
              rawPk = rawPk,
              dimFilterConds = dimFilterConds)
          }
        }
      }

      def extractFromInnerTree(cur: LogicalPlan): Option[ExtractedDimJoin] = cur match {
        case Project(pList, ch) =>
          extractFromInnerTree(ch).flatMap { ex =>
            val dimSet = ex.lr.outputSet
            val ok = pList.forall {
              case _: Attribute => true
              case other => other.references.intersect(dimSet).isEmpty
            }
            if (!ok) {
              None
            } else {
              val slim = (pList.filter(_.references.intersect(dimSet).isEmpty) :+ ex.fk).distinct
              Some(ex.copy(replacedTree = Project(slim, ex.replacedTree)))
            }
          }
        case Join(l, r, Inner, Some(jCond), h) if h.leftHint.isEmpty && h.rightHint.isEmpty =>
          val directOpt = jCond match {
            case EqualTo(a1: Attribute, a2: Attribute) if a1.dataType == a2.dataType =>
              tryDirectSides(l, r, a1, a2).orElse(tryDirectSides(r, l, a2, a1))
            case _ => None
          }
          directOpt.orElse {
            extractFromInnerTree(l)
              .filter(ex => jCond.references.intersect(ex.lr.outputSet).isEmpty)
              .map(ex => ex.copy(replacedTree = Join(ex.replacedTree, r, Inner, Some(jCond), h)))
              .orElse {
                extractFromInnerTree(r)
                  .filter(ex => jCond.references.intersect(ex.lr.outputSet).isEmpty)
                  .map(ex =>
                    ex.copy(replacedTree = Join(l, ex.replacedTree, Inner, Some(jCond), h)))
              }
          }
        case _ =>
          None
      }

      extractFromInnerTree(agg.child).flatMap { ex =>
        val lr = ex.lr
        val fs = ex.fs
        val rawPk = ex.rawPk
        val fk = ex.fk
        val dimOutSet = lr.outputSet
        val rootKey = fs.location.rootPaths.map(_.toString).sorted.mkString("|")
        if (rootKey.isEmpty ||
            agg.groupingExpressions.isEmpty ||
            !agg.groupingExpressions.forall {
              case _: Attribute => true
              case other => other.references.intersect(dimOutSet).isEmpty
            }) {
          None
        } else {
          val candBks = agg.groupingExpressions.collect {
            case a: Attribute if dimOutSet.contains(a) && a.exprId != rawPk.exprId => a
          }
          for {
            rawBk <- candBks.find(b =>
              ParquetFooterStatsRule.lookupVerifiedUniqueColumn(fs, b.name))
            if ex.dimFilterConds.forall {
              case IsNotNull(a: Attribute) =>
                a.exprId == rawPk.exprId || a.exprId == rawBk.exprId
              case _ => false
            }
            outBkNe <- agg.aggregateExpressions.find {
              case a: Attribute => a.exprId == rawBk.exprId
              case Alias(a: Attribute, _) => a.exprId == rawBk.exprId
              case _ => false
            }
            if agg.aggregateExpressions.forall {
              case a: Attribute if dimOutSet.contains(a) => true
              case Alias(a: Attribute, _) if dimOutSet.contains(a) => true
              case other => other.references.intersect(dimOutSet).isEmpty
            }
          } yield {
            val aggBkAttr = outBkNe.toAttribute
            val aggDimMap = scala.collection.mutable.HashMap.empty[ExprId, Attribute]
            agg.aggregateExpressions.foreach {
              case a: Attribute if dimOutSet.contains(a) =>
                lr.output.find(_.exprId == a.exprId).foreach(ra => aggDimMap.put(a.exprId, ra))
              case al @ Alias(a: Attribute, _) if dimOutSet.contains(a) =>
                lr.output.find(_.exprId == a.exprId).foreach(ra => aggDimMap.put(al.exprId, ra))
              case _ =>
            }
            val aggDimIds = aggDimMap.keySet.toSet
            val cleanOuterOk = outerCondsInAgg.forall {
              case IsNotNull(a: Attribute) if a.exprId == aggBkAttr.exprId => true
              case c => c.references.forall(r => !aggDimIds.contains(r.exprId))
            }
            val nodeOutBkOpt = node.output.find { oa =>
              outerToAgg.get(oa.exprId).exists(_.exprId == aggBkAttr.exprId)
            }
            val allMapped = node.output.forall(oa => outerToAgg.contains(oa.exprId))
            if (!cleanOuterOk || !allMapped || nodeOutBkOpt.isEmpty) {
              None
            } else {
              val nodeDimMap = scala.collection.mutable.HashMap.empty[ExprId, Attribute]
              val nonDimPairs = scala.collection.mutable.ArrayBuffer.empty[(Attribute, Attribute)]
              node.output.foreach { oa =>
                val aggAttr = outerToAgg(oa.exprId)
                aggDimMap.get(aggAttr.exprId) match {
                  case Some(rawDimAttr) => nodeDimMap.put(oa.exprId, rawDimAttr)
                  case None => nonDimPairs += ((oa, aggAttr))
                }
              }
              val keptOuter = outerCondsInAgg.filterNot {
                case IsNotNull(a: Attribute) => a.exprId == aggBkAttr.exprId
                case _ => false
              }
              Some(BijectionBranch(
                rootSubtree = node,
                agg = agg,
                outerFiltersInAggTerms = keptOuter,
                nonDimNodeOutputs = nonDimPairs.toSeq,
                replacedAggChild = ex.replacedTree,
                rawDimLr = lr,
                fs = fs,
                rootKey = rootKey,
                fkAttr = fk,
                pkRawAttr = rawPk,
                bkRawAttr = rawBk,
                outBkAttr = nodeOutBkOpt.get,
                outDimMap = nodeDimMap.toMap))
            }
          }
        }.flatten
      }
    }
  }

  private def collectSpineBranches(
      p: LogicalPlan,
      branches: scala.collection.mutable.ArrayBuffer[BijectionBranch],
      spineConds: scala.collection.mutable.ArrayBuffer[Expression]): Boolean = {
    parseBijectionBranch(p) match {
      case Some(b) =>
        branches += b
        true
      case None =>
        p match {
          case Join(l, r, Inner, Some(jCond), h) if h.leftHint.isEmpty && h.rightHint.isEmpty =>
            spineConds += jCond
            collectSpineBranches(l, branches, spineConds) &&
              collectSpineBranches(r, branches, spineConds)
          case Filter(fCond, ch) =>
            spineConds += fCond
            collectSpineBranches(ch, branches, spineConds)
          case Project(pList, ch) if pList.forall(_.isInstanceOf[Attribute]) =>
            collectSpineBranches(ch, branches, spineConds)
          case SubqueryAlias(_, ch) =>
            collectSpineBranches(ch, branches, spineConds)
          case _ =>
            false
        }
    }
  }

  private def tryRewriteSpineProject(topPr: Project): Option[LogicalPlan] = {
    val branches = scala.collection.mutable.ArrayBuffer.empty[BijectionBranch]
    val spineConds = scala.collection.mutable.ArrayBuffer.empty[Expression]
    if (!collectSpineBranches(topPr.child, branches, spineConds) || branches.size < 2) {
      None
    } else {
      val b0 = branches.head
      val sameDimAndKeys = branches.forall(b =>
        b.rootKey == b0.rootKey &&
          b.pkRawAttr.name == b0.pkRawAttr.name &&
          b.bkRawAttr.name == b0.bkRawAttr.name)
      if (!sameDimAndKeys) {
        None
      } else {
        val allBkOutIds: Set[ExprId] = branches.map(_.outBkAttr.exprId).toSet
        val allDimOutIds: Set[ExprId] = branches.flatMap(_.outDimMap.keys).toSet
        val nonBkDimOutIds: Set[ExprId] = allDimOutIds -- allBkOutIds

        def condUsesOnlyEquiBk(e: Expression): Boolean = splitConj(e).forall {
          case EqualTo(x: Attribute, y: Attribute)
              if allBkOutIds.contains(x.exprId) && allBkOutIds.contains(y.exprId) =>
            true
          case IsNotNull(x: Attribute) if allBkOutIds.contains(x.exprId) =>
            true
          case other =>
            other.references.forall(r => !allDimOutIds.contains(r.exprId))
        }

        val hasBkEquiJoin = spineConds.exists(e =>
          splitConj(e).exists {
            case EqualTo(x: Attribute, y: Attribute) =>
              allBkOutIds.contains(x.exprId) && allBkOutIds.contains(y.exprId)
            case _ => false
          })

        if (!hasBkEquiJoin || !spineConds.forall(condUsesOnlyEquiBk)) {
          None
        } else {
          val topRefs: AttributeSet = topPr.projectList.foldLeft(AttributeSet.empty)(
            (acc, ne) => acc ++ ne.references)
          val branchesUsedInTop = branches.zipWithIndex.filter { case (b, _) =>
            topRefs.exists(r => b.outDimMap.contains(r.exprId))
          }
          if (branchesUsedInTop.size > 1) {
            None
          } else {
            val newPkAliases: Seq[(Alias, Attribute)] = branches.zipWithIndex.map { case (b, idx) =>
              val al = Alias(b.fkAttr, s"_bij_pk_$idx")()
              (al, al.toAttribute)
            }.toSeq
            val bkToNewPk: Map[ExprId, Attribute] = branches.zip(newPkAliases).map {
              case (b, (_, newPkAttr)) => b.outBkAttr.exprId -> newPkAttr
            }.toMap
            val branchByRootId: Map[Int, Int] = branches.zipWithIndex.map {
              case (b, idx) => System.identityHashCode(b.rootSubtree) -> idx
            }.toMap
            val anchorIdxOpt: Option[Int] = branchesUsedInTop.headOption.map(_._2)

            def rewriteBranch(idx: Int): LogicalPlan = {
              val b = branches(idx)
              val (pkAl, pkOutAttr) = newPkAliases(idx)
              val dimSet = b.rawDimLr.outputSet
              val newGroups = (Seq(b.fkAttr: Expression) ++
                b.agg.groupingExpressions.filter(_.references.intersect(dimSet).isEmpty)).distinct
              val keptAggExprs = b.agg.aggregateExpressions.filter(ne =>
                ne.references.intersect(dimSet).isEmpty)
              val newAgg = b.agg.copy(
                groupingExpressions = newGroups,
                aggregateExpressions = pkAl +: keptAggExprs,
                child = b.replacedAggChild)
              val filtered = if (b.outerFiltersInAggTerms.isEmpty) {
                newAgg
              } else {
                Filter(b.outerFiltersInAggTerms.reduceLeft(And), newAgg)
              }
              val needOuterRename = b.nonDimNodeOutputs.exists {
                case (nodeAttr, aggAttr) =>
                  nodeAttr.exprId != aggAttr.exprId || nodeAttr.nullable != aggAttr.nullable
              }
              if (!needOuterRename) {
                filtered
              } else {
                val outProj: Seq[NamedExpression] =
                  pkOutAttr +: b.nonDimNodeOutputs.map { case (nodeAttr, aggAttr) =>
                    if (nodeAttr.exprId == aggAttr.exprId &&
                        nodeAttr.nullable == aggAttr.nullable) {
                      aggAttr
                    } else {
                      val safeA: Expression =
                        if (!nodeAttr.nullable && aggAttr.nullable) KnownNotNull(aggAttr)
                        else aggAttr
                      Alias(safeA, nodeAttr.name)(
                        exprId = nodeAttr.exprId,
                        qualifier = nodeAttr.qualifier)
                    }
                  }
                Project(outProj, filtered)
              }
            }

            def rewriteCond(c: Expression): Expression = {
              val mapped = splitConj(c).map {
                case EqualTo(x: Attribute, y: Attribute)
                    if bkToNewPk.contains(x.exprId) && bkToNewPk.contains(y.exprId) =>
                  val nx = bkToNewPk(x.exprId)
                  val ny = bkToNewPk(y.exprId)
                  if (nx.dataType == ny.dataType) {
                    EqualTo(nx, ny)
                  } else {
                    EqualTo(
                      org.apache.spark.sql.catalyst.expressions.Cast(nx, LongType),
                      org.apache.spark.sql.catalyst.expressions.Cast(ny, LongType))
                  }
                case IsNotNull(x: Attribute) if bkToNewPk.contains(x.exprId) =>
                  IsNotNull(bkToNewPk(x.exprId))
                case other =>
                  other
              }
              mapped.reduceLeft(And)
            }

            val spineJoinHint = if (b0.fs.location.sizeInBytes >= 16L * 1024L * 1024L) {
              val sh = Some(HintInfo(strategy = Some(SHUFFLE_HASH)))
              JoinHint(sh, sh)
            } else {
              JoinHint.NONE
            }

            def rewriteSpine(p: LogicalPlan): LogicalPlan = {
              branchByRootId.get(System.identityHashCode(p)) match {
                case Some(idx) =>
                  rewriteBranch(idx)
                case None =>
                  p match {
                    case j @ Join(l, r, Inner, Some(jCond), _) =>
                      val nl = rewriteSpine(l)
                      val nr = rewriteSpine(r)
                      j.copy(
                        left = nl,
                        right = nr,
                        condition = Some(rewriteCond(jCond)),
                        hint = spineJoinHint)
                    case f @ Filter(fCond, ch) =>
                      f.copy(condition = rewriteCond(fCond), child = rewriteSpine(ch))
                    case pr @ Project(pList, ch) =>
                      val nch = rewriteSpine(ch)
                      val nchOut = nch.outputSet
                      val mappedList = pList.flatMap {
                        case a: Attribute if bkToNewPk.contains(a.exprId) =>
                          val np = bkToNewPk(a.exprId)
                          if (nchOut.contains(np)) Some(np) else None
                        case a: Attribute if nonBkDimOutIds.contains(a.exprId) =>
                          None
                        case a: Attribute if nchOut.contains(a) =>
                          Some(a)
                        case _ =>
                          None
                      }
                      val withAnchor = anchorIdxOpt match {
                        case Some(aIdx) =>
                          val anchorPk = newPkAliases(aIdx)._2
                          if (nchOut.contains(anchorPk) &&
                              !mappedList.exists(_.exprId == anchorPk.exprId)) {
                            mappedList :+ anchorPk
                          } else {
                            mappedList
                          }
                        case None =>
                          mappedList
                      }
                      if (withAnchor.isEmpty) {
                        nch
                      } else {
                        pr.copy(projectList = withAnchor, child = nch)
                      }
                    case SubqueryAlias(_, ch) =>
                      rewriteSpine(ch)
                    case other =>
                      other
                  }
              }
            }

            val newSpine = rewriteSpine(topPr.child)
            anchorIdxOpt match {
              case None =>
                Some(topPr.copy(child = newSpine))
              case Some(aIdx) =>
                val anchorBranch = branches(aIdx)
                val anchorNewPk = newPkAliases(aIdx)._2
                val joinCond = if (anchorNewPk.dataType == anchorBranch.pkRawAttr.dataType) {
                  EqualTo(anchorNewPk, anchorBranch.pkRawAttr)
                } else {
                  EqualTo(
                    org.apache.spark.sql.catalyst.expressions.Cast(anchorNewPk, LongType),
                    org.apache.spark.sql.catalyst.expressions.Cast(
                      anchorBranch.pkRawAttr,
                      LongType))
                }
                // Every anchor key passed the exact non-null, dense PK range check
                // in tryDirectSides. The dimension therefore supplies exactly one row.
                // A left lookup prevents Spark from pushing a redundant semi-join
                // through each grouped branch and shuffling the unaggregated facts.
                val joinedTop = Join(
                  newSpine,
                  anchorBranch.rawDimLr,
                  org.apache.spark.sql.catalyst.plans.LeftOuter,
                  Some(joinCond),
                  spineJoinHint)
                val dMap = anchorBranch.outDimMap.map { case (id, attr) =>
                  id -> attr.withNullability(true)
                }
                val newTopProj = topPr.projectList.map {
                  case a: Attribute if dMap.contains(a.exprId) =>
                    val target = dMap(a.exprId)
                    val safeExpr: Expression =
                      if (!a.nullable && target.nullable) KnownNotNull(target) else target
                    Alias(safeExpr, a.name)(exprId = a.exprId, qualifier = a.qualifier)
                  case al @ Alias(ch, name) =>
                    val subCh = ch.transform {
                      case a: Attribute if dMap.contains(a.exprId) =>
                        val target = dMap(a.exprId)
                        if (!a.nullable && target.nullable) KnownNotNull(target) else target
                    }
                    if (subCh eq ch) {
                      al
                    } else {
                      Alias(subCh, name)(
                        exprId = al.exprId,
                        qualifier = al.qualifier,
                        explicitMetadata = al.explicitMetadata)
                    }
                  case other =>
                    other
                }
                Some(Project(newTopProj, joinedTop))
            }
          }
        }
      }
    }
  }

  private def rewrite(p: LogicalPlan): LogicalPlan = {
    val mapped = p.transformUp {
      case pr: Project =>
        tryRewriteSpineProject(pr).getOrElse(pr)
    }
    mapped.transformAllExpressionsWithPruning(
      _.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION)) {
      case sub: SubqueryExpression =>
        val np = rewrite(sub.plan)
        if (np eq sub.plan) sub else sub.withNewPlan(np)
    }
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) plan else rewrite(plan)
  }
}

/**
 * Drops deterministic grouping expressions `f(dim.*)` from `Aggregate` when `groupingExpressions`
 * already includes an attribute `pk` of the same inner-joined Parquet `LogicalRelation` `dim`
 * whose values are bitset-verified unique and non-null, and `f(dim.*)` is not referenced in
 * `aggregateExpressions` (e.g. TPC-DS Q23 `frequent_ss_items` `GROUP BY substr(i_item_desc,1,30),
 * i_item_sk, d_date`).
 */
object PruneFunctionallyDependentGroupingKeysRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, AttributeSet}
  import org.apache.spark.sql.catalyst.plans.Inner
  import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, Project}

  private val MAX_FD_DIM_BYTES: Long = 2L * 1024L * 1024L * 1024L

  private def collectInnerParquetLeaves(p: LogicalPlan): Seq[(LogicalRelation, HadoopFsRelation)] =
    p match {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation
              if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
                 fs.partitionSchema.isEmpty &&
                 fs.location.sizeInBytes > 0L &&
                 fs.location.sizeInBytes <= MAX_FD_DIM_BYTES =>
            Seq((lr, fs))
          case _ => Nil
        }
      case Project(_, ch) => collectInnerParquetLeaves(ch)
      case Filter(_, ch) => collectInnerParquetLeaves(ch)
      case SubqueryAlias(_, ch) => collectInnerParquetLeaves(ch)
      case Join(l, r, Inner, _, _) =>
        collectInnerParquetLeaves(l) ++ collectInnerParquetLeaves(r)
      case _ => Nil
    }

  private def unwrapSimpleAttr(
      e: org.apache.spark.sql.catalyst.expressions.Expression,
      child: LogicalPlan): Option[Attribute] = e match {
    case a: Attribute =>
      child match {
        case Project(projList, _) =>
          projList.find(_.exprId == a.exprId) match {
            case Some(pa: Attribute) => Some(pa)
            case Some(Alias(pa: Attribute, _)) => Some(pa)
            case _ => Some(a)
          }
        case _ => Some(a)
      }
    case _ => None
  }

  private def expandExprThroughProject(
      e: org.apache.spark.sql.catalyst.expressions.Expression,
      child: LogicalPlan): org.apache.spark.sql.catalyst.expressions.Expression = child match {
    case Project(projList, _) =>
      val aliasMap = projList.collect {
        case al @ Alias(inner, _) => al.exprId -> inner
      }.toMap
      e.transform {
        case a: Attribute if aliasMap.contains(a.exprId) => aliasMap(a.exprId)
      }
    case _ => e
  }

  private def collectInnerIntegralConsts(
      p: LogicalPlan)
    : Map[org.apache.spark.sql.catalyst.expressions.ExprId,
          org.apache.spark.sql.catalyst.expressions.Literal] = p match {
    case Filter(cond, ch) =>
      def splitC(e: org.apache.spark.sql.catalyst.expressions.Expression)
        : Seq[org.apache.spark.sql.catalyst.expressions.Expression] = e match {
        case org.apache.spark.sql.catalyst.expressions.And(l, r) => splitC(l) ++ splitC(r)
        case other => Seq(other)
      }
      def isExactIntegralOrDate(dt: org.apache.spark.sql.types.DataType): Boolean = dt match {
        case LongType | IntegerType | org.apache.spark.sql.types.ShortType |
             org.apache.spark.sql.types.ByteType | DateType =>
          true
        case _ =>
          false
      }
      val eqConsts = splitC(cond).collect {
        case org.apache.spark.sql.catalyst.expressions.EqualTo(
            a: Attribute,
            l: org.apache.spark.sql.catalyst.expressions.Literal)
            if l.value != null && a.dataType == l.dataType && isExactIntegralOrDate(a.dataType) =>
          a.exprId -> l
        case org.apache.spark.sql.catalyst.expressions.EqualTo(
            org.apache.spark.sql.catalyst.expressions.KnownNotNull(a: Attribute),
            l: org.apache.spark.sql.catalyst.expressions.Literal)
            if l.value != null && a.dataType == l.dataType && isExactIntegralOrDate(a.dataType) =>
          a.exprId -> l
        case org.apache.spark.sql.catalyst.expressions.EqualTo(
            l: org.apache.spark.sql.catalyst.expressions.Literal,
            a: Attribute)
            if l.value != null && a.dataType == l.dataType && isExactIntegralOrDate(a.dataType) =>
          a.exprId -> l
        case org.apache.spark.sql.catalyst.expressions.EqualTo(
            l: org.apache.spark.sql.catalyst.expressions.Literal,
            org.apache.spark.sql.catalyst.expressions.KnownNotNull(a: Attribute))
            if l.value != null && a.dataType == l.dataType && isExactIntegralOrDate(a.dataType) =>
          a.exprId -> l
      }.toMap
      collectInnerIntegralConsts(ch) ++ eqConsts
    case Project(projList, ch) =>
      val inner = collectInnerIntegralConsts(ch)
      val propagated = projList.flatMap {
        case a: Attribute => inner.get(a.exprId).map(a.exprId -> _)
        case al @ Alias(a: Attribute, _) => inner.get(a.exprId).map(al.exprId -> _)
        case _ => None
      }.toMap
      inner ++ propagated
    case SubqueryAlias(_, ch) =>
      collectInnerIntegralConsts(ch)
    case Join(l, r, Inner, _, _) =>
      collectInnerIntegralConsts(l) ++ collectInnerIntegralConsts(r)
    case Join(l, _, org.apache.spark.sql.catalyst.plans.LeftOuter, _, _) =>
      collectInnerIntegralConsts(l)
    case _ =>
      Map.empty
  }

  private def rewrite(p: LogicalPlan): LogicalPlan = {
    val mapped = p.transformUp {
      case agg: Aggregate if agg.groupingExpressions.size >= 2 =>
        val leaves = collectInnerParquetLeaves(agg.child)
        val constMap = collectInnerIntegralConsts(agg.child)
        if (leaves.isEmpty && constMap.isEmpty) {
          agg
        } else {
          val aggOutRefs: AttributeSet = agg.aggregateExpressions.foldLeft(AttributeSet.empty)(
            (acc, ne) => acc ++ ne.references)
          // Verifying uniqueness reads the entire key column. Defer it until there is
          // an unused grouping expression from the same relation that we could drop.
          val candidateKeys = agg.groupingExpressions.flatMap { ge =>
            unwrapSimpleAttr(ge, agg.child).flatMap { rawAttr =>
              leaves.find(_._1.outputSet.contains(rawAttr)).map { case (lr, fs) =>
                lazy val unique =
                  ParquetFooterStatsRule.lookupVerifiedUniqueColumn(fs, rawAttr.name)
                (rawAttr, lr.outputSet, () => unique)
              }
            }
          }
          if (candidateKeys.isEmpty && constMap.isEmpty) {
            agg
          } else {
            val fdFiltered = agg.groupingExpressions.filterNot { ge =>
              val keepInResult = ge.references.intersect(aggOutRefs).nonEmpty ||
                agg.aggregateExpressions.exists(_.semanticEquals(ge))
              if (keepInResult || !ge.deterministic) {
                false
              } else {
                val expanded = expandExprThroughProject(ge, agg.child)
                expanded.deterministic &&
                  expanded.references.nonEmpty &&
                  candidateKeys.exists { case (pkAttr, dimOutSet, isUnique) =>
                    !unwrapSimpleAttr(ge, agg.child).exists(_.exprId == pkAttr.exprId) &&
                      expanded.references.subsetOf(dimOutSet) && isUnique()
                  }
              }
            }
            val droppedConstMap = scala.collection.mutable.HashMap.empty[
              org.apache.spark.sql.catalyst.expressions.ExprId,
              org.apache.spark.sql.catalyst.expressions.Literal]
            val constFiltered = if (constMap.isEmpty || fdFiltered.size < 2) {
              fdFiltered
            } else {
              val nonConst = fdFiltered.filterNot {
                case ga: Attribute =>
                  unwrapSimpleAttr(ga, agg.child)
                    .flatMap(ra => constMap.get(ra.exprId)) match {
                    case Some(lit) =>
                      droppedConstMap.put(ga.exprId, lit)
                      true
                    case None =>
                      false
                  }
                case _ => false
              }
              if (nonConst.nonEmpty) {
                nonConst
              } else {
                droppedConstMap.clear()
                Seq(fdFiltered.head)
              }
            }
            val prunedGroups = constFiltered
            if (prunedGroups.size == agg.groupingExpressions.size) {
              agg
            } else {
              val newAggExprs = if (droppedConstMap.isEmpty) {
                agg.aggregateExpressions
              } else {
                agg.aggregateExpressions.map {
                  case a: Attribute if droppedConstMap.contains(a.exprId) =>
                    Alias(droppedConstMap(a.exprId), a.name)(
                      exprId = a.exprId,
                      qualifier = a.qualifier)
                  case al @ Alias(ch, name) =>
                    val subCh = ch.transform {
                      case a: Attribute if droppedConstMap.contains(a.exprId) =>
                        droppedConstMap(a.exprId)
                    }
                    if (subCh eq ch) {
                      al
                    } else {
                      Alias(subCh, name)(
                        exprId = al.exprId,
                        qualifier = al.qualifier,
                        explicitMetadata = al.explicitMetadata)
                    }
                  case other => other
                }
              }
              val stillNeeded: AttributeSet =
                (prunedGroups ++ newAggExprs).foldLeft(AttributeSet.empty)(
                  (acc, e) => acc ++ e.references)
              val newChild = agg.child match {
                case pr @ Project(projList, grandChild) =>
                  val slimProj = projList.filter(ne => stillNeeded.contains(ne.toAttribute))
                  if (slimProj.nonEmpty && slimProj.size < projList.size) {
                    val innerNeeded = slimProj.foldLeft(AttributeSet.empty)(
                      (acc, ne) => acc ++ ne.references)
                    val slimGrandChild = grandChild match {
                      case innerPr @ Project(innerList, ggc) =>
                        val s2 = innerList.filter(ne => innerNeeded.contains(ne.toAttribute))
                        if (s2.nonEmpty && s2.size < innerList.size) {
                          innerPr.copy(projectList = s2, child = ggc)
                        } else {
                          innerPr
                        }
                      case other => other
                    }
                    pr.copy(projectList = slimProj, child = slimGrandChild)
                  } else {
                    pr
                  }
                case other => other
              }
              agg.copy(
                groupingExpressions = prunedGroups,
                aggregateExpressions = newAggExprs,
                child = newChild)
            }
          }
        }
    }
    mapped.transformAllExpressionsWithPruning(
      _.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION)) {
      case sub: SubqueryExpression =>
        val np = rewrite(sub.plan)
        if (np eq sub.plan) sub else sub.withNewPlan(np)
    }
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) plan else rewrite(plan)
  }
}

/**
 * Replaces `Project(projList, Join(keep, dim, Inner, EqualTo(fk, pk)))` with a simple range filter
 * `fk IS NOT NULL AND fk >= min AND fk <= max` on `keep` when `dim` is an unfiltered Parquet
 * relation, no column of `dim` other than `pk` is projected, and `dim.pk` has been bitset-verified
 * across all row groups to be a dense duplicate-free bijection onto `[min, max]`.
 */
object EliminateVerifiedDensePKJoinRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, EqualTo, Expression, IsNotNull, NamedExpression}
  import org.apache.spark.sql.catalyst.plans.{Inner, LeftSemi}
  import org.apache.spark.sql.catalyst.plans.logical.{Filter, Join, Project}

  private val MAX_DIM_PK_SCAN_BYTES: Long = 2L * 1024L * 1024L * 1024L
  private val MAX_FILTERED_SEMI_DIM_BYTES: Long = 64L * 1024L * 1024L

  private def splitConj(e: Expression): Seq[Expression] = e match {
    case And(l, r) => splitConj(l) ++ splitConj(r)
    case other => Seq(other)
  }

  private def extractUnfilteredPKScan(
      p: LogicalPlan,
      pkAttr: Attribute): Option[HadoopFsRelation] = p match {
    case lr: LogicalRelation if lr.outputSet.contains(pkAttr) =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.partitionSchema.isEmpty &&
               fs.location.sizeInBytes > 0L &&
               fs.location.sizeInBytes <= MAX_DIM_PK_SCAN_BYTES =>
          Some(fs)
        case _ => None
      }
    case Project(projList, ch)
        if projList.forall(_.isInstanceOf[Attribute]) && p.outputSet.contains(pkAttr) =>
      extractUnfilteredPKScan(ch, pkAttr)
    case Filter(cond, ch) =>
      val onlyPkNotNull = splitConj(cond).forall {
        case IsNotNull(a: Attribute) => a.exprId == pkAttr.exprId
        case _ => false
      }
      if (onlyPkNotNull) extractUnfilteredPKScan(ch, pkAttr) else None
    case SubqueryAlias(_, ch) =>
      extractUnfilteredPKScan(ch, pkAttr)
    case _ =>
      None
  }

  private def extractFilteredPKScan(
      p: LogicalPlan,
      pkAttr: Attribute): Option[HadoopFsRelation] = p match {
    case lr: LogicalRelation if lr.outputSet.contains(pkAttr) =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.partitionSchema.isEmpty &&
               fs.location.sizeInBytes > 0L &&
               fs.location.sizeInBytes <= MAX_FILTERED_SEMI_DIM_BYTES =>
          Some(fs)
        case _ => None
      }
    case Project(projList, ch)
        if projList.forall(_.isInstanceOf[Attribute]) && p.outputSet.contains(pkAttr) =>
      extractFilteredPKScan(ch, pkAttr)
    case Filter(_, ch) =>
      extractFilteredPKScan(ch, pkAttr)
    case SubqueryAlias(_, ch) =>
      extractFilteredPKScan(ch, pkAttr)
    case _ =>
      None
  }

  private def substituteAttr(
      projList: Seq[NamedExpression],
      fromPk: Attribute,
      toFk: Attribute): Seq[NamedExpression] = {
    val safeFk: Expression =
      if (!fromPk.nullable && toFk.nullable) {
        org.apache.spark.sql.catalyst.expressions.KnownNotNull(toFk)
      } else {
        toFk
      }
    projList.map {
      case a: Attribute if a.exprId == fromPk.exprId =>
        Alias(safeFk, a.name)(exprId = a.exprId, qualifier = a.qualifier)
      case ne =>
        ne.transform {
          case a: Attribute if a.exprId == fromPk.exprId => safeFk
        }.asInstanceOf[NamedExpression]
    }
  }

  private def tryEliminateDropPk(
      projList: Seq[NamedExpression],
      keepSide: LogicalPlan,
      dimSide: LogicalPlan,
      fk: Attribute,
      pk: Attribute,
      allowFilteredSemi: Boolean): Option[LogicalPlan] = {
    val emptySet = org.apache.spark.sql.catalyst.expressions.AttributeSet.empty
    val neededRefs = projList.foldLeft(emptySet)(
      (acc, ne) => acc ++ ne.references)
    val dimRefs = dimSide.outputSet.intersect(neededRefs)
    if (dimRefs.nonEmpty || !keepSide.outputSet.contains(fk)) {
      None
    } else {
      extractUnfilteredPKScan(dimSide, pk) match {
        case Some(fs) =>
          for {
            (lo, hi) <- ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, pk.name)
            if (fk.dataType == LongType || fk.dataType == IntegerType) &&
               (fk.dataType != IntegerType || (lo >= Int.MinValue && hi <= Int.MaxValue))
          } yield {
            val filteredKeep = Filter(
              ParquetFooterStatsRule.makeMinimalFkFilter(keepSide, fk, lo, hi),
              keepSide)
            Project(projList, filteredKeep)
          }
        case None if allowFilteredSemi && hasKeepFactScan(keepSide) =>
          for {
            fs <- extractFilteredPKScan(dimSide, pk)
            _ <- ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, pk.name)
          } yield {
            val slimDim = if (dimSide.output.size == 1 && dimSide.output.head.exprId == pk.exprId) {
              dimSide
            } else {
              Project(Seq(pk), dimSide)
            }
            Project(
              projList,
              Join(
                keepSide,
                slimDim,
                LeftSemi,
                Some(EqualTo(fk, pk)),
                org.apache.spark.sql.catalyst.plans.logical.JoinHint.NONE))
          }
        case None =>
          None
      }
    }
  }

  private def tryEliminateUnderKeyAgg(
      agg: org.apache.spark.sql.catalyst.plans.logical.Aggregate,
      projList: Seq[NamedExpression],
      keepSide: LogicalPlan,
      dimSide: LogicalPlan,
      fk: Attribute,
      pk: Attribute): Option[LogicalPlan] = {
    val emptySet = org.apache.spark.sql.catalyst.expressions.AttributeSet.empty
    val neededRefs = projList.foldLeft(emptySet)(
      (acc, ne) => acc ++ ne.references)
    val extraDimRefs = (dimSide.outputSet -- Seq(pk)).intersect(neededRefs)
    val hasDirectPkGroup = agg.groupingExpressions.exists {
      case ga: Attribute => ga.exprId == pk.exprId
      case _ => false
    }
    val allPkGroupsPlain = agg.groupingExpressions.forall { ge =>
      !ge.references.contains(pk) || ge.isInstanceOf[Attribute]
    }
    val canDropOrPass = projList.forall {
      case a: Attribute if a.exprId == pk.exprId => true
      case other => !other.references.contains(pk)
    }
    if (!hasDirectPkGroup || !allPkGroupsPlain || !canDropOrPass ||
        extraDimRefs.nonEmpty || !keepSide.outputSet.contains(fk)) {
      None
    } else {
      for {
        fs <- extractUnfilteredPKScan(dimSide, pk)
        (lo, hi) <- ParquetFooterStatsRule.lookupVerifiedDenseUniqueRange(fs, pk.name)
        if (fk.dataType == LongType || fk.dataType == IntegerType) &&
           (fk.dataType != IntegerType || (lo >= Int.MinValue && hi <= Int.MaxValue))
      } yield {
        val filteredKeep = Filter(
          ParquetFooterStatsRule.makeMinimalFkFilter(keepSide, fk, lo, hi),
          keepSide)
        val cleanProj = (projList.filterNot {
          case a: Attribute => a.exprId == pk.exprId
          case _ => false
        } :+ fk).distinct
        val newGroups = agg.groupingExpressions.map {
          case ga: Attribute if ga.exprId == pk.exprId => fk
          case other => other
        }.distinct
        val newAggExprs = substituteAttr(agg.aggregateExpressions, pk, fk)
        agg.copy(
          groupingExpressions = newGroups,
          aggregateExpressions = newAggExprs,
          child = Project(cleanProj, filteredKeep))
      }
    }
  }

  private val LARGE_FACT_SEMI_GUARD_BYTES: Long = 256L * 1024L * 1024L
  private val MIN_KEEP_FACT_SEMI_BYTES: Long = 32L * 1024L * 1024L

  private def hasKeepFactScan(p: LogicalPlan): Boolean = p.exists {
    case lr: LogicalRelation =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.location.sizeInBytes >= MIN_KEEP_FACT_SEMI_BYTES =>
          true
        case _ => false
      }
    case _ => false
  }

  private def countInnerLargeFacts(p: LogicalPlan): Int = p match {
    case lr: LogicalRelation =>
      lr.relation match {
        case fs: HadoopFsRelation
            if fs.fileFormat.isInstanceOf[ParquetFileFormat] &&
               fs.location.sizeInBytes >= LARGE_FACT_SEMI_GUARD_BYTES =>
          1
        case _ => 0
      }
    case Project(_, ch) => countInnerLargeFacts(ch)
    case Filter(_, ch) => countInnerLargeFacts(ch)
    case SubqueryAlias(_, ch) => countInnerLargeFacts(ch)
    case Join(l, r, Inner, _, _) => countInnerLargeFacts(l) + countInnerLargeFacts(r)
    case Join(l, _, org.apache.spark.sql.catalyst.plans.LeftOuter, _, _) => countInnerLargeFacts(l)
    case Join(_, r, org.apache.spark.sql.catalyst.plans.RightOuter, _, _) => countInnerLargeFacts(r)
    case _ => 0
  }

  private def canSafelyConvertFilteredDimToSemi(p: LogicalPlan): Boolean = {
    if (p.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION)) {
      false
    } else {
      var hasUngrouped = false
      var tooManyInnerFacts = false
      p.foreach {
        case agg: org.apache.spark.sql.catalyst.plans.logical.Aggregate =>
          if (agg.groupingExpressions.isEmpty) {
            hasUngrouped = true
          } else if (countInnerLargeFacts(agg.child) > 2) {
            tooManyInnerFacts = true
          }
        case _ =>
      }
      !hasUngrouped && !tooManyInnerFacts
    }
  }

  private def rewriteTree(p: LogicalPlan, allowFilteredSemi: Boolean): LogicalPlan = {
    val mapped = p.transformUp {
      case agg: org.apache.spark.sql.catalyst.plans.logical.Aggregate =>
        agg.child match {
          case Project(
                projList,
                Join(left, right, Inner, Some(EqualTo(a1: Attribute, a2: Attribute)), hint))
              if hint.leftHint.isEmpty &&
                 hint.rightHint.isEmpty &&
                 a1.dataType == a2.dataType &&
                 (a1.dataType == LongType || a1.dataType == IntegerType) =>
            val (lKey, rKey) =
              if (left.outputSet.contains(a1) && right.outputSet.contains(a2)) {
                (Some(a1), Some(a2))
              } else if (left.outputSet.contains(a2) && right.outputSet.contains(a1)) {
                (Some(a2), Some(a1))
              } else {
                (None, None)
              }
            (lKey, rKey) match {
              case (Some(lk), Some(rk)) =>
                tryEliminateUnderKeyAgg(agg, projList, left, right, lk, rk)
                  .orElse(tryEliminateUnderKeyAgg(agg, projList, right, left, rk, lk))
                  .getOrElse(agg)
              case _ =>
                agg
            }
          case _ =>
            agg
        }
      case pr @ Project(
            projList,
            Join(left, right, Inner, Some(EqualTo(a1: Attribute, a2: Attribute)), hint))
          if hint.leftHint.isEmpty &&
             hint.rightHint.isEmpty &&
             a1.dataType == a2.dataType &&
             (a1.dataType == LongType || a1.dataType == IntegerType) =>
        val (lKey, rKey) =
          if (left.outputSet.contains(a1) && right.outputSet.contains(a2)) {
            (Some(a1), Some(a2))
          } else if (left.outputSet.contains(a2) && right.outputSet.contains(a1)) {
            (Some(a2), Some(a1))
          } else {
            (None, None)
          }
        (lKey, rKey) match {
          case (Some(lk), Some(rk)) =>
            tryEliminateDropPk(projList, left, right, lk, rk, allowFilteredSemi)
              .orElse(tryEliminateDropPk(projList, right, left, rk, lk, allowFilteredSemi))
              .getOrElse(pr)
          case _ =>
            pr
        }
    }
    mapped.transformAllExpressionsWithPruning(
      _.containsPattern(org.apache.spark.sql.catalyst.trees.TreePattern.PLAN_EXPRESSION)) {
      case sub: SubqueryExpression =>
        val np = rewriteTree(sub.plan, allowFilteredSemi = false)
        if (np eq sub.plan) sub else sub.withNewPlan(np)
    }
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) {
      plan
    } else {
      rewriteTree(plan, allowFilteredSemi = canSafelyConvertFilteredDimToSemi(plan))
    }
  }
}

object SafeMergeSubplansLogicalRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.trees.TreePattern.{JOIN, PLAN_EXPRESSION}

  private val mergeFixedPointCache =
    ThreadLocal.withInitial[java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean]](
      () => new java.util.IdentityHashMap[LogicalPlan, java.lang.Boolean](64))

  def clearCache(): Unit = {
    mergeFixedPointCache.get().clear()
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) {
      plan
    } else {
      val seen = mergeFixedPointCache.get()
      if (seen.containsKey(plan)) {
        plan
      } else {
        val hasJoin = plan.containsPattern(JOIN) || plan.containsPattern(PLAN_EXPRESSION)
        val withDisj = if (hasJoin) InferDisjunctiveJoinSideFiltersRule(plan) else plan
        val reassociated =
          if (hasJoin) ReassociateCoKeyedThreeWayInnerJoinRule(withDisj) else withDisj
        val res = com.nvidia.spark.rapids.shims.SparkShimImpl.applyShimLogicalPlanMerging(
          reassociated)
        if (seen.size() >= 64) seen.clear()
        seen.put(res, java.lang.Boolean.TRUE)
        res
      }
    }
  }
}

/**
 * Reassociates a co-keyed 3-way inner equi-join `Join(Project(Join(A, B, ak = bk)), C, ak = ck)`
 * into `Project(..., Join(Join(B, C, bk = ck), A, bk = ak))` when `A` scans at least 1.5x more
 * Parquet fact bytes than both `B` and `C` (e.g. TPC-DS Q78 `(ss JOIN ws) JOIN cs` -> `(ws JOIN
 * cs) JOIN ss`, collapsing the intermediate join output to a handful of rows before joining `ss`).
 */
object ReassociateCoKeyedThreeWayInnerJoinRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{And, Attribute, EqualTo, Expression}
  import org.apache.spark.sql.catalyst.plans.Inner
  import org.apache.spark.sql.catalyst.plans.logical.{Join, JoinHint, Project}

  private val MIN_LARGEST_FACT_BYTES: Long = 2L * 1024L * 1024L * 1024L
  private val MIN_SMALLER_FACT_BYTES: Long = 256L * 1024L * 1024L

  private def splitConj(e: Expression): Seq[Expression] = e match {
    case And(l, r) => splitConj(l) ++ splitConj(r)
    case other => Seq(other)
  }

  private def totalParquetBytes(p: LogicalPlan): Long = {
    var sum = 0L
    p.foreach {
      case lr: LogicalRelation =>
        lr.relation match {
          case fs: HadoopFsRelation if fs.fileFormat.isInstanceOf[ParquetFileFormat] =>
            sum += math.max(0L, fs.location.sizeInBytes)
          case _ =>
        }
      case _ =>
    }
    sum
  }

  private def extractAttrEquiPairs(
      cond: Expression,
      leftSet: org.apache.spark.sql.catalyst.expressions.AttributeSet,
      rightSet: org.apache.spark.sql.catalyst.expressions.AttributeSet)
    : Option[Seq[(Attribute, Attribute)]] = {
    val conjs = splitConj(cond)
    if (conjs.isEmpty) {
      None
    } else {
      val pairs = conjs.flatMap {
        case EqualTo(x: Attribute, y: Attribute) if x.dataType == y.dataType =>
          if (leftSet.contains(x) && rightSet.contains(y)) Some((x, y))
          else if (leftSet.contains(y) && rightSet.contains(x)) Some((y, x))
          else None
        case _ => None
      }
      if (pairs.size == conjs.size) Some(pairs) else None
    }
  }

  private def unwrapPureAttrProjectJoin(
      p: LogicalPlan): Option[(LogicalPlan, LogicalPlan, Expression)] = p match {
    case Join(a, b, Inner, Some(c), h) if h.leftHint.isEmpty && h.rightHint.isEmpty =>
      Some((a, b, c))
    case Project(projList, Join(a, b, Inner, Some(c), h))
        if h.leftHint.isEmpty &&
           h.rightHint.isEmpty &&
           projList.forall(_.isInstanceOf[Attribute]) =>
      Some((a, b, c))
    case _ => None
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) {
      plan
    } else {
      plan.transformUp {
        case jOuter @ Join(leftMid, rightC, Inner, Some(cOuter), hOuter)
            if hOuter.leftHint.isEmpty && hOuter.rightHint.isEmpty =>
          unwrapPureAttrProjectJoin(leftMid).flatMap { case (a, b, cInner) =>
            for {
              abPairs <- extractAttrEquiPairs(cInner, a.outputSet, b.outputSet)
              acPairs <- extractAttrEquiPairs(cOuter, a.outputSet, rightC.outputSet)
              if abPairs.size >= 2 &&
                 abPairs.size == acPairs.size &&
                 abPairs.map(_._1.exprId).toSet == acPairs.map(_._1.exprId).toSet &&
                 jOuter.outputSet.subsetOf(a.outputSet ++ b.outputSet ++ rightC.outputSet)
              bytesA = totalParquetBytes(a)
              bytesB = totalParquetBytes(b)
              bytesC = totalParquetBytes(rightC)
              if bytesA >= MIN_LARGEST_FACT_BYTES &&
                 bytesB >= MIN_SMALLER_FACT_BYTES &&
                 bytesC >= MIN_SMALLER_FACT_BYTES &&
                 bytesA >= (math.max(bytesB, bytesC) * 5L) / 4L
            } yield {
              val acByA = acPairs.map { case (ak, ck) => ak.exprId -> ck }.toMap
              val bcCond = abPairs.map { case (ak, bk) =>
                EqualTo(bk, acByA(ak.exprId))
              }.reduceLeft(And)
              val smallerJoin = if (bytesB <= bytesC) {
                Join(b, rightC, Inner, Some(bcCond), JoinHint.NONE)
              } else {
                Join(rightC, b, Inner, Some(bcCond), JoinHint.NONE)
              }
              val outerCond = abPairs.map { case (ak, bk) => EqualTo(bk, ak) }.reduceLeft(And)
              Project(jOuter.output, Join(smallerJoin, a, Inner, Some(outerCond), JoinHint.NONE))
            }
          }.getOrElse(jOuter)
      }
    }
  }
}

/**
 * Infers single-relation disjunctive filters implied by multi-table `OR` inner-join conditions
 * (such as TPC-DS Q13, Q48, Q85): whenever every disjunct `D_i` of an `OR` join condition has a
 * local conjunct `L_i` referencing only a preserved inner-joined `LogicalRelation` `R`, pushes
 * `OR_i(L_i)` onto `R` so `DataSourceStrategy` and `GpuFilterExec` prune non-matching fact rows
 * before executing downstream joins.
 */
object InferDisjunctiveJoinSideFiltersRule extends Rule[LogicalPlan] {
  import org.apache.spark.sql.catalyst.expressions.{And, Expression, Or}
  import org.apache.spark.sql.catalyst.plans.Inner
  import org.apache.spark.sql.catalyst.plans.logical.{Filter, Join, Project}

  private def splitConj(e: Expression): Seq[Expression] = e match {
    case And(l, r) => splitConj(l) ++ splitConj(r)
    case other => Seq(other)
  }

  private def splitDisj(e: Expression): Seq[Expression] = e match {
    case Or(l, r) => splitDisj(l) ++ splitDisj(r)
    case other => Seq(other)
  }

  private def collectInnerLeafRelations(p: LogicalPlan): Seq[LogicalRelation] = p match {
    case lr: LogicalRelation => Seq(lr)
    case Filter(_, ch) => collectInnerLeafRelations(ch)
    case Project(_, ch) => collectInnerLeafRelations(ch)
    case SubqueryAlias(_, ch) => collectInnerLeafRelations(ch)
    case Join(l, r, Inner, _, _) => collectInnerLeafRelations(l) ++ collectInnerLeafRelations(r)
    case _ => Nil
  }

  private def attachFilterToRelation(
      p: LogicalPlan,
      target: LogicalRelation,
      extraPreds: Seq[Expression]): LogicalPlan = p match {
    case lr: LogicalRelation if lr eq target =>
      Filter(extraPreds.reduceLeft(And), lr)
    case f @ Filter(cond, lr: LogicalRelation) if lr eq target =>
      val existing = splitConj(cond)
      val novel = extraPreds.filterNot(ep => existing.exists(_.semanticEquals(ep)))
      if (novel.isEmpty) f else Filter((existing ++ novel).reduceLeft(And), lr)
    case f @ Filter(_, ch) =>
      val nc = attachFilterToRelation(ch, target, extraPreds)
      if (nc eq ch) f else f.copy(child = nc)
    case pr @ Project(_, ch) =>
      val nc = attachFilterToRelation(ch, target, extraPreds)
      if (nc eq ch) pr else pr.copy(child = nc)
    case sa @ SubqueryAlias(_, ch) =>
      val nc = attachFilterToRelation(ch, target, extraPreds)
      if (nc eq ch) sa else sa.copy(child = nc)
    case j @ Join(l, r, Inner, _, _) =>
      val nl = attachFilterToRelation(l, target, extraPreds)
      val nr = attachFilterToRelation(r, target, extraPreds)
      if ((nl eq l) && (nr eq r)) j else j.copy(left = nl, right = nr)
    case other =>
      other
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    if (plan.isStreaming || !plan.resolved) {
      plan
    } else {
      val inferredByRel =
        new java.util.IdentityHashMap[LogicalRelation, mutable.ArrayBuffer[Expression]]()

      plan.foreach {
        case Join(l, r, Inner, Some(cond), _) =>
          val orConjs = splitConj(cond).filter(_.isInstanceOf[Or])
          if (orConjs.nonEmpty) {
            val leaves = collectInnerLeafRelations(l) ++ collectInnerLeafRelations(r)
            orConjs.foreach { orExpr =>
              val disjs = splitDisj(orExpr)
              if (disjs.length >= 2 && disjs.length <= 16) {
                val disjConjs = disjs.map(splitConj)
                leaves.foreach { lr =>
                  val outSet = lr.outputSet
                  val perDisjLocal = disjConjs.map { cs =>
                    cs.filter(c =>
                      c.deterministic &&
                        c.references.nonEmpty &&
                        c.references.subsetOf(outSet))
                  }
                  if (perDisjLocal.forall(_.nonEmpty)) {
                    val impliedOr = perDisjLocal.map(_.reduceLeft(And)).reduceLeft(Or)
                    var buf = inferredByRel.get(lr)
                    if (buf == null) {
                      buf = mutable.ArrayBuffer.empty[Expression]
                      inferredByRel.put(lr, buf)
                    }
                    if (!buf.exists(_.semanticEquals(impliedOr))) {
                      buf += impliedOr
                    }
                  }
                }
              }
            }
          }
        case _ =>
      }

      if (inferredByRel.isEmpty) {
        plan
      } else {
        var cur = plan
        val it = inferredByRel.entrySet().iterator()
        while (it.hasNext) {
          val entry = it.next()
          cur = attachFilterToRelation(cur, entry.getKey, entry.getValue.toSeq)
        }
        cur
      }
    }
  }
}
