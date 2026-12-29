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

package com.nvidia.spark.rapids.parquet

import java.io.ByteArrayOutputStream
import java.nio.{ByteBuffer, ByteOrder}
import java.util.Arrays

import ai.rapids.cudf.{ByteRange, DeviceMemoryBuffer, HostMemoryBuffer}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import org.apache.parquet.format._
import org.scalatest.funsuite.AnyFunSuite
import org.xerial.snappy.Snappy

import org.apache.spark.sql.types.{LongType, StringType, StructField, StructType}

class PackedPagesSuite extends AnyFunSuite {
  private def decode(valid: Byte = 1, first: Byte = 0x44, header: Byte = 127,
      requestedName: String = "key", strings: Int = 0): Option[Seq[Long]] = {
    assume(getClass.getResource("/libpacked_pages_trusted.so") != null)
    val buf = new ByteArrayOutputStream()
    val dict = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(-3).putLong(9)
    val compressed = Snappy.compress(dict.array())
    Util.writePageHeader(new PageHeader(PageType.DICTIONARY_PAGE, 16, compressed.length)
      .setDictionary_page_header(new DictionaryPageHeader(2, Encoding.PLAIN)), buf)
    buf.write(compressed)
    val offset = 4L + buf.size()
    // 509 defined values, a full 63-group run and one padded group. Two bits per id.
    val ids = Array[Byte](3, 0, 0, 0, 0xfa.toByte, 7, valid, 2, header, first) ++
      Array.fill[Byte](125)(0x44) ++ Array[Byte](3, 0x44, 0)
    val encoded = Snappy.compress(ids)
    val enc = Encoding.RLE_DICTIONARY
    Util.writePageHeader(new PageHeader(PageType.DATA_PAGE, ids.length, encoded.length)
      .setData_page_header(new DataPageHeader(509, enc, Encoding.RLE, Encoding.RLE)), buf)
    buf.write(encoded)
    val column = new ColumnMetaData(Type.INT64, Arrays.asList(Encoding.PLAIN, enc),
      Arrays.asList("key"), CompressionCodec.SNAPPY, 509, ids.length + 16, buf.size(), offset)
      .setDictionary_page_offset(4)
    val chunks = new java.util.ArrayList[ColumnChunk]()
    val fields = new java.util.ArrayList[SchemaElement]()
    fields.add(new SchemaElement("schema").setNum_children(1 + strings))
    val inputs = scala.collection.mutable.ArrayBuffer.empty[Array[Byte]]
    val ranges = scala.collection.mutable.ArrayBuffer.empty[ByteRange]
    for (i <- 0 until strings) {
      val name = s"s$i"
      val raw = if (i == 0) Array[Byte](1, 0, 0, 0, 65, 2, 0, 0, 0, 66, 67)
        else Array[Byte](1, 0, 0, 0, 88, 1, 0, 0, 0, 89)
      val values = Snappy.compress(raw)
      val str = new ByteArrayOutputStream()
      Util.writePageHeader(new PageHeader(PageType.DICTIONARY_PAGE, raw.length, values.length)
        .setDictionary_page_header(new DictionaryPageHeader(2, Encoding.PLAIN)), str)
      str.write(values)
      val at = 4L + buf.size() + inputs.map(_.length).sum
      val start = at + str.size()
      // RLE of value 1 for 501 rows, followed by eight alternating dictionary ids.
      val stream = Array[Byte](3, 0, 0, 0, 0xfa.toByte, 7, 1, 1,
        0xea.toByte, 7, (1 - i).toByte, 3, 0xaa.toByte)
      val runs = Snappy.compress(stream)
      Util.writePageHeader(new PageHeader(PageType.DATA_PAGE, stream.length, runs.length)
        .setData_page_header(new DataPageHeader(509, enc, Encoding.RLE, Encoding.RLE)), str)
      str.write(runs)
      val data = new ColumnMetaData(Type.BYTE_ARRAY, Arrays.asList(Encoding.PLAIN, enc),
        Arrays.asList(name), CompressionCodec.SNAPPY, 509, raw.length + stream.length,
        str.size(), start).setDictionary_page_offset(at)
      chunks.add(new ColumnChunk(at).setMeta_data(data))
      fields.add(new SchemaElement(name).setType(Type.BYTE_ARRAY)
        .setConverted_type(ConvertedType.UTF8).setRepetition_type(FieldRepetitionType.OPTIONAL))
      inputs += str.toByteArray
      ranges += new ByteRange(at, str.size())
    }
    inputs += buf.toByteArray
    ranges += new ByteRange(4, buf.size())
    chunks.add(new ColumnChunk(4).setMeta_data(column))
    fields.add(new SchemaElement("key").setType(Type.INT64)
      .setRepetition_type(FieldRepetitionType.OPTIONAL))
    val group = new RowGroup(chunks, inputs.map(_.length.toLong).sum, 509)
    val md = new FileMetaData(1, fields, 509, Arrays.asList(group))
    val metadata = new ByteArrayOutputStream()
    Util.writeFileMetaData(md, metadata)
    val keys = Seq(StructField(requestedName, LongType))
    val schema = StructType(Seq.tabulate(strings)(i => StructField(s"s$i", StringType)) ++ keys)
    withRetryNoSplit[Option[Seq[Long]]] {
      val hosts = inputs.toArray.safeMap(bytes => HostMemoryBuffer.allocate(bytes.length))
      withResource(new FetchedColumnChunks(Array(0), hosts)) { fetched =>
        hosts.indices.foreach(i => hosts(i).setBytes(0, inputs(i), 0, inputs(i).length))
        val plan = PackedPages.plan(metadata.toByteArray, schema, fetched, ranges.toArray)
        withResource(plan) { opt =>
          opt.flatMap { plan =>
            withResource(hosts.safeMap(h => DeviceMemoryBuffer.allocate(h.getLength))) { dev =>
              hosts.indices.foreach(i => dev(i).copyFromHostBuffer(hosts(i)))
              plan.materialize(dev).map { table =>
                withResource(table) { t =>
                  if (strings > 0) {
                    withResource(t.getColumn(0).copyToHost()) { col =>
                      (0 until 509).foreach { i =>
                        val expected = if (i < 501 || i % 2 == 0) "BC" else "A"
                        assert(col.getJavaString(i) == expected)
                      }
                    }
                  }
                  if (strings == 2) {
                    withResource(t.getColumn(1).copyToHost()) { col =>
                      (0 until 509).foreach { i =>
                        val expected = if (i < 501 || i % 2 != 0) "X" else "Y"
                        assert(col.getJavaString(i) == expected)
                      }
                    }
                  }
                  withResource(t.getColumn(schema.length - 1).copyToHost()) { col =>
                    (0 until t.getRowCount.toInt).map(i => col.getLong(i))
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  test("decode a packed dictionary through a padded final run") {
    assert(decode().contains((0 until 509).map(i => if (i % 2 == 0) -3L else 9L)))
  }

  test("interleaved string and numeric dictionaries preserve order and dictionary references") {
    assume(System.getProperty("os.arch") == "amd64")
    assert(decode(strings = 1).contains((0 until 509).map(i => if (i % 2 == 0) -3L else 9L)))
  }

  test("variable and single-byte dictionaries use independent index ranges") {
    assume(System.getProperty("os.arch") == "amd64")
    assert(decode(strings = 2).contains((0 until 509).map(i => if (i % 2 == 0) -3L else 9L)))
  }

  test("reject nulls, out-of-range indexes, irregular runs and schema mismatches") {
    assert(decode(valid = 0).isEmpty)
    assert(decode(first = 3).isEmpty)
    assert(decode(header = 4).isEmpty)
    assert(decode(requestedName = "other").isEmpty)
  }

  test("decode numeric dictionary page with mixed RLE repeat and bit-packed literal runs") {
    assume(getClass.getResource("/libpacked_pages_trusted.so") != null)
    val buf = new ByteArrayOutputStream()
    val dict = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(-3L).putLong(9L)
    val compDict = Snappy.compress(dict.array())
    Util.writePageHeader(new PageHeader(PageType.DICTIONARY_PAGE, 16, compDict.length)
      .setDictionary_page_header(new DictionaryPageHeader(2, Encoding.PLAIN)), buf)
    buf.write(compDict)
    val dataOff = 4L + buf.size()
    // 509 non-null rows, 1-bit dictionary: RLE of id 1 for 501 rows + 8 alternating literal ids.
    val rleAndLit = Array[Byte](3, 0, 0, 0, 0xfa.toByte, 7, 1, 1,
      0xea.toByte, 7, 1, 3, 0xaa.toByte)
    val compData = Snappy.compress(rleAndLit)
    val enc = Encoding.RLE_DICTIONARY
    Util.writePageHeader(new PageHeader(PageType.DATA_PAGE, rleAndLit.length, compData.length)
      .setData_page_header(new DataPageHeader(509, enc, Encoding.RLE, Encoding.RLE)), buf)
    buf.write(compData)
    val colMeta = new ColumnMetaData(Type.INT64, Arrays.asList(Encoding.PLAIN, enc),
      Arrays.asList("key"), CompressionCodec.SNAPPY, 509, rleAndLit.length + 16,
      buf.size(), dataOff).setDictionary_page_offset(4L)
    val chunks = Arrays.asList(new ColumnChunk(4L).setMeta_data(colMeta))
    val fields = Arrays.asList(
      new SchemaElement("schema").setNum_children(1),
      new SchemaElement("key").setType(Type.INT64)
        .setRepetition_type(FieldRepetitionType.OPTIONAL))
    val md = new FileMetaData(1, fields, 509, Arrays.asList(new RowGroup(chunks, buf.size(), 509)))
    val metaOut = new ByteArrayOutputStream()
    Util.writeFileMetaData(md, metaOut)
    val rawChunk = buf.toByteArray
    val schema = StructType(Seq(StructField("key", LongType)))
    val ranges = Array(new ByteRange(4L, rawChunk.length))
    val decoded = withRetryNoSplit[Option[Seq[Long]]] {
      val host = HostMemoryBuffer.allocate(rawChunk.length)
      withResource(new FetchedColumnChunks(Array(0), Array(host))) { fetched =>
        host.setBytes(0, rawChunk, 0, rawChunk.length)
        withResource(PackedPages.plan(metaOut.toByteArray, schema, fetched, ranges)) { planOpt =>
          planOpt.flatMap { plan =>
            withResource(DeviceMemoryBuffer.allocate(host.getLength)) { dev =>
              dev.copyFromHostBuffer(host)
              plan.materialize(Array(dev)).map { tbl =>
                withResource(tbl) { t =>
                  withResource(t.getColumn(0).copyToHost()) { hCol =>
                    (0 until t.getRowCount.toInt).map(i => hCol.getLong(i))
                  }
                }
              }
            }
          }
        }
      }
    }
    val expected = (0 until 509).map { i =>
      if (i < 501) 9L else if ((i - 501) % 2 == 0) -3L else 9L
    }
    assert(decoded.contains(expected))
  }

  test("zero-bit single-entry string dictionary with multi-run defs decodes alongside numeric") {
    val numBuf = new ByteArrayOutputStream()
    val numPayload = ByteBuffer.allocate(4 + 2 + 4 * 8).order(ByteOrder.LITTLE_ENDIAN)
    numPayload.putInt(2).put((4 << 1).toByte).put(1.toByte)
    numPayload.putLong(10L).putLong(20L).putLong(30L).putLong(40L)
    val compNum = Snappy.compress(numPayload.array())
    Util.writePageHeader(new PageHeader(PageType.DATA_PAGE, numPayload.capacity(), compNum.length)
      .setData_page_header(new DataPageHeader(4, Encoding.PLAIN, Encoding.RLE, Encoding.RLE)),
      numBuf)
    numBuf.write(compNum)
    val rawNum = numBuf.toByteArray

    val strBuf = new ByteArrayOutputStream()
    val strDict = ByteBuffer.allocate(6).order(ByteOrder.LITTLE_ENDIAN)
      .putInt(2).put('O'.toByte).put('K'.toByte)
    val compStrDict = Snappy.compress(strDict.array())
    Util.writePageHeader(new PageHeader(PageType.DICTIONARY_PAGE, 6, compStrDict.length)
      .setDictionary_page_header(new DictionaryPageHeader(1, Encoding.PLAIN)), strBuf)
    strBuf.write(compStrDict)
    val strOff = 4L + rawNum.length
    val strDataOff = strOff + strBuf.size()
    // Two non-null definition runs (2 rows + 2 rows) followed by bitWidth = 0.
    val zeroBitPage = Array[Byte](4, 0, 0, 0, 4, 1, 4, 1, 0)
    val compStrData = Snappy.compress(zeroBitPage)
    Util.writePageHeader(
      new PageHeader(PageType.DATA_PAGE, zeroBitPage.length, compStrData.length)
        .setData_page_header(
          new DataPageHeader(4, Encoding.RLE_DICTIONARY, Encoding.RLE, Encoding.RLE)),
      strBuf)
    strBuf.write(compStrData)
    val rawStr = strBuf.toByteArray

    val c0 = new ColumnMetaData(Type.INT64, Arrays.asList(Encoding.PLAIN),
      Arrays.asList("k"), CompressionCodec.SNAPPY, 4, numPayload.capacity(),
      rawNum.length, 4L)
    val c1 = new ColumnMetaData(
      Type.BYTE_ARRAY, Arrays.asList(Encoding.PLAIN, Encoding.RLE_DICTIONARY),
      Arrays.asList("tag"), CompressionCodec.SNAPPY, 4, 6 + zeroBitPage.length,
      rawStr.length, strDataOff).setDictionary_page_offset(strOff)
    val chunks = Arrays.asList(
      new ColumnChunk(4L).setMeta_data(c0),
      new ColumnChunk(strOff).setMeta_data(c1))
    val fields = Arrays.asList(
      new SchemaElement("schema").setNum_children(2),
      new SchemaElement("k").setType(Type.INT64)
        .setRepetition_type(FieldRepetitionType.OPTIONAL),
      new SchemaElement("tag").setType(Type.BYTE_ARRAY)
        .setConverted_type(org.apache.parquet.format.ConvertedType.UTF8)
        .setRepetition_type(FieldRepetitionType.OPTIONAL))
    val md = new FileMetaData(
      1, fields, 4, Arrays.asList(new RowGroup(chunks, rawNum.length + rawStr.length, 4)))
    val metaOut = new ByteArrayOutputStream()
    Util.writeFileMetaData(md, metaOut)
    val schema = StructType(Seq(StructField("k", LongType), StructField("tag", StringType)))
    val ranges = Array(new ByteRange(4L, rawNum.length), new ByteRange(strOff, rawStr.length))

    val decoded = withRetryNoSplit[Option[(Seq[Long], Seq[String])]] {
      val h0 = HostMemoryBuffer.allocate(rawNum.length)
      val h1 = com.nvidia.spark.rapids.Arm.closeOnExcept(h0)(
        _ => HostMemoryBuffer.allocate(rawStr.length))
      withResource(new FetchedColumnChunks(Array(0), Array(h0, h1))) { fetched =>
        h0.setBytes(0, rawNum, 0, rawNum.length)
        h1.setBytes(0, rawStr, 0, rawStr.length)
        withResource(PackedPages.plan(metaOut.toByteArray, schema, fetched, ranges)) { planOpt =>
          planOpt.flatMap { plan =>
            withResource(DeviceMemoryBuffer.allocate(h0.getLength)) { d0 =>
              withResource(DeviceMemoryBuffer.allocate(h1.getLength)) { d1 =>
                d0.copyFromHostBuffer(h0)
                d1.copyFromHostBuffer(h1)
                plan.materialize(Array(d0, d1)).map { tbl =>
                  withResource(tbl) { t =>
                    withResource(t.getColumn(0).copyToHost()) { hk =>
                      withResource(t.getColumn(1).copyToHost()) { hs =>
                        ((0L until 4L).map(hk.getLong), (0L until 4L).map(hs.getJavaString))
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    assert(decoded.contains((Seq(10L, 20L, 30L, 40L), Seq("OK", "OK", "OK", "OK"))))
  }
}
