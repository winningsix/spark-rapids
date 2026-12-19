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
import java.nio.charset.StandardCharsets

import scala.collection.mutable
import scala.util.control.NoStackTrace

import com.nvidia.spark.rapids.shims.{AnsiCastShim, TryModeShim}

import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.types._

/** Binary writer for the subset in cpp/lib/proto/extended_expression.proto.
 * Function anchors are local to a message. The native compiler interns common
 * subexpressions within the same branch guard.
 */
private[rapids] object GpuSubstraitExpressionSerializer {
  private type Bytes = Array[Byte]
  private case object Unsupported extends RuntimeException with NoStackTrace

  // Keep the wire format independent of Spark's version of protobuf.
  private class Message extends ByteArrayOutputStream {
    private def varint(value: Long): Unit = {
      var v = value
      while ((v & ~127L) != 0) {
        write((v.toInt & 127) | 128)
        v = v >>> 7
      }
      write(v.toInt)
    }

    def number(field: Int, value: Long): Unit = {
      varint(field << 3)
      varint(value)
    }

    def fixed(field: Int, bits: Long, width: Int): Unit = {
      varint((field << 3) | (if (width == 4) 5 else 1))
      (0 until width).foreach(i => write((bits >>> (8 * i)).toInt))
    }

    def bytes(field: Int, value: Bytes): Unit = {
      // Repeated subexpressions can otherwise grow exponentially.
      if (size() + value.length > 1024 * 1024) throw Unsupported
      varint((field << 3) | 2)
      varint(value.length)
      write(value, 0, value.length)
    }

    def text(field: Int, value: String): Unit =
      bytes(field, value.getBytes(StandardCharsets.UTF_8))
  }

  private def message(fill: Message => Unit): Bytes = {
    val m = new Message
    fill(m)
    m.toByteArray
  }

  private def nested(field: Int, value: Bytes): Bytes = message(_.bytes(field, value))

  private def dataType(t: DataType): Bytes = {
    def primitive(tag: Int): Bytes = nested(tag, Array.emptyByteArray)
    t match {
      case BooleanType => primitive(1)
      case ByteType => primitive(2)
      case ShortType => primitive(3)
      case IntegerType => primitive(5)
      case LongType => primitive(7)
      case FloatType => primitive(10)
      case DoubleType => primitive(11)
      case StringType => primitive(12)
      case DateType => primitive(16)
      case d: DecimalType => nested(24, message { m =>
        m.number(1, d.scale)
        m.number(2, d.precision)
      })
      case TimestampType => nested(34, message(_.number(1, 6)))
      case _ if t.typeName == "timestamp_ntz" => nested(33, message(_.number(1, 6)))
      case _ => throw Unsupported
    }
  }

  private def literal(value: Any, t: DataType): Bytes = nested(1, message { m =>
    if (value == null) {
      m.bytes(29, dataType(t))
    } else t match {
      case BooleanType => m.number(1, if (value == true) 1 else 0)
      case ByteType => m.number(2, value.asInstanceOf[Byte])
      case ShortType => m.number(3, value.asInstanceOf[Short])
      case IntegerType => m.number(5, value.asInstanceOf[Int])
      case LongType => m.number(7, value.asInstanceOf[Long])
      case FloatType => m.fixed(10, java.lang.Float.floatToRawIntBits(value.asInstanceOf[Float]), 4)
      case DoubleType =>
        m.fixed(11, java.lang.Double.doubleToRawLongBits(value.asInstanceOf[Double]), 8)
      case StringType => m.text(12, value.toString)
      case DateType => m.number(16, value.asInstanceOf[Int])
      case d: DecimalType =>
        val unscaled = value.asInstanceOf[Decimal].toJavaBigDecimal.setScale(d.scale).unscaledValue
        if (unscaled.bitLength > 63) throw Unsupported
        val bytes = unscaled.toByteArray.reverse
        val sign = if (unscaled.signum < 0) (-1).toByte else 0.toByte
        m.bytes(24, message { dec =>
          dec.bytes(1, bytes.padTo(16, sign))
          dec.number(2, d.precision)
          dec.number(3, d.scale)
        })
      case _ => throw Unsupported
    }
  })

  def serialize(roots: Seq[Expression], input: Seq[Attribute]): Option[Bytes] = {
    if (roots.isEmpty || roots.size > 8 || input.isEmpty || input.size > 8) {
      None
    } else {
      try {
        Some(new Encoder(input).encode(roots))
      } catch {
        case Unsupported => None
      }
    }
  }

  private class Encoder(input: Seq[Attribute]) {
    private val anchors = mutable.LinkedHashMap.empty[String, Int]
    private var remaining = 256 // Bound expansion of shared DAGs before native validation.

    def encode(roots: Seq[Expression]): Bytes = message { m =>
      val refs = roots.map(expression)
      anchors.foreach { case (name, id) =>
        m.bytes(2, nested(3, message { f =>
          f.number(2, id)
          f.text(3, name)
        }))
      }
      refs.foreach(ref => m.bytes(3, nested(1, ref)))
      m.bytes(4, nested(2, message { schema =>
        input.foreach(a => schema.bytes(1, dataType(a.dataType)))
      }))
    }

    private def field(i: Int, t: DataType): Bytes = nested(2, message { m =>
      if (i < 0 || i >= input.size || input(i).dataType != t) throw Unsupported
      m.bytes(1, nested(2, message(_.number(1, i))))
      m.bytes(4, Array.emptyByteArray)
    })

    private def call(name: String, out: DataType, args: Seq[Bytes],
        mode: String = "LEGACY", zone: Option[String] = None): Bytes = nested(3, message { m =>
      def option(key: String, value: String): Unit = m.bytes(5, message { opt =>
        opt.text(1, key)
        opt.text(2, value)
      })
      m.number(1, anchors.getOrElseUpdate(name, anchors.size + 1))
      m.bytes(3, dataType(out))
      args.foreach(arg => m.bytes(4, nested(3, arg)))
      option("eval_mode", mode)
      zone.foreach(option("timezone", _))
    })

    private def cases(arms: Seq[(Expression, Expression)], other: Option[Expression],
        t: DataType): Bytes = nested(6, message { m =>
      arms.foreach { case (cond, value) =>
        m.bytes(1, message { c =>
          c.bytes(1, expression(cond))
          c.bytes(2, expression(value))
        })
      }
      m.bytes(2, other.map(expression).getOrElse(literal(null, t)))
    })

    private def negate(x: Bytes): Bytes = call("not", BooleanType, Seq(x))

    private def inSet(child: Expression, values: Seq[Any]): Bytes = {
      // Leave empty-set and floating NaN compatibility rules to Spark.
      if (values.isEmpty || values.size > 8 ||
          child.dataType == FloatType || child.dataType == DoubleType) {
        throw Unsupported
      }
      val key = expression(child)
      values.map { v =>
        call("equal", BooleanType, Seq(key, literal(v, child.dataType)))
      }.reduceLeft((l, r) => call("or", BooleanType, Seq(l, r)))
    }

    // The native formatter accepts a subset of Spark datetime patterns. Keep
    // other patterns on the existing GPU path instead of failing at execution.
    private def dateFormat(e: Expression, zone: Option[String]): Bytes = {
      val pattern = e.children.last match {
        case GpuLiteral(v, StringType) if v != null => v.toString
        case Literal(v, StringType) if v != null => v.toString
        case _ => throw Unsupported
      }
      val tokens = "([a-zA-Z])\\1*".r.findAllIn(pattern)
      val valid = tokens.forall { t =>
        Set("yyyy", "yy", "MM", "dd", "HH", "mm", "ss").contains(t) ||
          (t.startsWith("S") && t.length <= 9)
      }
      if (!valid || pattern.contains("'")) throw Unsupported
      call("date_format", StringType, e.children.map(expression), zone = zone)
    }

    private def mode(ansi: Boolean): String = if (ansi) "ANSI" else "LEGACY"

    private def tryCast(bridge: GpuCpuBridgeExpression): Bytes = {
      def integral(t: DataType): Boolean =
        t == ByteType || t == ShortType || t == IntegerType || t == LongType

      bridge.cpuExpression match {
        case c: Cast if AnsiCastShim.getEvalMode(c) == GpuEvalMode.TRY &&
            integral(c.child.dataType) && integral(c.dataType) &&
            c.dataType == bridge.dataType && bridge.gpuInputs.forall(_.isInstanceOf[Attribute]) =>
          // The bridge uses its own ordinals, independent of the operator input order.
          expression(c.transformUp {
            case b: BoundReference =>
              val attr = bridge.gpuInputs.lift(b.ordinal).getOrElse(throw Unsupported)
              if (attr.dataType != b.dataType) throw Unsupported
              attr
          })
        case _ => throw Unsupported
      }
    }

    private def expression(e: Expression): Bytes = {
      remaining -= 1
      if (remaining < 0) throw Unsupported
      def op(name: String, eval: String = "LEGACY", zone: Option[String] = None): Bytes =
        call(name, e.dataType, e.children.map(expression), eval, zone)
      def cast(eval: String, zone: Option[String]): Bytes = {
        val child = e.children.head
        if (e.dataType == DateType) {
          op("to_date", eval, zone)
        } else if (Seq(child.dataType, e.dataType).exists(t =>
            t == StringType || t.isInstanceOf[DecimalType])) {
          op("cast", eval, zone)
        } else {
          nested(11, message { m =>
            m.bytes(1, dataType(e.dataType))
            m.bytes(2, expression(child))
            m.number(3, if (eval == "TRY") 1 else if (eval == "ANSI") 2 else 0)
          })
        }
      }
      e match {
        case a: Attribute => field(input.indexWhere(_.exprId == a.exprId), a.dataType)
        case b: BoundReference => field(b.ordinal, b.dataType)
        case b: GpuBoundReference => field(b.ordinal, b.dataType)
        case l: Literal => literal(l.value, l.dataType)
        case l: GpuLiteral => literal(l.value, l.dataType)
        case a: Alias => expression(a.child)
        case a: GpuAlias => expression(a.child)
        case b: GpuCpuBridgeExpression => tryCast(b)
        case a: GpuNativeExpression => expression(a.child)
        case a: GpuProjectAstExpressionBase => expression(a.child)
        case a: GpuAdd => op("add", mode(a.failOnError))
        case a: GpuSubtract => op("subtract", mode(a.failOnError))
        case a: GpuMultiply => op("multiply", mode(a.failOnError))
        case a: GpuDivide => op("divide", mode(a.failOnError))
        case a: GpuRemainder => op("remainder", mode(a.failOnError))
        case a: GpuAbs => op("abs", mode(a.failOnError))
        case a: GpuUnaryMinus => op("negate", mode(a.failOnError))
        case a: Add => op("add", TryModeShim.getEvalMode(a).toString)
        case a: Subtract => op("subtract", TryModeShim.getEvalMode(a).toString)
        case a: Multiply => op("multiply", TryModeShim.getEvalMode(a).toString)
        case a: Divide => op("divide", TryModeShim.getEvalMode(a).toString)
        case a: Remainder => op("remainder", TryModeShim.getEvalMode(a).toString)
        case a: GpuCast => cast(mode(a.ansiMode), a.timeZoneId)
        case a: Cast => cast(AnsiCastShim.getEvalMode(a).toString, a.timeZoneId)
        case _: GpuBitwiseAnd | _: BitwiseAnd => op("bitwise_and")
        case _: GpuBitwiseOr | _: BitwiseOr => op("bitwise_or")
        case _: GpuBitwiseXor | _: BitwiseXor => op("bitwise_xor")
        case _: GpuBitwiseNot | _: BitwiseNot => op("bitwise_not")
        case _: GpuEqualTo | _: EqualTo => op("equal")
        case _: GpuGreaterThan | _: GreaterThan => op("gt")
        case _: GpuLessThan | _: LessThan => op("lt")
        case _: GpuGreaterThanOrEqual | _: GreaterThanOrEqual => negate(op("lt"))
        case _: GpuLessThanOrEqual | _: LessThanOrEqual => negate(op("gt"))
        case _: GpuIsNull | _: IsNull => op("is_null")
        case _: GpuIsNotNull | _: IsNotNull => negate(op("is_null"))
        case _: GpuIsNan | _: IsNaN => op("is_nan")
        case _: GpuNot | _: Not => op("not")
        case _: GpuAnd | _: And => op("and")
        case _: GpuOr | _: Or => op("or")
        case _: GpuIf | _: If =>
          cases(Seq(e.children.head -> e.children(1)), Some(e.children(2)), e.dataType)
        case c: GpuCaseWhen => cases(c.branches, c.elseValue, c.dataType)
        case c: CaseWhen => cases(c.branches, c.elseValue, c.dataType)
        case i: GpuInSet => inSet(i.child, i.list)
        case i: InSet => inSet(i.child, i.hset.toSeq)
        case _: GpuCoalesce | _: Coalesce => op("coalesce")
        case g: GpuGetJsonObject if g.savePathForVerify.isEmpty => op("get_json_object")
        case _: GetJsonObject => op("get_json_object")
        case d: GpuDateFormatClass => dateFormat(d, d.timeZoneId)
        case d: DateFormatClass => dateFormat(d, d.timeZoneId)
        case _: GpuReverse | _: Reverse => op("reverse")
        case _: GpuLength | _: Length => op("char_length")
        case _: GpuConcat | _: Concat => op("concat")
        case l: GpuLike if l.escapeChar == '\\' => op("like")
        case l: Like if l.escapeChar == '\\' => op("like")
        case r: GpuRound => op("round", mode(r.ansiEnabled))
        case r: GpuBRound => op("bround", mode(r.ansiEnabled))
        case _ => throw Unsupported
      }
    }
  }
}
