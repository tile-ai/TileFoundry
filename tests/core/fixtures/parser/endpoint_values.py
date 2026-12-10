"""Slice endpoints written as integer arithmetic, each next to the integers it comes to.

On a swizzled base a static origin moves into the layout offset, and on a plain one it stays in the
access relation; ``x[4:2]`` is empty. ``8 + 8`` passed to ``tf.slice`` is a sum of two scalar
tensors, not an endpoint, and starts the window where a runtime ``k`` would. ``i - i + 2`` reads
``i`` but comes to ``2``, so its window reads no runtime value. ``7 // (0 - 3)`` and ``7 % (0 - 3)``
divide as Python does, to ``-3`` and ``-2``. ``2 * 2`` beside a runtime start ``i * 2`` comes to
``4`` as the literal does.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="hir", target=cpu.Target())
class ColumnsLiteral:
    @func
    def hir(buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)]):
        return buf[:, 16:32]


@module(entry="hir", target=cpu.Target())
class ColumnsArithmetic:
    @func
    def hir(buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)]):
        return buf[:, 8 * 2 : 8 * 4]


@module(entry="hir", target=cpu.Target())
class ColumnsTensorSum:
    @func
    def hir(buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)]):
        return tf.slice(buf, (0, 8 + 8), sizes=(64, 16), strides=(1, 1))


@module(entry="hir", target=cpu.Target())
class ColumnsRuntime:
    @func
    def hir(
        buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)],
        k: Tensor[(), "i64"],
    ):
        return tf.slice(buf, (0, k), sizes=(64, 16), strides=(1, 1))


@module(entry="hir", target=cpu.Target())
class RowsLiteral:
    @func
    def hir(buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)]):
        return buf[16:32, :]


@module(entry="hir", target=cpu.Target())
class RowsArithmetic:
    @func
    def hir(buf: Tensor[(64, 64), "f16", Layout((64, 64), (64, 1)) | Swizzle(3, 4, 3)]):
        return buf[8 * 2 : 8 * 4, :]


@module(entry="hir", target=cpu.Target())
class PlainRowsLiteral:
    @func
    def hir(buf: Tensor[(64, 64), "f16"]):
        return buf[16:32, :]


@module(entry="hir", target=cpu.Target())
class PlainRowsArithmetic:
    @func
    def hir(buf: Tensor[(64, 64), "f16"]):
        return buf[20 - 4 : 32, :]


@module(entry="hir", target=cpu.Target())
class ReversedLiteral:
    @func
    def hir(x: Tensor[(8,), "f32"]):
        return x[4:2]


@module(entry="hir", target=cpu.Target())
class ReversedArithmetic:
    @func
    def hir(x: Tensor[(8,), "f32"]):
        return x[2 * 2 : 1 + 1]


@module(entry="hir", target=cpu.Target())
class CancelledLiteral:
    @func
    def hir(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        return x[2:8, :]


@module(entry="hir", target=cpu.Target())
class CancelledArithmetic:
    @func
    def hir(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        return x[i - i + 2 : 8, :]


@module(entry="hir", target=cpu.Target())
class DivisorLiteral:
    @func
    def hir(x: Tensor[(8, 8), "f32"]):
        return x[1:8, :]


@module(entry="hir", target=cpu.Target())
class DivisorArithmetic:
    @func
    def hir(x: Tensor[(8, 8), "f32"]):
        return x[7 // (0 - 3) + 4 : 8, :]


@module(entry="hir", target=cpu.Target())
class ModulusLiteral:
    @func
    def hir(x: Tensor[(8, 8), "f32"]):
        return x[2:8, :]


@module(entry="hir", target=cpu.Target())
class ModulusArithmetic:
    @func
    def hir(x: Tensor[(8, 8), "f32"]):
        return x[7 % (0 - 3) + 4 : 8, :]


@module(entry="hir", target=cpu.Target())
class ProductBesideLiteral:
    @func
    def hir(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        return x[i * 2 : i * 2 + 2, 4:8]


@module(entry="hir", target=cpu.Target())
class ProductBesideArithmetic:
    @func
    def hir(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        return x[i * 2 : i * 2 + 2, 2 * 2 : 8]
