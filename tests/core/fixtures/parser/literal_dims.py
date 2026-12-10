"""Integer literals in dimensions, read as written.

``-1`` is a stride and ``-32`` an offset, each a signed literal. ``task // (3 * 2)`` and ``2 * 2``
stay products, as the printer writes the endpoint it was given; beside a runtime start the window
is a subscript, a runtime size written as the stop it comes to (``i:n``). ``k - k + 2`` reads
``k`` by its name. A tile window moved by ``t * (1 + 1)`` keeps that arithmetic, also once read
back from a print that names the window, and ``t - (1 + 1)`` keeps ``t + -1 * (1 + 1)``, the tree
the parser builds. A window at a tile loop's variable that is not its tile stays ``tf.slice``.
``ceildiv(7, 1 + 1)`` writes its one divisor node once; the division spelled out keeps both.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="backward", target=cpu.Target())
class Backward:
    @func
    def backward(
        x: Tensor[(32,), "f32", ((32,), (-1,)) + 31], y: Tensor[(32,), "f32", ((32,), (1,)) + -32]
    ):
        return x


@module(entry="grouped_row", target=cpu.Target())
class GroupedRow:
    @prim_func(target=cpu.Target())
    def grouped_row(out: Tensor[(64,), "f32"]):
        for task in range(12):
            _row = T.ptr_of(out[task // (3 * 2):task // (3 * 2) + 1])


@module(entry="rows", target=cpu.Target())
class RuntimeRows:
    @func
    def rows(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        return x[i : i + 2, 2 * 2 : 8]


@module(entry="rows", target=cpu.Target())
class RuntimeStop:
    @func
    def rows(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"], n: Tensor[(), "i64"]):
        return x[i : n, 2 * 2 : 8]


@module(entry="rows", target=cpu.Target())
class ComputedCancelled:
    @func
    def rows(x: Tensor[(8, 8), "f32"], i: Tensor[(), "i64"]):
        k = i + 1
        return x[k - k + 2 : 8, :]


@module(entry="scaled", target=cpu.Target())
class TileScale:
    @func
    def scaled(z: Tensor[(128,), "f32"]):
        out = z[0:16] + 0.0
        for t in tf.tile(64, 16):
            out = z[t * (1 + 1)] + 0.0
        return out


@module(entry="shifted", target=cpu.Target())
class TileShiftBack:
    @func
    def shifted(z: Tensor[(128,), "f32"]):
        out = z[14:30] + 0.0
        for t in tf.tile(16, 128, 16):
            out = z[t - (1 + 1)] + 0.0
        return out


@module(entry="staged", target=cpu.Target())
class TileBesideCeildiv:
    @func
    def staged(z: Tensor[(128, 8), "f32"]):
        out = z[0:64, 0:8] + 0.0
        for t in tf.tile(64, 16):
            out = tf.insert_slice(out, z[t, 0:8] + 1.0, (t, 0))
            halves = tf.slice(z, (t, ceildiv(7, 2)), sizes=(8, 4), strides=(1, 1))
            out = tf.insert_slice(out, halves, (t, 0))
        return out


@module(entry="rows", target=cpu.Target())
class CeildivSumDivisor:
    @func
    def rows(x: Tensor[(8, 8), "f32"]):
        return x[ceildiv(7, 1 + 1) : 8, :]


@module(entry="rows", target=cpu.Target())
class SpelledCeildiv:
    @func
    def rows(x: Tensor[(8, 8), "f32"]):
        return x[(7 + (1 + 1) - 1) // (1 + 1) : 8, :]
