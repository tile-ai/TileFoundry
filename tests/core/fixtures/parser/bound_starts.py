"""Window starts bound to a name, read by more than the one window that writes them out.

``k = ceildiv(7, 2)`` starts a window and is also returned, moved by one in a start, or read by a
second window; ``j`` is read by ``k = ceildiv(j, 2)`` and returned. Each keeps its binding, and
what reads it reads that name. ``k = ceildiv(7, 1 + 1)`` keeps its binding and writes its divisor
in it. ``c = ceildiv(7, 2)`` beside a tile variable is read by its window only, so ``tf.slice``
writes it out.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="hir", target=cpu.Target())
class SliceAndReturn:
    @func
    def hir(x: Tensor[(8, 16), "f32"]):
        k = ceildiv(7, 2)
        return tf.slice(x, (k, 0), sizes=(4, 16), strides=(1, 1)), k


@module(entry="hir", target=cpu.Target())
class NestedAndReturn:
    @func
    def hir(x: Tensor[(8, 16), "f32"]):
        k = ceildiv(7, 2)
        return x[k + 1 : 8, :], k


@module(entry="hir", target=cpu.Target())
class TwoWindows:
    @func
    def hir(x: Tensor[(8, 16), "f32"]):
        k = ceildiv(7, 2)
        return x[k:8, :] + x[k:8, :]


@module(entry="hir", target=cpu.Target())
class ReadByBound:
    @func
    def hir(x: Tensor[(8, 16), "f32"]):
        j = ceildiv(7, 2)
        k = ceildiv(j, 2)
        return x[k:8, :], j, k


@module(entry="hir", target=cpu.Target())
class ArithmeticDivisor:
    @func
    def hir(x: Tensor[(8, 16), "f32"]):
        k = ceildiv(7, 1 + 1)
        return x[k:8, :], k


@module(entry="hir", target=cpu.Target())
class TileBesideCeildiv:
    @func
    def hir(z: Tensor[(128, 8), "f32"]):
        out = z[0:64, 0:4] + 0.0
        for t in tf.tile(64, 16):
            out = tf.insert_slice(out, z[t, 0:4] + 1.0, (t, 0))
            c = ceildiv(7, 2)
            halves = tf.slice(z, (t, c), sizes=(8, 4), strides=(1, 1))
            out = tf.insert_slice(out, halves + 1.0, (t, 0))
        return out
