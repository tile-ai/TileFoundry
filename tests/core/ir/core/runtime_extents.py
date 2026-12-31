# RUN: tilefoundry analyze %s:TimesOne | filecheck %s
# RUN: tilefoundry analyze %s:PlusZero | filecheck %s
# RUN: roundtrip %s:CanonicalSymbolic | filecheck %s --check-prefix=SYMBOLIC

# CHECK: window = {{.*}}  # Tensor[(2, rows), "f32", ((2, rows), (rows, 1))]{{$}}
# CHECK: swapped = {{.*}}  # Tensor[(rows, 2), "f32"]{{$}}
# CHECK: written = {{.*}}  # Tensor[(2, 64), "f32"]{{$}}
# CHECK: updated = {{.*}}  # Tensor[(2, rows), "f32", ((2, rows), (rows, 1))]{{$}}

# SYMBOLIC: x: Tensor[(S_canonical, 128), "f32"]

"""Normalize runtime and symbolic tensor extents."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_S = DimVar("S_canonical", 1, 8192)


@module(entry="run", target=cpu.Target())
class TimesOne:
    @func
    def run(
        rows: Tensor[(), "i64", "umat"],
        dst: Tensor[(2, 64), "f32"],
        part: Tensor[(2, 4), "f32"],
    ):
        window = tf.zeros(Tensor[(2, 1 * rows), "f32"])
        swapped = tf.transpose(window, perm=(1, 0))
        written = tf.insert_slice(dst, window, (0, 0))
        updated = tf.insert_slice(window, part, (0, 0))
        return swapped, written, updated


@module(entry="run", target=cpu.Target())
class PlusZero:
    @func
    def run(
        rows: Tensor[(), "i64", "umat"],
        dst: Tensor[(2, 64), "f32"],
        part: Tensor[(2, 4), "f32"],
    ):
        window = tf.zeros(Tensor[(2, rows + 0), "f32"])
        swapped = tf.transpose(window, perm=(1, 0))
        written = tf.insert_slice(dst, window, (0, 0))
        updated = tf.insert_slice(window, part, (0, 0))
        return swapped, written, updated


@module(entry="run", target=cpu.Target())
class CanonicalSymbolic:
    @func
    def run(x: Tensor[((((_S + 0) - 0) + 0) // 1, 128), "f32"]):
        return tf.neg(x)
