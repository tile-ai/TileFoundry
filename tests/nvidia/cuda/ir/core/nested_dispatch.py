# RUN: roundtrip %s:_NestedDispatch
# RUN: tilefoundry analyze %s:_NestedDispatch --dim nested_n=64 | filecheck %s --check-prefix=SMALL
# RUN: tilefoundry analyze %s:_NestedDispatch --dim nested_n=512 | filecheck %s --check-prefix=LARGE

# SMALL: = mid(x)  # Tensor[(64,), "f32"]
# SMALL: = inner(x)  # Tensor[(64,), "f32"]
# SMALL: def inner(
# SMALL: [[PAIR:v[0-9]+]] = tf.add(x, x)  # Tensor[(64,), "f32"]
# SMALL-NEXT: return [[PAIR]]

# LARGE: = mid(x)  # Tensor[(512,), "f32"]
# LARGE: = inner(x)  # Tensor[(512,), "f32"]
# LARGE: def inner(
# LARGE: [[PAIR:v[0-9]+]] = tf.add(x, x)  # Tensor[(512,), "f32"]
# LARGE-NEXT: [[TRIPLE:v[0-9]+]] = tf.add([[PAIR]], x)  # Tensor[(512,), "f32"]
# LARGE-NEXT: return [[TRIPLE]]

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_N_MAX = 1023
_NESTED_N = DimVar("nested_n", 1, _N_MAX)
_DISPATCH_BOUND = 128


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class _NestedDispatch:
    """A dispatch variant whose body calls a second dispatch prototype."""

    @func
    def inner(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        pass

    @inner.specialize(pattern.Range("nested_n", 1, _DISPATCH_BOUND - 1))
    def inner_small(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        return tf.add(x, x)

    @inner.specialize(pattern.Range("nested_n", _DISPATCH_BOUND, _N_MAX))
    def inner_big(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        return tf.add(tf.add(x, x), x)

    @func
    def mid(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        pass

    @mid.specialize(pattern.Range("nested_n", 1, _DISPATCH_BOUND - 1))
    def mid_small(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        return inner(x)

    @mid.specialize(pattern.Range("nested_n", _DISPATCH_BOUND, _N_MAX))
    def mid_big(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        return inner(x)

    @func
    def run(x: Tensor[(_NESTED_N,), "f32"]) -> Tensor[(_NESTED_N,), "f32"]:
        return mid(x)
