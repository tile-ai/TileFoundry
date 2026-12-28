# RUN: evaluate %s:RangeStartStep %s:Reference --dim m=7 --rtol 1e-5 --atol 1e-08

"""Loops over ``range`` with a start and step, nested, and bounded by dim expressions."""
from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu

_M = DimVar('m', 1, 63)
_K = DimVar('k', 1, 63)
_SUM = expr.ReduceKind.SUM
_NSPLIT = 2

@module(entry='range_start_step', target=cpu.Target())
class RangeStartStep:

    @func
    def range_start_step(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        acc = tf.reduce(x, axes=(0,), keepdim=False, kind=_SUM)
        acc = tf.full_like(acc, value=0.0)
        for i in range(1, _M, 2):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc

@module(entry='range_start_step', target=cpu.Target())
class Reference:

    @func
    def range_start_step(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        return tf.reduce(x[1:_M:2], axes=(0,), keepdim=False, kind=_SUM)
