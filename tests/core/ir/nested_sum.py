# RUN: evaluate %s:NestedSum %s:Reference --dim m=4 --dim k=5 --rtol 1e-5 --atol 0.0001

"""Loops over ``range`` with a start and step, nested, and bounded by dim expressions."""
from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu

_M = DimVar('m', 1, 63)
_K = DimVar('k', 1, 63)
_SUM = expr.ReduceKind.SUM
_NSPLIT = 2

@module(entry='nested_sum', target=cpu.Target())
class NestedSum:

    @func
    def nested_sum(x: Tensor[(_M, _K), 'f32']) -> Tensor[(), 'f32']:
        total = tf.reduce(x, axes=(0, 1), keepdim=False, kind=_SUM)
        total = tf.full_like(total, value=0.0)
        for r in range(_M):
            selected_row = tf.index_select(x, tf.reshape(r, new_shape=(1,)), dim=0)
            row = tf.reshape(selected_row, new_shape=(_K,))
            for c in range(_K):
                selected = tf.index_select(row, tf.reshape(c, new_shape=(1,)), dim=0)
                total = total + tf.reshape(selected, new_shape=())
        return total

@module(entry='nested_sum', target=cpu.Target())
class Reference:

    @func
    def nested_sum(x: Tensor[(_M, _K), 'f32']) -> Tensor[(), 'f32']:
        return tf.reduce(x, axes=(0, 1), keepdim=False, kind=_SUM)
