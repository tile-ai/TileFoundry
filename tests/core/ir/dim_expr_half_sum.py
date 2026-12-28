# RUN: evaluate %s:DimExprHalfSum %s:Reference --dim m=8 --rtol 1e-5 --atol 1e-08

"""Loops over ``range`` with a start and step, nested, and bounded by dim expressions."""
from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu

_M = DimVar('m', 1, 63)
_K = DimVar('k', 1, 63)
_SUM = expr.ReduceKind.SUM
_NSPLIT = 2

@module(entry='dim_expr_half_sum', target=cpu.Target())
class DimExprHalfSum:

    @func
    def dim_expr_half_sum(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        acc = tf.reduce(x, axes=(0,), keepdim=False, kind=_SUM)
        acc = tf.full_like(acc, value=0.0)
        for i in range(_M // 2):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc

@module(entry='dim_expr_half_sum', target=cpu.Target())
class Reference:

    @func
    def dim_expr_half_sum(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        return tf.reduce(x[:_M // 2], axes=(0,), keepdim=False, kind=_SUM)
