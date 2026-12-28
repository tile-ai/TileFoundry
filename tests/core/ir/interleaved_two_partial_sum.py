# RUN: evaluate %s:InterleavedTwoPartialSum %s:Reference --dim m=6 --rtol 1e-5 --atol 0.0001

"""Loops over ``range`` with a start and step, nested, and bounded by dim expressions."""
from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu

_M = DimVar('m', 1, 63)
_K = DimVar('k', 1, 63)
_SUM = expr.ReduceKind.SUM
_NSPLIT = 2

@module(entry='interleaved_two_partial_sum', target=cpu.Target())
class InterleavedTwoPartialSum:

    @func
    def interleaved_two_partial_sum(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        g = tf.reduce(x, axes=(0,), keepdim=False, kind=_SUM)
        g = tf.full_like(g, value=0.0)
        for p in range(_NSPLIT):
            pacc = tf.reduce(x, axes=(0,), keepdim=False, kind=_SUM)
            pacc = tf.full_like(pacc, value=0.0)
            for i in range(_M // _NSPLIT):
                idx = p + i * _NSPLIT
                selected = tf.index_select(x, tf.reshape(idx, new_shape=(1,)), dim=0)
                pacc = pacc + tf.reshape(selected, new_shape=())
            g = g + pacc
        return g

@module(entry='interleaved_two_partial_sum', target=cpu.Target())
class Reference:

    @func
    def interleaved_two_partial_sum(x: Tensor[(_M,), 'f32']) -> Tensor[(), 'f32']:
        return tf.reduce(x, axes=(0,), keepdim=False, kind=_SUM)
