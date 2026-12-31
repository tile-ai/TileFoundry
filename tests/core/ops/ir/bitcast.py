# RUN: roundtrip %s:CompactToFactored
# RUN: evaluate %s:CompactToFactored %s:Identity
# RUN: evaluate %s:FactoredToCompact %s:Identity

"""Refactoring modes preserves all logical elements."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_COMPACT = Layout((64,), (1,))
_FACTORED = Layout(((8, 8),), ((8, 1),))


@module(entry="run", target=cpu.Target())
class CompactToFactored:
    @func
    def run(x: Tensor[(64,), "f32", _COMPACT, "rmem"]):
        return tf.bitcast(x, _FACTORED)


@module(entry="run", target=cpu.Target())
class FactoredToCompact:
    @func
    def run(x: Tensor[(64,), "f32", _FACTORED, "rmem"]):
        return tf.bitcast(x, _COMPACT)


@module(entry="run", target=cpu.Target())
class Identity:
    @func
    def run(x: Tensor[(64,), "f32"]):
        return x
