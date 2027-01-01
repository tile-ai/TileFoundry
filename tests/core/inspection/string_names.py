# RUN: roundtrip %s:QuoteTopology
# RUN: roundtrip %s:BackslashTopology
# RUN: roundtrip %s:AstralAxis
# RUN: roundtrip %s:AstralTopology
# RUN: roundtrip %s:QuoteReductionParameter
# RUN: roundtrip %s:QuoteReductionWhere

"""Names and reductions with a quote, a backslash or a character outside the basic plane."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="f", target=cpu.Target(), topologies=(Topology('q"t', 2),))
class QuoteTopology:
    mesh = Mesh(('q"t',), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        return tf.exp(x)


@module(entry="f", target=cpu.Target(), topologies=(Topology("q\\t", 2),))
class BackslashTopology:
    mesh = Mesh(("q\\t",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        return tf.exp(x)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class AstralAxis:
    @func
    def f(x: Tensor[(16,), "f32"]):
        with Mesh(("cta",), layout=(8,), names=("\U0001d538",)):
            return tf.add(x, x)


@module(entry="f", target=cpu.Target(), topologies=(Topology("\U0001d538", 8),))
class AstralTopology:
    @func
    def f(x: Tensor[(16,), "f32"]):
        with Mesh(("\U0001d538",), layout=(8,), names=("t",)):
            return tf.add(x, x)


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class QuoteReductionParameter:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8, 4), "f32", ShardLayout(Layout((8, 4), (4, 1)), (P('a"b'),), mesh), "gmem"]):
        return x


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class QuoteReductionWhere:
    @func
    def f(x: Tensor[(8, 4), "f32"]):
        y: where(layout=(8, 4) @ {"gpu" @ P('a"b')}) = tf.exp(x)
        return y
