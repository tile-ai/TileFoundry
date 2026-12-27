# RUN: roundtrip %s:Positional | filecheck %s --match-full-lines
# RUN: roundtrip %s:Keyword | filecheck %s --match-full-lines

# CHECK:         b = tf.reshard(a, layout=ShardLayout(
# CHECK-NEXT:             layout=Layout((1, 1536), (0, 1)),
# CHECK-NEXT:             attrs=(),
# CHECK-NEXT:             mesh=Mesh((Topology("cta", 128),), layout=(128,)),
# CHECK-NEXT:         ))

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 128),))
class Positional:
    @func
    def f(a: Tensor[(1, 1536), "f32"]) -> Tensor[(1, 1536), "f32"]:
        sl = ShardLayout(
            layout=Layout((1, 1536), (1536, 1)),
            attrs=(),
            mesh=Mesh((Topology("cta", 128),), Layout((128,), (1,))),
        )
        b = tf.reshard(a, sl)
        return b


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 128),))
class Keyword:
    @func
    def f(a: Tensor[(1, 1536), "f32"]) -> Tensor[(1, 1536), "f32"]:
        sl = ShardLayout(
            layout=Layout((1, 1536), (1536, 1)),
            attrs=(),
            mesh=Mesh((Topology("cta", 128),), Layout((128,), (1,))),
        )
        b = tf.reshard(a, layout=sl)
        return b
