# RUN: roundtrip %s:F | filecheck %s

# CHECK-DAG: layout=ComposedLayout(
# CHECK-DAG: outer=ShardLayout(

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='f', target=cpu.Target(), topologies=(Topology('cta', 4), Topology('thread', 2)))
class F:
    @func
    def f(a: Tensor[(8,), 'f32', ShardLayout(ComposedLayout(None, 1, ShardLayout(Layout((8,), (1,)), (S(0),), Mesh((Topology('thread', 2),), Layout((2,), (1,))))), (B(),), Mesh((Topology('cta', 4),), Layout((4,), (1,))))]) -> Tensor[(8,), 'f32', ShardLayout(ComposedLayout(None, 1, ShardLayout(Layout((8,), (1,)), (S(0),), Mesh((Topology('thread', 2),), Layout((2,), (1,))))), (B(),), Mesh((Topology('cta', 4),), Layout((4,), (1,))))]:
        return a
