"""A stated stride on an axis that two mesh axes split.

``(64 @ m.y @ m.t,)`` over a 4 by 8 mesh factors into 4, 8 and 2, and its stride 1
spreads row-major over them as 16, 2 and 1, so every element keeps its address.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class StatedStrideSplit:
    m = Mesh(("thread",), (4, 8), names=("y", "t"))

    @func
    def run(x: Tensor[(64,), "f32", ((64 @ m.y @ m.t,), (1,))]):
        with m:
            return x

# RUN: roundtrip %s:StatedStrideSplit | filecheck %s
# CHECK: (4 @ {{.*}}.y, 8 @ {{.*}}.t, 2)


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class Unfactored:
    m = Mesh(("thread",), (4, 4), names=("y", "t"))

    @func
    def run(x: Tensor[(4,), "f32", ShardLayout(layout=Layout((4,), (1,)), attrs=(S(0), S(0)), mesh=m)]):
        with m:
            return x

# RUN: roundtrip %s:Unfactored | filecheck %s --check-prefix=UNFACTORED
# UNFACTORED: ShardLayout(
# UNFACTORED-NEXT: layout=Layout((4,), (1,)),
# UNFACTORED-NEXT: attrs=(S(0), S(0)),
