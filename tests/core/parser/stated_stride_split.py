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
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
# CHECK: class StatedStrideSplit:
# CHECK: thread = Mesh(("thread",), layout=(4, 8), names=("y", "t"))
# CHECK: @func
# CHECK: def run(
# CHECK: x: Tensor[(64,), "f32", (4 @ thread.y, 8 @ thread.t, 2)]
# CHECK: ) -> Tensor[(64,), "f32", (4 @ thread.y, 8 @ thread.t, 2)]:
# CHECK: with thread:
# CHECK: return x
