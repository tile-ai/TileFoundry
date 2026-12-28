"""An all-Broadcast layout on the mesh of a slice binding that starts at unit 0.

The sugar ``(16, 32) @ s`` would read back on the scope's thread topology rather than on
the slice, so the layout is printed in full.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class SliceBroadcast:
    @func
    def run(x: Tensor[(16, 32), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with t[0:16] as s:
                    return tf.reshard(
                        x, ShardLayout(layout=Layout((16, 32), (32, 1)), attrs=(B(),), mesh=s), "gmem"
                    )

# RUN: roundtrip %s:SliceBroadcast | filecheck %s
# CHECK: layout=Layout((16, 32), (32, 1))


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class OutsideScope:
    @func
    def run(x: Tensor[(32,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with t[0:16] as s:
                    return tf.reshard(
                        x, ShardLayout(layout=Layout((32,), (2,)), attrs=(B(),), mesh=t), "gmem"
                    )

# RUN: roundtrip %s:OutsideScope | filecheck %s --check-prefix=OUTSIDE
# OUTSIDE: layout=Layout((32,), (2,))
