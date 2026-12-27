"""All-Broadcast layouts with stated strides on a mesh scope that covers every unit.

``((4, 8), (1, 4)) @ t`` is kept as the ``ShardLayout`` it writes, as ``Layout(...) @ t`` is;
only the bare shape ``(4, 8) @ t`` reads as its plain layout. So ``((4, 8), (8, 1)) @ t``,
whose strides are the default ones, prints with them. Sugar lays a layout on both meshes, so
one on ``t`` alone prints in full.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class StatedStrideBroadcast:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                y = tf.reshard(x, ((4, 8), (1, 4)) @ t, "gmem")
                z = tf.reshard(y, ((4, 8), (8, 1)) @ t, "gmem")
                return tf.reshard(
                    z, ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(B(),), mesh=t), "gmem"
                )

# RUN: roundtrip %s:StatedStrideBroadcast | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32),))
# CHECK: class StatedStrideBroadcast:
# CHECK: @func
# CHECK: def run(
# CHECK: x: Tensor[(4, 8), "f32"]
# CHECK: ) -> Tensor[(4, 8), "f32"]:
# CHECK: with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# CHECK: with Mesh(("thread",), layout=(32,), names=("thread",)) as thread:
# CHECK: y = tf.reshard(x, layout=((4, 8), (1, 4)) @ thread, storage="gmem")
# CHECK: z = tf.reshard(y, layout=((4, 8), (8, 1)) @ thread, storage="gmem")
# CHECK: v2 = tf.reshard(z, layout=ShardLayout(
# CHECK: layout=Layout((4, 8), (8, 1)),
# CHECK: attrs=(B(),),
# CHECK: mesh=thread,
# CHECK: ), storage="gmem")
# CHECK: return v2
