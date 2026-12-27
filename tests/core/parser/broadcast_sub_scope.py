"""All-Broadcast layouts on part of the mesh scope, and one on all of it.

Sugar lays a layout on the whole scope and keeps it so, and the bare shape over every unit
reads as its plain layout. So the two layouts on ``cta`` and ``thread`` inside the ``warp``
mesh print in full, with default strides or not, and the one on every mesh prints as sugar.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(
    entry="run",
    target=cpu.Target(),
    topologies=(Topology("warp", 1), Topology("cta", 1), Topology("thread", 32)),
)
class BroadcastSubScope:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        with Mesh(("warp",), layout=(1,), names=("w",)):
            with Mesh(("cta",), layout=(1,), names=("block",)):
                with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                    y = tf.reshard(
                        x,
                        ShardLayout(
                            layout=Layout((4, 8), (8, 1)),
                            attrs=(B(), B()),
                            mesh=Mesh(
                                (Topology("cta", 1), Topology("thread", 32)),
                                layout=(1, 32),
                                names=("block", "thread"),
                            ),
                        ),
                        "gmem",
                    )
                    z = tf.reshard(
                        y,
                        ShardLayout(
                            layout=Layout((4, 8), (1, 4)),
                            attrs=(B(), B()),
                            mesh=Mesh(
                                (Topology("cta", 1), Topology("thread", 32)),
                                layout=(1, 32),
                                names=("block", "thread"),
                            ),
                        ),
                        "gmem",
                    )
                    return tf.reshard(z, ((4, 8), (1, 4)) @ t, "gmem")

# RUN: roundtrip %s:BroadcastSubScope | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("warp", 1), Topology("cta", 1), Topology("thread", 32),))
# CHECK: class BroadcastSubScope:
# CHECK: @func
# CHECK: def run(
# CHECK: x: Tensor[(4, 8), "f32"]
# CHECK: ) -> Tensor[(4, 8), "f32", ((4, 8), (1, 4))]:
# CHECK: with Mesh(("warp",), layout=(1,), names=("w",)) as warp:
# CHECK: with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# CHECK: with Mesh(("thread",), layout=(32,), names=("thread",)) as thread:
# CHECK: y = tf.reshard(x, layout=ShardLayout(
# CHECK: layout=Layout((4, 8), (8, 1)),
# CHECK: attrs=(B(),),
# CHECK: mesh=thread,
# CHECK: ), storage="gmem")
# CHECK: z = tf.reshard(y, layout=ShardLayout(
# CHECK: layout=Layout((4, 8), (1, 4)),
# CHECK: attrs=(B(),),
# CHECK: mesh=thread,
# CHECK: ), storage="gmem")
# CHECK: v2 = tf.reshard(z, layout=((4, 8), (1, 4)) @ thread, storage="gmem")
# CHECK: return v2
