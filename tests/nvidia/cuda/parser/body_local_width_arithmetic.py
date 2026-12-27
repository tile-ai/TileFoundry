"""Integer arithmetic in a body names a sharded width before the layout is built."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="f",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 128),),
)
class Model:
    @func
    def f(
        x: Tensor[(1, 16, 8192), "f32"],
    ):
        with Mesh(("cta",), layout=(128,), names=("unit",)) as mesh:
            width = 4096 + 4096
            return tf.reshard(
                x,
                (1, 16, width @ mesh.unit),
                "smem",
            )

# RUN: roundtrip %s:Model | filecheck %s
# CHECK: @module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 128),))
# CHECK: class Model:
# CHECK: cta = Mesh(("cta",), layout=(128,), names=("unit",))
# CHECK: @func
# CHECK: def f(
# CHECK: x: Tensor[(1, 16, 8192), "f32"]
# CHECK: ) -> Tensor[(1, 16, 8192), "f32", (1, 16, 128 @ cta.unit, 64), "smem"]:
# CHECK: with cta:
# CHECK: v0 = tf.reshard(x, layout=(1, 16, 128 @ cta.unit, 64), storage="smem")
# CHECK: return v0
