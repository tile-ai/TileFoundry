"""Composed, swizzled layout states on a parameter and on a reshard."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"))
class Model:
    mesh = Mesh((Topology("thread", 8),), layout=(8,), names=("lane",))

    @func
    def f(
        x: Tensor[
            (8, 16), "f32",
            ((8, 16) + 4 | Swizzle(2, 4, 3)) @ {mesh.lane @ P("sum")},
            "rmem",
        ],
    ):
        with mesh:
            return tf.reshard(
                x, ((8, 16) + 4 | Swizzle(2, 4, 3)), "smem"
            )

# RUN: roundtrip %s:Model | filecheck %s
# CHECK: @module(entry="f", target=cuda.Target("nvidia.h200_sxm"))
# CHECK: class Model:
# CHECK: thread = Mesh((Topology("thread", 8),), layout=(8,), names=("lane",))
# CHECK: @func
# CHECK: def f(
# CHECK: x: Tensor[(8, 16), "f32", ((8, 16) + 4 | Swizzle(2, 4, 3)) @ {thread.lane @ P("sum")}, "rmem"]
# CHECK: ) -> Tensor[(8, 16), "f32", (8, 16) + 4 | Swizzle(2, 4, 3), "smem"]:
# CHECK: with thread:
# CHECK: v0 = tf.reshard(x, layout=(8, 16) + 4 | Swizzle(2, 4, 3), storage="smem")
# CHECK: return v0
