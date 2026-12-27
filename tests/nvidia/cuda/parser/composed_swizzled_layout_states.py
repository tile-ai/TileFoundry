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
# CHECK: ((8, 16) + 4 | Swizzle(2, 4, 3)) @ {{.*}}.lane @ P("sum")}
# CHECK: layout=(8, 16) + 4 | Swizzle(2, 4, 3), storage="smem"
