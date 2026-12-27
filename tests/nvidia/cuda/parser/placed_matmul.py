"""Placement ``@`` and matmul ``@`` in one function."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="placed_matmul",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2),),
)
class PlacedMatMul:
    @func
    def placed_matmul(x: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]):
        with Mesh(("cta",), (2,), ("tile",)) as mesh:
            x_local = tf.reshard(x, (2 @ mesh.tile, 4), "gmem")
            b_local = tf.reshard(b, (4, 3), "gmem")
            return x_local @ b_local

# RUN: roundtrip %s:PlacedMatMul | filecheck %s
# CHECK: @module(entry="placed_matmul", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2),))
# CHECK: class PlacedMatMul:
# CHECK: cta = Mesh(("cta",), layout=(2,), names=("tile",))
# CHECK: @func
# CHECK: def placed_matmul(
# CHECK: x: Tensor[(2, 4), "bf16"],
# CHECK: b: Tensor[(4, 3), "bf16"]
# CHECK: ) -> Tensor[(2, 3), "bf16", (2 @ cta.tile, 3)]:
# CHECK: with cta:
# CHECK: x_local = tf.reshard(x, layout=(2 @ cta.tile, 4), storage="gmem")
# CHECK: b_local = tf.reshard(b, layout=(4, 3), storage="gmem")
# CHECK: v2 = tf.matmul(x_local, b_local)
# CHECK: return v2
