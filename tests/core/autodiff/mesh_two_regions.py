# RUN: gradients %s:MeshTwoRegions --wrt x,w
# RUN: tilefoundry autodiff %s:MeshTwoRegions %t.case32.py --wrt x,w
# RUN: roundtrip %t.case32.py:MeshTwoRegionsForward
# RUN: roundtrip %t.case32.py:MeshTwoRegionsBackward
# RUN: as_script %t.case32.py:MeshTwoRegionsForward %t.case32.py:MeshTwoRegionsBackward > %t.printed
# RUN: diff %t.case32.py %t.printed

"""Two Mesh regions that both read x and w: their gradients are added inside the mesh."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M, K, N = 8, 4, 6


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class MeshTwoRegions:
    mesh = Mesh(("gpu",), (2,), names=("data",))

    @func
    def forward(x: Tensor[(M @ mesh.data, K), "f32", "gmem"], w: Tensor[(K, N), "f32", (K, N), "gmem"]):
        with mesh:
            with Mesh(("gpu",), layout=(2,), names=("data",)) as _a:
                h = tf.matmul(x, w)
            with Mesh(("gpu",), layout=(2,), names=("data",)) as _b:
                return h * tf.exp(h) + tf.matmul(x, w)
