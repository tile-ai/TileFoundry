# RUN: gradients %s:MeshDataParallel --wrt x,w --details | filecheck %s --check-prefix=CASE30 --match-full-lines
# RUN: tilefoundry autodiff %s:MeshDataParallel %t.case30.py --wrt x,w
# RUN: roundtrip %t.case30.py:MeshDataParallelForward
# RUN: roundtrip %t.case30.py:MeshDataParallelBackward
# RUN: as_script %t.case30.py:MeshDataParallelForward %t.case30.py:MeshDataParallelBackward > %t.printed
# RUN: diff %t.case30.py %t.printed

# CASE30: reshards[{{[0-9]+}}] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
"""Data parallel with one Mesh region around the whole body: the backward opens the same mesh."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M, K, N = 8, 4, 6


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class MeshDataParallel:
    mesh = Mesh(("gpu",), (2,), names=("data",))

    @func
    def forward(x: Tensor[(M @ mesh.data, K), "f32", "gmem"], w: Tensor[(K, N), "f32", (K, N), "gmem"]):
        with mesh:
            h = tf.matmul(x, w)
            return h * h
