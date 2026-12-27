# RUN: gradients %s:LoopSharded --wrt h0,w
# RUN: tilefoundry autodiff %s:LoopSharded %t.case25.py --wrt h0,w
# RUN: roundtrip %t.case25.py:LoopShardedForward
# RUN: roundtrip %t.case25.py:LoopShardedBackward
# RUN: as_script %t.case25.py:LoopShardedForward %t.case25.py:LoopShardedBackward > %t.printed
# RUN: diff %t.case25.py %t.printed

"""A recurrence over a batch split on two GPUs: each stack keeps the split, one axis further in."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class LoopSharded:
    mesh = Mesh(("gpu",), (2,), names=("data",))

    @func
    def forward(h0: Tensor[(4 @ mesh.data, 3), "f32", "gmem"], w: Tensor[(3, 3), "f32", (3, 3), "gmem"]):
        with mesh:
            h = h0
            for _ in range(3):
                h = tf.matmul(h * h, w)
            return h
