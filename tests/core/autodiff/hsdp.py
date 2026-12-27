# RUN: gradients %s:Hsdp --wrt x,w --details | filecheck %s --check-prefix=CASE15 --match-full-lines
# RUN: tilefoundry autodiff %s:Hsdp %t.case15.py --wrt x,w
# RUN: roundtrip %t.case15.py:HsdpForward
# RUN: roundtrip %t.case15.py:HsdpBackward
# RUN: as_script %t.case15.py:HsdpForward %t.case15.py:HsdpBackward > %t.printed
# RUN: diff %t.case15.py %t.printed

# CASE15: reshards[{{[0-9]+}}] = "(Partial(reduction='sum'), Partial(reduction='sum')) -> (Broadcast(), Split(axis=0))"
"""HSDP on a (replicate, shard) mesh: one Reshard reduces the weight gradient on both axes."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M, K, N = 8, 4, 6


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class Hsdp:
    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))

    @func
    def forward(x: Tensor[(M @ (mesh.replicate, mesh.shard), K), "f32", "gmem"],
                w: Tensor[(N @ mesh.shard, K), "f32", "gmem"]):
        with mesh:
            full = tf.reshard(w, layout=(N, K), storage="gmem")
            h = tf.matmul(x, full, b_layout="NK")
            return h * h
