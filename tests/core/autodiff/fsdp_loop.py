# RUN: gradients %s:FsdpLayers --wrt x,up,down --rtol 0.0001 --atol 1e-05 --details | filecheck %s --check-prefix=CASE13 --match-full-lines
# RUN: tilefoundry autodiff %s:FsdpLayers %t.case13.py --wrt x,up,down
# RUN: roundtrip %t.case13.py:FsdpLayersForward
# RUN: roundtrip %t.case13.py:FsdpLayersBackward
# RUN: as_script %t.case13.py:FsdpLayersForward %t.case13.py:FsdpLayersBackward > %t.printed
# RUN: diff %t.case13.py %t.printed

# CASE13: saved keys = ["down", "h", "layer.saved[1]", "layer.saved[4]", "up", "v5"]
"""FSDP over three layers in a loop: each layer's slice of the split stacked weights is gathered."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

L, T, C, F = 3, 8, 4, 6


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class FsdpLayers:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def layer(h: Tensor[(T @ mesh.shard, C), "f32", "gmem"], w1: Tensor[(F, C), "f32", (F, C), "gmem"],
              w2: Tensor[(C, F), "f32", (C, F), "gmem"]):
        with mesh:
            return h + tf.matmul(tf.silu(tf.matmul(h, w1, b_layout="NK")), w2, b_layout="NK")

    @func
    def forward(x: Tensor[(T @ mesh.shard, C), "f32", "gmem"], up: Tensor[(L, F @ mesh.shard, C), "f32", "gmem"],
                down: Tensor[(L, C, F @ mesh.shard), "f32", "gmem"]):
        with mesh:
            h = x
            for t in range(L):
                index = tf.reshape(t, new_shape=(1,))
                w1 = tf.reshard(tf.reshape(tf.index_select(up, index, dim=0), new_shape=(F, C)),
                                layout=(F, C), storage="gmem")
                w2 = tf.reshard(tf.reshape(tf.index_select(down, index, dim=0), new_shape=(C, F)),
                                layout=(C, F), storage="gmem")
                h = layer(h, w1, w2)
            return h * h
