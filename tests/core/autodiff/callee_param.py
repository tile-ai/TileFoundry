# RUN: gradients %s:GatheredLayer --wrt x,w --details | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry autodiff %s:GatheredLayer %t.case1.py --wrt x,w
# RUN: roundtrip %t.case1.py:GatheredLayerForward
# RUN: roundtrip %t.case1.py:GatheredLayerBackward
# RUN: as_script %t.case1.py:GatheredLayerForward %t.case1.py:GatheredLayerBackward > %t.printed
# RUN: diff %t.case1.py %t.printed
# RUN: gradients %s:GatheredLayer --wrt x,w --recompute GatheredLayer:w_full --details | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: tilefoundry autodiff %s:GatheredLayer %t.case2.py --wrt x,w --recompute GatheredLayer:w_full
# RUN: roundtrip %t.case2.py:GatheredLayerForward
# RUN: roundtrip %t.case2.py:GatheredLayerBackward
# RUN: as_script %t.case2.py:GatheredLayerForward %t.case2.py:GatheredLayerBackward > %t.printed
# RUN: diff %t.case2.py %t.printed
# RUN: gradients %s:ReshapedLayer --wrt x,w --recompute ReshapedLayer:w_full,ReshapingKernel:w_view --details | filecheck %s --check-prefix=CASE3 --match-full-lines
# RUN: tilefoundry autodiff %s:ReshapedLayer %t.case3.py --wrt x,w --recompute ReshapedLayer:w_full --recompute ReshapingKernel:w_view
# RUN: roundtrip %t.case3.py:ReshapedLayerForward
# RUN: roundtrip %t.case3.py:ReshapedLayerBackward
# RUN: as_script %t.case3.py:ReshapedLayerForward %t.case3.py:ReshapedLayerBackward > %t.printed
# RUN: diff %t.case3.py %t.printed

# CASE1: reshards length = 1
# CASE1: reshards[0] = "(Partial(reduction='sum'),) -> (Split(axis=0),)"
# CASE1: saved keys = ["kernel.saved[1]", "w_full", "x"]

# CASE2: reshards length = 2
# CASE2: reshards[0] = "(Partial(reduction='sum'),) -> (Split(axis=0),)"
# CASE2: reshards[1] = "(Split(axis=0),) -> (Broadcast(),)"
# CASE2: saved keys = ["kernel.saved[1]", "w", "x"]

# CASE3: reshards length = 2
# CASE3: reshards[0] = "(Partial(reduction='sum'),) -> (Split(axis=0),)"
# CASE3: reshards[1] = "(Split(axis=0),) -> (Broadcast(),)"
# CASE3: saved keys = ["kernel.saved[1]", "w", "x"]
"""A layer gathers its split weight and passes the whole weight to a child Module.

The child's backward reads the weight it was given. The layer made that weight,
so the layer decides whether the forward keeps it or the backward gathers again.
The child returns the weight's gradient as the sum of the units' parts; the
layer's Reshard reduces it to the shards.
A child that reshapes the weight first saves the reshape, which a selector names
on its own.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

T, C = 8, 4


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class Kernel:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(x: Tensor[(T @ mesh.shard, C), "f32", "gmem"], w: Tensor[(C, C), "f32", "gmem"]):
        with mesh:
            return tf.exp(tf.matmul(x, w))


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class GatheredLayer:
    mesh = Mesh(("gpu",), (2,), names=("shard",))
    kernel = Kernel

    @func
    def forward(x: Tensor[(T @ mesh.shard, C), "f32", "gmem"], w: Tensor[(C @ mesh.shard, C), "f32", "gmem"]):
        with mesh:
            w_full = tf.reshard(w, layout=(C, C), storage="gmem")
            return kernel(x, w_full)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ReshapingKernel:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(x: Tensor[(T @ mesh.shard, C), "f32", "gmem"], w: Tensor[(C * C,), "f32", "gmem"]):
        with mesh:
            w_view = tf.reshape(w, new_shape=(C, C))
            return tf.exp(tf.matmul(x, w_view))


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ReshapedLayer:
    mesh = Mesh(("gpu",), (2,), names=("shard",))
    kernel = ReshapingKernel

    @func
    def forward(x: Tensor[(T @ mesh.shard, C), "f32", "gmem"], w: Tensor[((C * C) @ mesh.shard,), "f32", "gmem"]):
        with mesh:
            w_full = tf.reshard(w, layout=(C * C,), storage="gmem")
            return kernel(x, w_full)
