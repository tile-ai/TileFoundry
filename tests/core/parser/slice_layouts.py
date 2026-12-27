"""Each way a type names a mesh slice, and a scope opened on a slice without a name.

``@ mesh[FIRST]`` (its key a file constant) is Broadcast on the units of the first
``pp`` row; ``mesh[0].pp @ V()`` is Varying there; ``8 @ mesh[1].cp`` splits over the
second row, and a swizzled layout is parenthesized before ``@``. ``@ s0`` names a mesh
bound by ``with`` that has no parent; ``with mesh[1]:`` opens a slice unnamed.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

FIRST = 0


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class SliceLayouts:
    mesh = Mesh(("gpu",), (2, 2), names=("pp", "cp"))

    @func
    def run(
        a: Tensor[(4, 8), "f32", (4, 8) @ mesh[FIRST]],
        b: Tensor[(4, 8), "f32", (4, 8) @ {mesh[0].pp @ V()}],
        c: Tensor[(8, 16), "f32", (8 @ mesh[1].cp, 16)],
        d: Tensor[(8, 8), "f32", (Layout((8, 8), (8, 1)) | Swizzle(1, 2, 3)) @ mesh[1]],
    ):
        with mesh:
            with Mesh(mesh[0], layout=(2,), names=("s",)) as s0:
                h = tf.reshard(a + b, (4, 8) @ s0, "gmem")
            moved = tf.reshard(h, (4, 8) @ mesh[1], "gmem")
            with mesh[1]:
                return moved * 2.0

# RUN: roundtrip %s:SliceLayouts | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
# CHECK: class SliceLayouts:
# CHECK: gpu = Mesh(("gpu",), layout=(2, 2), names=("pp", "cp"))
# CHECK: @func
# CHECK: def run(
# CHECK: a: Tensor[(4, 8), "f32", (4, 8) @ gpu[:1]],
# CHECK: b: Tensor[(4, 8), "f32", (4, 8) @ {gpu[:1].pp @ V()}],
# CHECK: c: Tensor[(8, 16), "f32", (2 @ gpu[1:].cp, 4, 16)],
# CHECK: d: Tensor[(8, 8), "f32", ((8, 8) | Swizzle(1, 2, 3)) @ gpu[1:]]
# CHECK: ) -> Tensor[(4, 8), "f32", (4, 8) @ gpu[1:]]:
# CHECK: with gpu:
# CHECK: with Mesh(gpu[:1], layout=(2,), names=("s",)) as gpu_2:
# CHECK: v0 = tf.add(a, b)
# CHECK: h = tf.reshard(v0, layout=(4, 8) @ gpu_2, storage="gmem")
# CHECK: moved = tf.reshard(h, layout=(4, 8) @ gpu[1:], storage="gmem")
# CHECK: with gpu[1:] as gpu_3:
# CHECK: v4 = 2.0
# CHECK: v5 = tf.mul(moved, v4)
# CHECK: return v5
