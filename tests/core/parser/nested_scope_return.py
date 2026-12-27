"""A return inside nested mesh scopes, after the inner scope rebinds a parameter."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class Rebound:
    mesh = Mesh(("gpu",), (4,), names=("d",))

    @func
    def forward(h: Tensor[(4 @ mesh.d,), "f32", "gmem"]):
        with mesh:
            with Mesh(mesh, layout=(4,), names=("e",)) as _inner:
                h = h * 5.0
                return h * 3.0


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class Looped:
    mesh = Mesh(("gpu",), (4,), names=("d",))

    @func
    def forward(h: Tensor[(4 @ mesh.d,), "f32", "gmem"]):
        with mesh:
            with Mesh(mesh, layout=(4,), names=("e",)) as _inner:
                for _ in range(2):
                    h = h + 1.0
                return h * 3.0

# RUN: roundtrip %s:Rebound | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 4),))
# CHECK0: class Rebound:
# CHECK0: gpu = Mesh(("gpu",), layout=(4,), names=("d",))
# CHECK0: @func
# CHECK0: def forward(
# CHECK0: h: Tensor[(4,), "f32", (4 @ gpu.d,)]
# CHECK0: ) -> Tensor[(4,), "f32", (4 @ gpu.d,)]:
# CHECK0: with gpu:
# CHECK0: with Mesh(("gpu",), layout=(4,), names=("e",)) as gpu_2:
# CHECK0: v0 = 5.0
# CHECK0: h_4 = tf.mul(h, v0)
# CHECK0: v2 = 3.0
# CHECK0: v3 = tf.mul(h_4, v2)
# CHECK0: return v3
# RUN: roundtrip %s:Looped | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 4),))
# CHECK1: class Looped:
# CHECK1: gpu = Mesh(("gpu",), layout=(4,), names=("d",))
# CHECK1: @func
# CHECK1: def forward(
# CHECK1: h: Tensor[(4,), "f32", (4 @ gpu.d,)]
# CHECK1: ) -> Tensor[(4,), "f32", (4 @ gpu.d,)]:
# CHECK1: with gpu:
# CHECK1: with Mesh(("gpu",), layout=(4,), names=("e",)) as gpu_2:
# CHECK1: for _ in range(2):
# CHECK1: v0 = 1.0
# CHECK1: h_4 = tf.add(h, v0)
# CHECK1: h = h_4
# CHECK1: v3 = 3.0
# CHECK1: v4 = tf.mul(h, v3)
# CHECK1: return v4
