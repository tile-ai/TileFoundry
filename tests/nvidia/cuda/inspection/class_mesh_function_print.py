# RUN: tilefoundry analyze %s:ClassMeshHidden %t.json --memory --json
# RUN: json_facts %t.json --key /source | filecheck %s

# CHECK: class ClassMeshHidden:
# CHECK-NEXT: cta_2 = Mesh(("cta",), layout=(4,), names=("tile",))
# CHECK: with cta_2:
# CHECK-NEXT: cta = tf.exp(x)
# CHECK-NEXT: y: where(mesh=cta_2) = tf.exp(x)

"""The analysis report prints a function in its module, naming a class mesh apart from a value."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 4),))
class ClassMeshHidden:
    mesh = Mesh(("cta",), (4,), names=("tile",))

    @func
    def f(x: Tensor[(8 @ mesh.tile, 4), "f32", "gmem"]):
        with mesh:
            cta = tf.exp(x)
            y: where(mesh=mesh) = tf.exp(x)
            return tf.add(cta, y)
