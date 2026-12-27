from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8),),
)
class UndeclaredMesh:
    mesh = Mesh(("cta",), (8,), names=("b",))

    @func
    def root(x: Tensor[(8 @ nope, 8), "f32"]):
        with mesh:
            return tf.add(x, x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: 'nope' is not a lexical Mesh binding; declare the Mesh in the @module class body (role 'mesh_axis') at {{.*}}/parser_boundary_undeclared_mesh.py:[[# @LINE - 5]]:29
