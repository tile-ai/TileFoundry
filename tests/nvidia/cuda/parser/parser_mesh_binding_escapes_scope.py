from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="escaped_mesh",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2),),
)
class EscapedMesh:
    @func
    def escaped_mesh(x: Tensor[(2,), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("tile",)) as mesh:
            value = tf.relu(x)
        return tf.reshard(value, (2 @ mesh.tile,), "gmem")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: 'mesh' is not a lexical Mesh binding; declare the Mesh in the @module class body (role 'mesh_axis') at {{.*}}/parser_mesh_binding_escapes_scope.py:[[# @LINE - 3]]:39
