from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_EXTERNAL_PLACEMENT_MESH = Mesh(("cta",), (2,), names=("tile",))


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2),),
)
class ExternalMeshPlacement:
    @func
    def run(x: Tensor[(2 @ _EXTERNAL_PLACEMENT_MESH.tile,), "f32"]):
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: '_EXTERNAL_PLACEMENT_MESH' is not a lexical Mesh binding; declare the Mesh in the @module class body (role 'mesh_axis') at {{.*}}/parser_placement_external_mesh.py:[[# @LINE - 4]]:28
