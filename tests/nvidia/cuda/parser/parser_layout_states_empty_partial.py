from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(target=cuda.Target("nvidia.h200_sxm"))
class Model:
    mesh = Mesh((Topology("thread", 8),), layout=(8,), names=("lane",))

    @func
    def f(x: Tensor[(8, 16), "f32", (8, 16) @ {mesh.lane @ P("")}, "rmem"]):
        with mesh:
            return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: layout states must be {mesh_axis @ P("reduction") | mesh_axis @ V(), ...} (role 'layout') at {{.*}}/parser_layout_states_empty_partial.py:[[# @LINE - 5]]:47
