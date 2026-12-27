"""A call to a sibling function after a mesh scope, outside every scope it opens."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="call_after_mesh", target=cpu.Target(), topologies=(Topology("cta", 1),))
class CallAfterMesh:
    @func
    def mesh_scope_helper(x: Tensor[(4, 4), "f32"]):
        return x

    @func
    def call_after_mesh(x: Tensor[(4, 4), "f32"]):
        with Mesh(("cta",), (1,), names=("unit",)) as _mesh:
            _value = x
        result = mesh_scope_helper(x)
        return result

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: mesh_scope_helper(x) runs outside every mesh scope in a HIR function that opens one; move this operation inside with Mesh(...) (role 'assignment_value') at {{.*}}/parser_unscoped_call_after_mesh.py:[[# @LINE - 4]]:18
