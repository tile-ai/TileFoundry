"""A matmul operator before a mesh scope, outside every scope it opens."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="matmul_before_mesh", target=cpu.Target(), topologies=(Topology("cta", 1),))
class MatmulBeforeMesh:
    @func
    def matmul_before_mesh(x: Tensor[(4, 4), "f32"]):
        result = x @ x
        with Mesh(("cta",), (1,), names=("unit",)) as _mesh:
            _value = x
        return result

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: x @ x runs outside every mesh scope in a HIR function that opens one; move this operation inside with Mesh(...) (role 'mesh') at {{.*}}/parser_unscoped_matmul_before_mesh.py:[[# @LINE - 6]]:18
