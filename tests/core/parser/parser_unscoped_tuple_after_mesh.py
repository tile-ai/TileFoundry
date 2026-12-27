"""A tuple element read after a mesh scope, outside every scope it opens."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="tuple_after_mesh", target=cpu.Target(), topologies=(Topology("cta", 1),))
class TupleAfterMesh:
    @func
    def tuple_after_mesh(
        x: Tensor[(4, 4), "f32"],
        pair: Tuple[Tensor[(4, 4), "f32"], Tensor[(4, 4), "f32"]],
    ):
        with Mesh(("cta",), (1,), names=("unit",)) as _mesh:
            _value = x
        result = pair[0]
        return result

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: pair[0] runs outside every mesh scope in a HIR function that opens one; move this operation inside with Mesh(...) (role 'assignment_value') at {{.*}}/parser_unscoped_tuple_after_mesh.py:[[# @LINE - 4]]:18
