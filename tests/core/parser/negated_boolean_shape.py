from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class NegatedBooleanShape:
    @func
    def run(x: Tensor[(-True,), "f32"]):
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: no AST pattern matched situation 'tensor_dim_expr' (role 'dim_expr') at {{.*}}/negated_boolean_shape.py:[[# @LINE - 4]]:24
