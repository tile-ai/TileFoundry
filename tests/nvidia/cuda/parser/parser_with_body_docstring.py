from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
def nested(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
    with Mesh(("cta",), layout=(1,), names=("unit",)) as _mesh:
        """A string in a with body remains an ordinary statement."""
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: no AST pattern matched situation 'expression' (role 'statement_value') at {{.*}}/parser_with_body_docstring.py:[[# @LINE - 4]]:9
