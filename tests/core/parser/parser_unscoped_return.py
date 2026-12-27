"""A return expression after a mesh scope, outside every scope it opens."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1),))
class UnscopedReturn:
    @func
    def run(x: Tensor[(4,), "f32"]):
        with Mesh(("cta",), (1,), names=("unit",)) as _mesh:
            value = x
        return tf.add(value, value)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: tf.add(value, value) runs outside every mesh scope in a HIR function that opens one; move this operation inside with Mesh(...) (role 'return_value') at {{.*}}/parser_unscoped_return.py:[[# @LINE - 3]]:16
