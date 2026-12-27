"""A Module declared one level deeper than a raising class body, using that body's topology."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

try:

    @module(topologies=(Topology("leaked", 1),))
    class Failed:
        raise RuntimeError("class body failed")
except RuntimeError:
    pass


def define_one_level_deeper():
    @module(entry="probe", target=cpu.Target())
    class Later:
        @func
        def probe(x: Tensor[(1,), "f32"]) -> Tensor[(1,), "f32"]:
            with Mesh(("leaked",), (1,), ("lane",)) as _mesh:
                return tf.relu(x)

    return Later


Later = define_one_level_deeper()

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: topology 'leaked' not declared by @module (role 'mesh') at {{.*}}/dsl_leaked_topology_deeper_module.py:[[# @LINE - 9]]:18
