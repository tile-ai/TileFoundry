"""A body type naming units outside the scope it is written in."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class SliceOutsideScope:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        with Mesh(("gpu",), layout=(4,), names=("g",)) as units:
            with units[0:2]:
                return tf.reshard(x, (4, 8) @ units[2:4], "gmem")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: the layout's units (gpu [2, 3]) are outside the current mesh scope (role 'layout') at {{.*}}/slice_outside_scope.py:[[# @LINE - 3]]:38
