"""A layout naming two slices of one mesh: one type holds one unit set."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class TwoUnitSets:
    mesh = Mesh(("gpu",), (2, 2), names=("pp", "cp"))

    @func
    def run(x: Tensor[(8, 16), "f32", (8 @ mesh[0].cp, 16) @ {mesh[1].pp @ V()}]):
        with mesh:
            return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: a layout names two unit sets: gpu [0, 1] and gpu [2, 3] (role 'layout') at {{.*}}/slice_two_unit_sets.py:[[# @LINE - 5]]:39
