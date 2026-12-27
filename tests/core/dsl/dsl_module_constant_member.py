"""A Module class body with a constant member, which is none of the three member kinds."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="only", target=cpu.Target())
class _BadMember:
    @func
    def only(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

    budget = 3

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: @module '_BadMember': member 'budget' is a int, not an @func / @prim_func result, a Module / ModuleList, a Mesh, or a plain function; a @module class body may contain only these member kinds
