"""A Module function that calls a sibling defined below it."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="caller", target=cpu.Target())
class _Forward:
    @func
    def caller(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        y = callee(x, g)
        return tf.add(y, y)

    @func
    def callee(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: DeclarationOrderError: 'callee' is declared later in @module '_Forward'; declare it before use (role 'assignment_value') at {{.*}}/dsl_module_forward_sibling.py:[[# @LINE - 8]]:13
