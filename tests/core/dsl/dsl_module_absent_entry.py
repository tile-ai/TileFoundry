"""A Module whose entry names no collected function."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="absent", target=cpu.Target())
class _WrongEntry:
    @func
    def only(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ValueError: @module '_WrongEntry': entry 'absent' names no collected function (have ['only'])
