"""A Module class body that declares ``__call__``."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="only", target=cpu.Target())
class _OwnCall:
    @func
    def only(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

    def __call__(self, x):
        raise AssertionError("never reached")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: @module '_OwnCall': a class-body __call__ has no effect -- name the method `forward` instead
