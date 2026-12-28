"""A function whose loaded and unloaded callables have different signatures."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="scale", target=cpu.Target())
class _Weighted:
    @func
    def scale(x: Tensor[(2,), "f32"], w: ConstTensor[(2,), "f32"]):
        return x * w
