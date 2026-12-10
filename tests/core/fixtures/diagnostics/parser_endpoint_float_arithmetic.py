"""A slice endpoint computed from a float literal."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="stage", target=cpu.Target())
class EndpointFloatArithmetic:
    @func
    def stage(x: Tensor[(8,), "f32"]):
        return x[0.5 * 2:4]
