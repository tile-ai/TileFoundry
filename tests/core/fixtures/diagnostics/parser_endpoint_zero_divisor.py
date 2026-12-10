"""A slice endpoint divided by literals that come to zero."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="stage", target=cpu.Target())
class EndpointZeroDivisor:
    @func
    def stage(x: Tensor[(8,), "f32"]):
        return x[4 // (2 - 2):4]
