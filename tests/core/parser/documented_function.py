"""A function whose leading docstring is documentation, not a statement."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="documented", target=cpu.Target())
class Documented:
    @func
    def documented(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        """This is documentation, not an HIR statement."""
        return x

# RUN: roundtrip %s:Documented | filecheck %s
# CHECK: @module(entry="documented", target=cpu.Target())
# CHECK: class Documented:
# CHECK: @func
# CHECK: def documented(
# CHECK: x: Tensor[(4,), "f32"]
# CHECK: ) -> Tensor[(4,), "f32"]:
# CHECK: return x
