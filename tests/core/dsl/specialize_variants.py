# RUN: canonical %s
# RUN: roundtrip %s

from __future__ import annotations

from tilefoundry.dsl import *

S = DimVar("S", 1, 6)


@module(entry="sub")
class Variants:
    @func
    def plain(
        x: Tensor[(S,), "f32"]
    ) -> Tensor[(S,), "f32"]:
        return x

    @func
    def sub(
        x: Tensor[(S,), "f32"]
    ) -> Tensor[(S,), "f32"]:
        pass

    @sub.specialize(pattern.Range("S", 1, 3))
    def narrow_s(
        x: Tensor[(S,), "f32"]
    ) -> Tensor[(S,), "f32"]:
        return x

    @sub.specialize(pattern.Range("S", 4, 6))
    def wide_s(
        x: Tensor[(S,), "f32"]
    ) -> Tensor[(S,), "f32"]:
        return x
