# RUN: roundtrip %s:Dispatch | filecheck %s
# CHECK: w: ConstTensor[(N_eval,), "f32"]
# CHECK: @dispatch.specialize(pattern.Range("N_eval", 1, 7))
# CHECK-NEXT: def dynamic_variant(
# CHECK-NEXT: x: Tensor[(N_eval,), "f32"]
# CHECK: v0 = scaled(x)

"""A dispatch variant whose body calls a child that reads a constant."""

from __future__ import annotations

from tests.nvidia.cuda.parser.Inputs.scaled_modules import EVALUATOR_N as _N_EVAL
from tests.nvidia.cuda.parser.Inputs.scaled_modules import DynamicScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="dispatch", target=cuda.Target("nvidia.h200_sxm"))
class Dispatch:
    scaled = DynamicScaledChild

    @func
    def dispatch(x: Tensor[(_N_EVAL,), "f32"]) -> Tensor[(_N_EVAL,), "f32"]:
        pass

    @dispatch.specialize(pattern.Range("N_eval", 1, 7))
    def dynamic_variant(x: Tensor[(_N_EVAL,), "f32"]) -> Tensor[(_N_EVAL,), "f32"]:
        return scaled(x)
