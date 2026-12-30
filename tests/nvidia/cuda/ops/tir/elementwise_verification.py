# RUN: not as_script %s:BinaryRefusesSmemOperand0 2>&1 | filecheck %s --check-prefix=REFUSED0

# REFUSED0: {{^}}VerifyError:
# REFUSED0: {{lhs: smem does not match rmem}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class BinaryRefusesSmemOperand0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "f32", "smem"],
        a1: Tensor[(8,), "f32", "rmem"],
        a2: Tensor[(8,), "f32", "rmem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.binary(a0, a1, a2, kind=BinaryKind.ADD)
        return
