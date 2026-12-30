# REQUIRES: sm89
# RUN: roundtrip %s:SplitStage
# RUN: execute %s:SplitStage %s:Reference --writes b
# RUN: execute %s:SplitStageAda %s:Reference --writes b

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _program(target):
    @module(
        entry="split_stage_host",
        target=target,
        topologies=(Topology("thread", 128),),
    )
    class SplitStage:
        @prim_func(target=target)
        def split_stage_device(a: Tensor[(2, 128, 4), "f32"], b: Tensor[(2, 128, 4), "f32"]):
            with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as m:
                a_view = T.tensor_view(T.ptr_of(a), layout=(2, 128 @ m.t, 4))
                shared = T.alloc_tensor(tensor_type=Tensor[(2, 128, 4), "f32", "smem"])
                shared_view = T.tensor_view(T.ptr_of(shared), layout=(2, 128 @ m.t, 4))
                b_view = T.tensor_view(T.ptr_of(b), layout=(2, 128 @ m.t, 4))
                T.copy_async(a_view, shared_view)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
                T.sync(m)
                T.copy(shared_view, b_view)

        @prim_func(target=cpu.Target())
        def split_stage_host(a: Tensor[(2, 128, 4), "f32"], b: Tensor[(2, 128, 4), "f32"]):
            launch(split_stage_device, a, b, grid=(
            1,
            1,
            1,
        ), block=(
            128,
            1,
            1,
        ))

    return SplitStage


SplitStage = _program(cuda.Target("nvidia.h200_sxm"))
SplitStageAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(2, 128, 4), "f32"]):
        return a
