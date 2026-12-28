# RUN: canonical %s
# RUN: verify %s

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 1),),
)
class LoopVariableRebound:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(x: Tensor[(2, 4), "f32"], out: Tensor[(2, 4), "f32", "rmem"]):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("d0",)) as cta:
            with Mesh((Topology("thread", 1),), layout=(1,), names=("d0",)) as scope:
                T.fill(out, 0.0)
                value = T.tensor_view(T.ptr_of(x), layout=(2, 4), shape=(2, 4))
                value_1 = T.tensor_view(T.ptr_of(out), layout=(2, 4), shape=(2, 4))
                T.copy(value, value_1)
                for u in range(0, 2, 1):
                    value_2 = T.alloc_tensor(tensor_type=Tensor[(2, 4), "f32", "rmem"])
                    value_3 = T.tensor_view(T.ptr_of(x), layout=(2, 4), shape=(2, 4))
                    value_4 = T.tensor_view(T.ptr_of(value_2), layout=(2, 4), shape=(2, 4))
                    T.copy(value_3, value_4)
                    value_5 = T.tensor_view(T.ptr_of(out), layout=(2, 4), shape=(2, 4))
                    value_6 = T.tensor_view(T.ptr_of(out), layout=(2, 4), shape=(2, 4))
                    T.binary(value_5, value_4, value_6, kind=BinaryKind.ADD)
