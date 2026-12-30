# RUN: canonical %s
# RUN: roundtrip %s

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 4), Topology("thread", 128),),
)
class CtaSubmeshThreadScope:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(x: Tensor[(4, 32), "f32"], out: Tensor[(4, 32), "f32"]):
        with Mesh(("cta",), layout=(2, 2), names=("d0", "d1")) as cta:
            with cta[:1, :1] as scope:
                with Mesh(("thread",), layout=(4, 32), names=("d0", "d1")) as scope_1:
                    value = T.alloc_tensor(
                        tensor_type=Tensor[
                            (4, 32),
                            "f32",
                            ShardLayout(
                            layout=Layout((4, 32), (0, 0)),
                            attrs=(B(), B(), S(0), S(1)),
                            mesh=Mesh((Topology("cta", 4), Topology("thread", 128)), layout=Layout(((1, 1), (4, 32)), ((256, 128), (32, 1))), names=("d0", "d1", "d0", "d1")),
                        ),
                            "rmem",
                        ]
                    )
                    value_1 = T.tensor_view(T.ptr_of(x), layout=(4, 32), shape=(4, 32))
                    value_2 = T.tensor_view(
                        T.ptr_of(value),
                        layout=ShardLayout(
                        layout=Layout((4, 32), (0, 0)),
                        attrs=(B(), B(), S(0), S(1)),
                        mesh=Mesh((Topology("cta", 4), Topology("thread", 128)), layout=Layout(((1, 1), (4, 32)), ((256, 128), (32, 1))), names=("d0", "d1", "d0", "d1")),
                    ),
                        shape=(4, 32),
                    )
                    T.copy(value_1, value_2)
                    value_3 = T.tensor_view(T.ptr_of(out), layout=(4, 32), shape=(4, 32))
                    T.copy(value_2, value_3)
