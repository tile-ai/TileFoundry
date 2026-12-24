from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 64),),
)
class SM80_MMA_LDMATRIX:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(a: Tensor[(16, 32), "bf16"], b: Tensor[(32, 8), "bf16"], out: Tensor[(16, 8), "bf16"]):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 64),), layout=(2, 32), names=("role", "participant")
            ) as scope:
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (16, 8),
                        "f32",
                        ShardLayout(
                        layout=Layout((2, 8, 4, 2), (64, 8, 2, 1)),
                        attrs=(S(2), S(1)),
                        mesh=Mesh((Topology("thread", 64),), layout=ComposedLayout(
                            inner=None,
                            offset=32,
                            outer=Layout((4, 8), (1, 4)),
                        ), names=("warp", "lane")),
                    ),
                        "rmem",
                    ]
                )
                with Mesh(scope[1:], layout=((4, 8), (1, 4)), names=("warp", "lane")) as scope_1:
                    T.fill(acc, 0.0)
                lhs_ring_1 = T.tensor_view(
                    512, dtype="bf16", storage="smem", layout=(16, 16), shape=(16, 16)
                )
                lhs_ring_2 = T.tensor_view(
                    1024, dtype="bf16", storage="smem", layout=(16, 16), shape=(16, 16)
                )
                lhs_ring_stages = (
                lhs_ring_1,
                lhs_ring_2,
            )
                rhs_ring_1 = T.tensor_view(
                    0, dtype="bf16", storage="smem", layout=(16, 8), shape=(16, 8)
                )
                rhs_ring_2 = T.tensor_view(
                    256, dtype="bf16", storage="smem", layout=(16, 8), shape=(16, 8)
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
            )
                for k in range(0, 32, 16):
                    T.fence_proxy_async()
                    T.sync(scope)
                    with scope[:1] as scope_2:
                        mbarriers = T.tensor_view(
                            1536, dtype="i64", storage="smem", layout=(2,), shape=(2,)
                        )
                        value = T.tensor_view(
                            T.ptr_of(a[0:0 + 1, k:k + 1]),
                            layout=((16, 16), (32, 1)),
                            shape=(16, 16),
                        )
                        lhs_ring_3 = lhs_ring_stages[(k // 16) % 2]
                        T.copy_async_tensor_tx(value, lhs_ring_3, mbarriers)
                        mbarriers_1 = T.tensor_view(
                            1536, dtype="i64", storage="smem", layout=(2,), shape=(2,)
                        )
                        value_1 = T.tensor_view(
                            T.ptr_of(b[k:k + 1, 0:0 + 1]), layout=(16, 8), shape=(16, 8)
                        )
                        rhs_ring_3 = rhs_ring_stages[(k // 16) % 2]
                        T.copy_async_tensor_tx(value_1, rhs_ring_3, mbarriers_1)
                    T.sync(scope)
                    with Mesh(
                        scope[1:], layout=((4, 8), (1, 4)), names=("warp", "lane")
                    ) as scope_3:
                        lhs_frag_dst = T.alloc_tensor(
                            tensor_type=Tensor[
                                (16, 16),
                                "bf16",
                                ((2, 8 @ scope_3.lane, 2, 4 @ scope_3.warp, 2), (128, 16, 8, 2, 1)),
                                "rmem",
                            ]
                        )
                        lhs_ring_4 = lhs_ring_stages[(k // 16) % 2]
                        dst_view = T.tensor_view(
                            T.ptr_of(lhs_frag_dst),
                            layout=((2, 8 @ scope_3.lane, 2, 4 @ scope_3.warp, 2), (128, 16, 8, 2, 1)),
                            shape=(16, 16),
                        )
                        T.ldmatrix(lhs_ring_4, dst_view)
                        rhs_frag_dst = T.alloc_tensor(
                            tensor_type=Tensor[
                                (16, 8),
                                "bf16",
                                ((2, 4 @ scope_3.warp, 2, 8 @ scope_3.lane), (64, 16, 8, 1)),
                                "rmem",
                            ]
                        )
                        rhs_ring_4 = rhs_ring_stages[(k // 16) % 2]
                        T.copy(rhs_ring_4, rhs_frag_dst)
                        acc_view = T.tensor_view(
                            T.ptr_of(acc),
                            layout=((2, 8 @ scope_3.lane, 4 @ scope_3.warp, 2), (64, 8, 2, 1)),
                            shape=(16, 8),
                        )
                        lhs_view = T.tensor_view(
                            T.ptr_of(lhs_frag_dst),
                            layout=((2, 8 @ scope_3.lane, 2, 4 @ scope_3.warp, 2), (128, 16, 8, 2, 1)),
                            shape=(16, 16),
                        )
                        rhs_view = T.tensor_view(
                            T.ptr_of(rhs_frag_dst),
                            layout=((2, 4 @ scope_3.warp, 2, 8 @ scope_3.lane), (64, 16, 8, 1)),
                            shape=(16, 8),
                        )
                        T.tiled_mma(acc_view, lhs_view, rhs_view, atom=T.cuda.sm80.Mma())
                with Mesh(scope[1:], layout=((4, 8), (1, 4)), names=("warp", "lane")) as scope_4:
                    result = T.alloc_tensor(
                        tensor_type=Tensor[
                            (16, 8),
                            "bf16",
                            ((2, 8 @ scope_4.lane, 4 @ scope_4.warp, 2), (64, 8, 2, 1)),
                            "rmem",
                        ]
                    )
                    T.cast(acc, result, dtype="bf16")
                    T.copy(result, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(16, 32), "bf16"], b: Tensor[(32, 8), "bf16"], out: Tensor[(16, 8), "bf16"]
    ):
        launch(gemm, a, b, out, grid=(
        1,
        1,
        1,
    ), block=(
        64,
        1,
        1,
    ), dynamic_smem=1552)  # noqa: F821
