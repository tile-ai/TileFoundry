from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 68), Topology("thread", 384),),
)
class WGMMA_CTA_GRID_4X17:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(128, 64), "bf16"], b: Tensor[(64, 16), "bf16"], out: Tensor[(512, 272), "bf16"]
    ):
        with Mesh((Topology("cta", 68),), layout=(4, 17), names=("bm", "bn")) as cta:
            with Mesh(
                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
            ) as scope:
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (128, 16),
                        "f32",
                        ShardLayout(
                        layout=Layout((2, 4, 2, 8, 2, 4, 2), (1024, 16, 8, 1, 512, 128, 64)),
                        attrs=(S(0), S(1), S(3), S(5)),
                        mesh=Mesh((Topology("thread", 384),), layout=ComposedLayout(
                            inner=None,
                            offset=128,
                            outer=Layout((2, 4, 8, 4), (128, 32, 4, 1)),
                        ), names=("group", "warp", "lane8", "lane4")),
                    ),
                        "rmem",
                    ]
                )
                with Mesh(
                    scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                ) as scope_1:
                    T.fill(acc, 0.0)
                lhs_ring_1 = T.tensor_view(
                    1536,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))),
                    shape=(128, 16),
                )
                lhs_ring_2 = T.tensor_view(
                    5632,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))),
                    shape=(128, 16),
                )
                lhs_ring_3 = T.tensor_view(
                    9728,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))),
                    shape=(128, 16),
                )
                lhs_ring_stages = (
                lhs_ring_1,
                lhs_ring_2,
                lhs_ring_3,
            )
                rhs_ring_1 = T.tensor_view(
                    0,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))),
                    shape=(16, 16),
                )
                rhs_ring_2 = T.tensor_view(
                    512,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))),
                    shape=(16, 16),
                )
                rhs_ring_3 = T.tensor_view(
                    1024,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))),
                    shape=(16, 16),
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
                rhs_ring_3,
            )
                for k in range(0, 64, 16):
                    T.wgmma_commit_group()
                    T.wgmma_wait_group(n=0)
                    T.sync(scope)
                    with scope[:1, :32] as scope_2:
                        mbarriers = T.tensor_view(
                            13824, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                        )
                        value = T.tensor_view(
                            T.ptr_of(a[0:0 + 1, k:k + 1]),
                            layout=((128, 16), (64, 1)),
                            shape=(128, 16),
                        )
                        lhs_ring_4 = lhs_ring_stages[(k // 16) % 3]
                        T.copy_async_tensor_tx(value, lhs_ring_4, mbarriers)
                        mbarriers_1 = T.tensor_view(
                            13824, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                        )
                        value_1 = T.tensor_view(
                            T.ptr_of(b[k:k + 1, 0:0 + 1]), layout=(16, 16), shape=(16, 16)
                        )
                        rhs_ring_4 = rhs_ring_stages[(k // 16) % 3]
                        T.copy_async_tensor_tx(value_1, rhs_ring_4, mbarriers_1)
                    T.sync(scope)
                    with Mesh(
                        scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                    ) as scope_3:
                        T.wgmma_fence()
                        acc_pointer = T.ptr_of(acc)
                        lhs_ring_5 = lhs_ring_stages[(k // 16) % 3]
                        coord = scope_3.group
                        lhs_pointer = T.ptr_of(lhs_ring_5)
                        rhs_ring_5 = rhs_ring_stages[(k // 16) % 3]
                        acc_local = T.tensor_view(
                            acc_pointer,
                            layout=((4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 2, 4 @ scope_3.lane4, 2), (16, 8, 1, 512, 128, 64)) @ {scope_3.group @ V()},
                            shape=(64, 16),
                        )
                        lhs_local = T.tensor_view(
                            lhs_pointer,
                            layout=Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))) + (1024 * coord),
                            shape=(64, 16),
                        )
                        lhs_view = T.tensor_view(
                            T.ptr_of(lhs_local),
                            layout=Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))) + (1024 * coord),
                            shape=(64, 16),
                        )
                        T.tiled_mma(
                            acc_local,
                            lhs_view,
                            rhs_ring_5,
                            atom=T.cuda.sm90.Wgmma(n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                        )
                T.wgmma_commit_group()
                T.wgmma_wait_group(n=0)
                with Mesh(
                    scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                ) as scope_4:
                    result = T.alloc_tensor(
                        tensor_type=Tensor[
                            (128, 16),
                            "bf16",
                            ((2 @ scope_4.group, 4 @ scope_4.warp, 2, 8 @ scope_4.lane8, 2, 4 @ scope_4.lane4, 2), (1024, 16, 8, 1, 512, 128, 64)),
                            "rmem",
                        ]
                    )
                    T.cast(acc, result, dtype="bf16")
                    window = T.tensor_view(
                        T.ptr_of(out[cta.bm * 128:cta.bm * 128 + 128, cta.bn * 16:cta.bn * 16 + 16]),
                        layout=((128, 16), (272, 1)),
                        shape=(128, 16),
                    )
                    T.copy(result, window)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(128, 64), "bf16"], b: Tensor[(64, 16), "bf16"], out: Tensor[(512, 272), "bf16"]
    ):
        launch(gemm, a, b, out, grid=(
        68,
        1,
        1,
    ), block=(
        384,
        1,
        1,
    ), dynamic_smem=13920)  # noqa: F821
