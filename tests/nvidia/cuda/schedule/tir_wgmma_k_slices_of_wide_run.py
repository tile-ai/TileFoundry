# RUN: canonical %s
# RUN: verify %s

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256),),
)
class WGMMA_K_SLICES_OF_WIDE_RUN:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(64, 64), "bf16"], b: Tensor[(64, 32), "bf16"], out: Tensor[(64, 32), "bf16"], a_map: Object["cuda.tensor_map"], b_map: Object["cuda.tensor_map"]
    ):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 256),), layout=(2, 128), names=("role", "participant")
            ) as scope:
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (64, 32),
                        "f32",
                        ShardLayout(
                        layout=Layout((4, 2, 8, 4, 4, 2), (16, 8, 1, 512, 128, 64)),
                        attrs=(S(0), S(2), S(4)),
                        mesh=Mesh((Topology("thread", 256),), layout=ComposedLayout(
                            inner=None,
                            offset=128,
                            outer=Layout((4, 8, 4), (32, 4, 1)),
                        ), names=("warp", "lane8", "lane4")),
                    ),
                        "rmem",
                    ]
                )
                with Mesh(scope[1:], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as scope_1:
                    T.fill(acc, 0.0)
                lhs_ring_1 = T.tensor_view(
                    4096,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((16, 8), (2, 16)), ((256, 32), (16, 1))) | Swizzle(2, 3, 3),
                    shape=(128, 32),
                )
                lhs_ring_2 = T.tensor_view(
                    12288,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((16, 8), (2, 16)), ((256, 32), (16, 1))) | Swizzle(2, 3, 3),
                    shape=(128, 32),
                )
                lhs_ring_stages = (
                lhs_ring_1,
                lhs_ring_2,
            )
                rhs_ring_1 = T.tensor_view(
                    0,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 2, 8), (4, 8)), ((512, 64, 8), (128, 1))),
                    shape=(32, 32),
                )
                rhs_ring_2 = T.tensor_view(
                    2048,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 2, 8), (4, 8)), ((512, 64, 8), (128, 1))),
                    shape=(32, 32),
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
            )
                for k in range(0, 64, 32):
                    T.wgmma_commit_group()
                    T.wgmma_wait_group(n=0)
                    T.sync(scope)
                    with scope[:1, :32] as scope_2:
                        lhs_ring_3 = lhs_ring_stages[(k // 32) % 2]
                        value = T.tensor_view(
                            T.ptr_of(lhs_ring_3),
                            layout=(64, 32) + 2048 | Swizzle(2, 3, 3),
                            shape=(64, 32),
                        )
                        mbarriers = T.tensor_view(
                            20480, dtype="i64", storage="smem", layout=(8,), shape=(8,)
                        )
                        T.cuda.copy_async_tensor_tx(a_map, k, value, mbarriers)
                        rhs_ring_3 = rhs_ring_stages[(k // 32) % 2]
                        mbarriers_1 = T.tensor_view(
                            20480, dtype="i64", storage="smem", layout=(8,), shape=(8,)
                        )
                        T.cuda.copy_async_tensor_tx(b_map, 32 * k, rhs_ring_3, mbarriers_1)
                    T.sync(scope)
                    with Mesh(
                        scope[1:], layout=(4, 8, 4), names=("warp", "lane8", "lane4")
                    ) as scope_3:
                        T.wgmma_fence()
                        lhs_ring_4 = lhs_ring_stages[(k // 32) % 2]
                        value_1 = T.tensor_view(
                            T.ptr_of(lhs_ring_4),
                            layout=(64, 32) + 2048 | Swizzle(2, 3, 3),
                            shape=(64, 32),
                        )
                        tile = T.tensor_view(
                            T.ptr_of(value_1),
                            layout=Layout(((8, 8), (2, 16)), ((256, 32), (16, 1))) + 2048 | Swizzle(2, 3, 3),
                            shape=(64, 32),
                        )
                        rhs_ring_4 = rhs_ring_stages[(k // 32) % 2]
                        acc_view = T.tensor_view(
                            T.ptr_of(acc),
                            layout=((4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 4, 4 @ scope_3.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            shape=(64, 32),
                        )
                        lhs_view = T.tensor_view(
                            T.ptr_of(tile[0:0 + 64, 0:0 + 16]),
                            layout=Layout(((8, 8), 16), ((256, 32), 1)) + 2048 | Swizzle(2, 3, 3),
                            shape=(64, 16),
                        )
                        rhs_view = rhs_ring_4[0:0 + 16, 0:0 + 32]
                        T.tiled_mma(
                            acc_view,
                            lhs_view,
                            rhs_view,
                            atom=T.cuda.sm90.Wgmma(n=32, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                        )
                        acc_view_1 = T.tensor_view(
                            T.ptr_of(acc),
                            layout=((4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 4, 4 @ scope_3.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            shape=(64, 32),
                        )
                        lhs_view_1 = T.tensor_view(
                            T.ptr_of(tile[0:0 + 64, 16:16 + 16]),
                            layout=Layout(((8, 8), 16), ((256, 32), 1)) + 2064 | Swizzle(2, 3, 3),
                            shape=(64, 16),
                        )
                        rhs_view_1 = rhs_ring_4[16:16 + 16, 0:0 + 32]
                        T.tiled_mma(
                            acc_view_1,
                            lhs_view_1,
                            rhs_view_1,
                            atom=T.cuda.sm90.Wgmma(n=32, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                        )
                T.fill(out, 0.0)
                T.wgmma_commit_group()
                T.wgmma_wait_group(n=0)
                with Mesh(scope[1:], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as scope_4:
                    result = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 32),
                            "bf16",
                            ((4 @ scope_4.warp, 2, 8 @ scope_4.lane8, 4, 4 @ scope_4.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            "rmem",
                        ]
                    )
                    T.cast(acc, result, dtype="bf16")
                    T.copy(result, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(64, 64), "bf16"], b: Tensor[(64, 32), "bf16"], out: Tensor[(64, 32), "bf16"]
    ):
        a_map = T.cuda.tensor_map(
            a, layout=((64, 64), (1, 64)), box=(32, 64), swizzle=Swizzle(2, 3, 3)
        )
        b_map = T.cuda.tensor_map(b, layout=((1032, 16, 4, 2), (1, 32, 8, 512)), box=(8, 16, 4, 2))
        launch(gemm, a, b, out, a_map, b_map, grid=(
        1,
        1,
        1,
    ), block=(
        256,
        1,
        1,
    ), dynamic_smem=20544)
