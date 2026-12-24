from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384),),
)
class FP8_BLOCK_SCALED_GEMM:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(128, 512), "fp8e4m3"], b: Tensor[(512, 128), "fp8e4m3", ((512, 128), (1, 512))], a_scale: Tensor[(128, 4), "f32"], b_scale: Tensor[(4, 1), "f32"], out: Tensor[(128, 128), "bf16"]
    ):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
            ) as scope:
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (128, 128),
                        "f32",
                        ShardLayout(
                        layout=Layout((2, 4, 2, 8, 16, 4, 2), (8192, 16, 8, 1, 512, 128, 64)),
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
                    32768,
                    dtype="fp8e4m3",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (4, 32)), ((8192, 1024, 128), (32, 1))) | Swizzle(3, 4, 3),
                    shape=(128, 128),
                )
                lhs_ring_2 = T.tensor_view(
                    49152,
                    dtype="fp8e4m3",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (4, 32)), ((8192, 1024, 128), (32, 1))) | Swizzle(3, 4, 3),
                    shape=(128, 128),
                )
                lhs_ring_stages = (
                lhs_ring_1,
                lhs_ring_2,
            )
                rhs_ring_1 = T.tensor_view(
                    0,
                    dtype="fp8e4m3",
                    storage="smem",
                    layout=Layout(((4, 32), (16, 8)), ((32, 1), (1024, 128))) | Swizzle(3, 4, 3),
                    shape=(128, 128),
                )
                rhs_ring_2 = T.tensor_view(
                    16384,
                    dtype="fp8e4m3",
                    storage="smem",
                    layout=Layout(((4, 32), (16, 8)), ((32, 1), (1024, 128))) | Swizzle(3, 4, 3),
                    shape=(128, 128),
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
            )
                for kb in range(0, 4, 1):
                    T.sync(scope)
                    with scope[:1, :32] as scope_2:
                        mbarriers = T.tensor_view(
                            65536, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                        )
                        value = T.tensor_view(
                            T.ptr_of(a[0:0 + 1, kb * 128:kb * 128 + 1]),
                            layout=((128, 128), (512, 1)),
                            shape=(128, 128),
                        )
                        lhs_ring_3 = lhs_ring_stages[kb % 2]
                        T.copy_async_tensor_tx(value, lhs_ring_3, mbarriers)
                        mbarriers_1 = T.tensor_view(
                            65536, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                        )
                        value_1 = T.tensor_view(
                            T.ptr_of(b[kb * 128:kb * 128 + 1, 0:0 + 1]),
                            layout=((128, 128), (1, 512)),
                            shape=(128, 128),
                        )
                        rhs_ring_3 = rhs_ring_stages[kb % 2]
                        T.copy_async_tensor_tx(value_1, rhs_ring_3, mbarriers_1)
                    T.sync(scope)
                    with Mesh(
                        scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                    ) as scope_3:
                        part = T.alloc_tensor(
                            tensor_type=Tensor[
                                (128, 128),
                                "f32",
                                ((2 @ scope_3.group, 4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 16, 4 @ scope_3.lane4, 2), (8192, 16, 8, 1, 512, 128, 64)),
                                "rmem",
                            ]
                        )
                        T.fill(part, 0.0)
                        T.wgmma_fence()
                        acc_pointer = T.ptr_of(part)
                        lhs_ring_4 = lhs_ring_stages[kb % 2]
                        coord = scope_3.group
                        lhs_pointer = T.ptr_of(lhs_ring_4)
                        rhs_ring_4 = rhs_ring_stages[kb % 2]
                        acc_local = T.tensor_view(
                            acc_pointer,
                            layout=((4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 16, 4 @ scope_3.lane4, 2), (16, 8, 1, 512, 128, 64)) @ {scope_3.group @ V()},
                            shape=(64, 128),
                        )
                        lhs_local = T.tensor_view(
                            lhs_pointer,
                            layout=Layout(((8, 8), (4, 32)), ((1024, 128), (32, 1))) + (8192 * coord) | Swizzle(3, 4, 3),
                            shape=(64, 128),
                        )
                        lhs_view = T.tensor_view(
                            T.ptr_of(lhs_local[0:0 + 64, 0:0 + 32]),
                            layout=Layout(((8, 8), 32), ((1024, 128), 1)) + (8192 * coord) | Swizzle(3, 4, 3),
                            shape=(64, 32),
                        )
                        rhs_view = rhs_ring_4[0:0 + 32, 0:0 + 128]
                        T.tiled_mma(
                            acc_local,
                            lhs_view,
                            rhs_view,
                            atom=T.cuda.sm90.Wgmma(n=128, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K),
                        )
                        lhs_view_1 = T.tensor_view(
                            T.ptr_of(lhs_local[0:0 + 64, 32:32 + 32]),
                            layout=Layout(((8, 8), 32), ((1024, 128), 1)) + ((8192 * coord) + 32) | Swizzle(3, 4, 3),
                            shape=(64, 32),
                        )
                        rhs_view_1 = T.tensor_view(
                            T.ptr_of(rhs_ring_4[32:32 + 32, 0:0 + 128]),
                            layout=Layout((32, (16, 8)), (1, (1024, 128))) + 32 | Swizzle(3, 4, 3),
                            shape=(32, 128),
                        )
                        T.tiled_mma(
                            acc_local,
                            lhs_view_1,
                            rhs_view_1,
                            atom=T.cuda.sm90.Wgmma(n=128, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K),
                        )
                        lhs_view_2 = T.tensor_view(
                            T.ptr_of(lhs_local[0:0 + 64, 64:64 + 32]),
                            layout=Layout(((8, 8), 32), ((1024, 128), 1)) + ((8192 * coord) + 64) | Swizzle(3, 4, 3),
                            shape=(64, 32),
                        )
                        rhs_view_2 = T.tensor_view(
                            T.ptr_of(rhs_ring_4[64:64 + 32, 0:0 + 128]),
                            layout=Layout((32, (16, 8)), (1, (1024, 128))) + 64 | Swizzle(3, 4, 3),
                            shape=(32, 128),
                        )
                        T.tiled_mma(
                            acc_local,
                            lhs_view_2,
                            rhs_view_2,
                            atom=T.cuda.sm90.Wgmma(n=128, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K),
                        )
                        lhs_view_3 = T.tensor_view(
                            T.ptr_of(lhs_local[0:0 + 64, 96:96 + 32]),
                            layout=Layout(((8, 8), 32), ((1024, 128), 1)) + ((8192 * coord) + 96) | Swizzle(3, 4, 3),
                            shape=(64, 32),
                        )
                        rhs_view_3 = T.tensor_view(
                            T.ptr_of(rhs_ring_4[96:96 + 32, 0:0 + 128]),
                            layout=Layout((32, (16, 8)), (1, (1024, 128))) + 96 | Swizzle(3, 4, 3),
                            shape=(32, 128),
                        )
                        T.tiled_mma(
                            acc_local,
                            lhs_view_3,
                            rhs_view_3,
                            atom=T.cuda.sm90.Wgmma(n=128, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K),
                        )
                        row_scale_dst = T.alloc_tensor(
                            tensor_type=Tensor[
                                (128, 1),
                                "f32",
                                ((2 @ scope_3.group, 8 @ scope_3.lane8, 2, 4 @ scope_3.warp), (64, 1, 8, 16)),
                                "rmem",
                            ]
                        )
                        value_2 = T.tensor_view(
                            T.ptr_of(a_scale[0:0 + 1, kb:kb + 1]),
                            layout=((128, 1), (4, 0)),
                            shape=(128, 1),
                        )
                        T.copy(value_2, row_scale_dst)
                        T.wgmma_commit_group()
                        T.wgmma_wait_group(n=0)
                        value_3 = T.alloc_tensor(
                            tensor_type=Tensor[
                                (128, 128),
                                "f32",
                                ((2 @ scope_3.group, 4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 16, 4 @ scope_3.lane4, 2), (8192, 16, 8, 1, 512, 128, 64)),
                                "rmem",
                            ]
                        )
                        T.binary(part, row_scale_dst, value_3, kind=BinaryKind.MUL)
                        tile_scale_dst = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
                        value_4 = T.tensor_view(
                            T.ptr_of(b_scale[kb:kb + 1, 0:0 + 1]), layout=(1, 1), shape=(1, 1)
                        )
                        T.copy(value_4, tile_scale_dst)
                        scaled = T.alloc_tensor(
                            tensor_type=Tensor[
                                (128, 128),
                                "f32",
                                ((2 @ scope_3.group, 4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 16, 4 @ scope_3.lane4, 2), (8192, 16, 8, 1, 512, 128, 64)),
                                "rmem",
                            ]
                        )
                        T.binary(value_3, tile_scale_dst, scaled, kind=BinaryKind.MUL)
                        T.binary(acc, scaled, acc, kind=BinaryKind.ADD)
                T.fill(out, 0.0)
                with Mesh(
                    scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                ) as scope_4:
                    result = T.alloc_tensor(
                        tensor_type=Tensor[
                            (128, 128),
                            "bf16",
                            ((2 @ scope_4.group, 4 @ scope_4.warp, 2, 8 @ scope_4.lane8, 16, 4 @ scope_4.lane4, 2), (8192, 16, 8, 1, 512, 128, 64)),
                            "rmem",
                        ]
                    )
                    T.cast(acc, result, dtype="bf16")
                    T.copy(result, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(128, 512), "fp8e4m3"], b: Tensor[(512, 128), "fp8e4m3", ((512, 128), (1, 512))], a_scale: Tensor[(128, 4), "f32"], b_scale: Tensor[(4, 1), "f32"], out: Tensor[(128, 128), "bf16"]
    ):
        launch(gemm, a, b, a_scale, b_scale, out, grid=(
        1,
        1,
        1,
    ), block=(
        384,
        1,
        1,
    ), dynamic_smem=65632)  # noqa: F821
