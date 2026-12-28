# RUN: canonical %s
# RUN: verify %s

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384),),
)
class GEMM_8192X17408X5120_TMA_STORE:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(8192, 5120), "bf16"], b: Tensor[(5120, 17408), "bf16"], out: Tensor[(8192, 17408), "bf16"], a_map: Object["cuda.tensor_map"], b_map: Object["cuda.tensor_map"], out_map: Object["cuda.tensor_map"]
    ):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
            ) as scope:
                T.fill(out, 0.0)
                T.fence_proxy_async(storage="gmem")
                T.sync(scope)
                lhs_ring_1 = T.tensor_view(
                    98304,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                    shape=(128, 64),
                )
                lhs_ring_2 = T.tensor_view(
                    114688,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                    shape=(128, 64),
                )
                lhs_ring_3 = T.tensor_view(
                    131072,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                    shape=(128, 64),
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
                    layout=Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                    shape=(64, 256),
                )
                rhs_ring_2 = T.tensor_view(
                    32768,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                    shape=(64, 256),
                )
                rhs_ring_3 = T.tensor_view(
                    65536,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                    shape=(64, 256),
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
                rhs_ring_3,
            )
                for m in range(0, 8192, 128):
                    for n in range(0, 17408, 256):
                        acc = T.alloc_tensor(
                            tensor_type=Tensor[
                                (128, 256),
                                "f32",
                                ShardLayout(
                                layout=Layout((2, 4, 2, 8, 32, 4, 2), (16384, 16, 8, 1, 512, 128, 64)),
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
                        for k in range(0, 5120, 64):
                            T.wgmma_commit_group()
                            T.wgmma_wait_group(n=0)
                            T.sync(scope)
                            with scope[:1, :32] as scope_2:
                                lhs_ring_4 = lhs_ring_stages[(((((m // 128) * 68) + (n // 256)) * 80) + (k // 64)) % 3]
                                mbarriers = T.tensor_view(
                                    212992, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                                )
                                T.cuda.copy_async_tensor_tx(
                                    a_map,
                                    k + (5120 * m),
                                    lhs_ring_4,
                                    mbarriers,
                                )
                                rhs_ring_4 = rhs_ring_stages[(((((m // 128) * 68) + (n // 256)) * 80) + (k // 64)) % 3]
                                mbarriers_1 = T.tensor_view(
                                    212992, dtype="i64", storage="smem", layout=(12,), shape=(12,)
                                )
                                T.cuda.copy_async_tensor_tx(
                                    b_map,
                                    n + (17408 * k),
                                    rhs_ring_4,
                                    mbarriers_1,
                                )
                            T.sync(scope)
                            with Mesh(
                                scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                            ) as scope_3:
                                T.wgmma_fence()
                                acc_pointer = T.ptr_of(acc)
                                lhs_ring_5 = lhs_ring_stages[(((((m // 128) * 68) + (n // 256)) * 80) + (k // 64)) % 3]
                                coord = scope_3.group
                                lhs_pointer = T.ptr_of(lhs_ring_5)
                                rhs_ring_5 = rhs_ring_stages[(((((m // 128) * 68) + (n // 256)) * 80) + (k // 64)) % 3]
                                acc_local = T.tensor_view(
                                    acc_pointer,
                                    layout=((4 @ scope_3.warp, 2, 8 @ scope_3.lane8, 32, 4 @ scope_3.lane4, 2), (16, 8, 1, 512, 128, 64)) @ {scope_3.group @ V()},
                                    shape=(64, 256),
                                )
                                lhs_local = T.tensor_view(
                                    lhs_pointer,
                                    layout=Layout(((8, 8), (4, 16)), ((512, 64), (16, 1))) + (4096 * coord) | Swizzle(3, 3, 3),
                                    shape=(64, 64),
                                )
                                lhs_view = T.tensor_view(
                                    T.ptr_of(lhs_local[0:0 + 64, 0:0 + 16]),
                                    layout=Layout(((8, 8), 16), ((512, 64), 1)) + (4096 * coord) | Swizzle(3, 3, 3),
                                    shape=(64, 16),
                                )
                                rhs_view = rhs_ring_5[0:0 + 16, 0:0 + 256]
                                T.tiled_mma(
                                    acc_local,
                                    lhs_view,
                                    rhs_view,
                                    atom=T.cuda.sm90.Wgmma(n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                                )
                                lhs_view_1 = T.tensor_view(
                                    T.ptr_of(lhs_local[0:0 + 64, 16:16 + 16]),
                                    layout=Layout(((8, 8), 16), ((512, 64), 1)) + ((4096 * coord) + 16) | Swizzle(3, 3, 3),
                                    shape=(64, 16),
                                )
                                rhs_view_1 = T.tensor_view(
                                    T.ptr_of(rhs_ring_5[16:16 + 16, 0:0 + 256]),
                                    layout=Layout(((2, 8), (4, 64)), ((512, 64), (1024, 1))) + 4096 | Swizzle(3, 3, 3),
                                    shape=(16, 256),
                                )
                                T.tiled_mma(
                                    acc_local,
                                    lhs_view_1,
                                    rhs_view_1,
                                    atom=T.cuda.sm90.Wgmma(n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                                )
                                lhs_view_2 = T.tensor_view(
                                    T.ptr_of(lhs_local[0:0 + 64, 32:32 + 16]),
                                    layout=Layout(((8, 8), 16), ((512, 64), 1)) + ((4096 * coord) + 32) | Swizzle(3, 3, 3),
                                    shape=(64, 16),
                                )
                                rhs_view_2 = T.tensor_view(
                                    T.ptr_of(rhs_ring_5[32:32 + 16, 0:0 + 256]),
                                    layout=Layout(((2, 8), (4, 64)), ((512, 64), (1024, 1))) + 8192 | Swizzle(3, 3, 3),
                                    shape=(16, 256),
                                )
                                T.tiled_mma(
                                    acc_local,
                                    lhs_view_2,
                                    rhs_view_2,
                                    atom=T.cuda.sm90.Wgmma(n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                                )
                                lhs_view_3 = T.tensor_view(
                                    T.ptr_of(lhs_local[0:0 + 64, 48:48 + 16]),
                                    layout=Layout(((8, 8), 16), ((512, 64), 1)) + ((4096 * coord) + 48) | Swizzle(3, 3, 3),
                                    shape=(64, 16),
                                )
                                rhs_view_3 = T.tensor_view(
                                    T.ptr_of(rhs_ring_5[48:48 + 16, 0:0 + 256]),
                                    layout=Layout(((2, 8), (4, 64)), ((512, 64), (1024, 1))) + 12288 | Swizzle(3, 3, 3),
                                    shape=(16, 256),
                                )
                                T.tiled_mma(
                                    acc_local,
                                    lhs_view_3,
                                    rhs_view_3,
                                    atom=T.cuda.sm90.Wgmma(n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                                )
                        T.wgmma_commit_group()
                        T.wgmma_wait_group(n=0)
                        T.sync(scope)
                        with Mesh(
                            scope[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
                        ) as scope_4:
                            tile_out = T.alloc_tensor(
                                tensor_type=Tensor[
                                    (128, 256),
                                    "bf16",
                                    ((2 @ scope_4.group, 4 @ scope_4.warp, 2, 8 @ scope_4.lane8, 32, 4 @ scope_4.lane4, 2), (16384, 16, 8, 1, 512, 128, 64)),
                                    "rmem",
                                ]
                            )
                            T.cast(acc, tile_out, dtype="bf16")
                            staged_dst = T.tensor_view(
                                147456,
                                dtype="bf16",
                                storage="smem",
                                layout=Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3),
                                shape=(128, 256),
                            )
                            T.copy(tile_out, staged_dst)
                        T.fence_proxy_async()
                        T.sync(scope)
                        with scope[:1, :32] as scope_5:
                            staged_dst_2 = T.tensor_view(
                                147456,
                                dtype="bf16",
                                storage="smem",
                                layout=Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3),
                                shape=(128, 256),
                            )
                            T.cuda.copy_async_tensor_store(out_map, n + (17408 * m), staged_dst_2)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(8192, 5120), "bf16"], b: Tensor[(5120, 17408), "bf16"], out: Tensor[(8192, 17408), "bf16"]
    ):
        a_map = T.cuda.tensor_map(
            a, layout=((41292800, 128), (1, 5120)), box=(64, 128), swizzle=Swizzle(3, 3, 3)
        )
        b_map = T.cuda.tensor_map(
            b,
            layout=((88032064, 16, 4, 4), (1, 17408, 64, 278528)),
            box=(64, 16, 4, 4),
            swizzle=Swizzle(3, 3, 3),
        )
        out_map = T.cuda.tensor_map(
            out,
            layout=((140395328, 128, 4), (1, 17408, 64)),
            box=(64, 128, 4),
            swizzle=Swizzle(3, 3, 3),
        )
        launch(gemm, a, b, out, a_map, b_map, out_map, grid=(
        1,
        1,
        1,
    ), block=(
        384,
        1,
        1,
    ), dynamic_smem=213088)
