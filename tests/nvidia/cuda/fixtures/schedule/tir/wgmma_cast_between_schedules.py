from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256),),
)
class WGMMA_CAST_BETWEEN_SCHEDULES:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(64, 32), "bf16"], b_f32: Tensor[(32, 32), "f32"], bias: Tensor[(64, 32), "f32"], out: Tensor[(64, 1), "bf16"]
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
                    2048,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))),
                    shape=(64, 16),
                )
                lhs_ring_2 = T.tensor_view(
                    4096,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))),
                    shape=(64, 16),
                )
                lhs_ring_stages = (
                lhs_ring_1,
                lhs_ring_2,
            )
                rhs_ring_1 = T.tensor_view(
                    0,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (4, 8)), ((64, 8), (128, 1))),
                    shape=(16, 32),
                )
                rhs_ring_2 = T.tensor_view(
                    1024,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (4, 8)), ((64, 8), (128, 1))),
                    shape=(16, 32),
                )
                rhs_ring_stages = (
                rhs_ring_1,
                rhs_ring_2,
            )
                for k in range(0, 32, 16):
                    T.wgmma_commit_group()
                    T.wgmma_wait_group(n=0)
                    T.sync(scope)
                    with Mesh(scope[:1, :32], layout=(32,), names=("lane",)) as scope_2:
                        mbarriers = T.tensor_view(
                            6144, dtype="i64", storage="smem", layout=(8,), shape=(8,)
                        )
                        value = T.tensor_view(
                            T.ptr_of(a[0:0 + 1, k:k + 1]),
                            layout=((64, 16), (32, 1)),
                            shape=(64, 16),
                        )
                        lhs_ring_3 = lhs_ring_stages[(k // 16) % 2]
                        T.copy_async_tensor_tx(value, lhs_ring_3, mbarriers)
                    with Mesh(scope[:1, :32], layout=(32,), names=("lane",)) as scope_3:
                        b_tile_dst = T.alloc_tensor(
                            tensor_type=Tensor[
                                (16, 32),
                                "f32",
                                ShardLayout(
                                layout=Layout((16, 32), (1, 16)),
                                attrs=(S(1),),
                                mesh=scope_3,
                            ),
                                "rmem",
                            ]
                        )
                        value_1 = T.tensor_view(
                            T.ptr_of(b_f32[k:k + 1, 0:0 + 1]), layout=(16, 32), shape=(16, 32)
                        )
                        T.copy(value_1, b_tile_dst)
                        b = T.alloc_tensor(
                            tensor_type=Tensor[
                                (16, 32),
                                "bf16",
                                ShardLayout(
                                layout=Layout((16, 32), (1, 16)),
                                attrs=(S(1),),
                                mesh=scope_3,
                            ),
                                "rmem",
                            ]
                        )
                        T.cast(b_tile_dst, b, dtype="bf16")
                        rhs_ring_3 = rhs_ring_stages[(k // 16) % 2]
                        T.copy(b, rhs_ring_3)
                    T.fence_proxy_async()
                    T.sync(scope)
                    with Mesh(
                        scope[1:], layout=(4, 8, 4), names=("warp", "lane8", "lane4")
                    ) as scope_4:
                        T.wgmma_fence()
                        lhs_ring_4 = lhs_ring_stages[(k // 16) % 2]
                        rhs_ring_4 = rhs_ring_stages[(k // 16) % 2]
                        acc_view = T.tensor_view(
                            T.ptr_of(acc),
                            layout=((4 @ scope_4.warp, 2, 8 @ scope_4.lane8, 4, 4 @ scope_4.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            shape=(64, 32),
                        )
                        T.tiled_mma(
                            acc_view,
                            lhs_ring_4,
                            rhs_ring_4,
                            atom=T.cuda.sm90.Wgmma(n=32, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                        )
                T.fill(out, 0.0)
                T.wgmma_commit_group()
                T.wgmma_wait_group(n=0)
                acc_1 = T.alloc_tensor(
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
                with Mesh(scope[1:], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as scope_5:
                    bias_r_dst = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 32),
                            "f32",
                            ((4 @ scope_5.warp, 2, 8 @ scope_5.lane8, 4, 4 @ scope_5.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            "rmem",
                        ]
                    )
                    T.copy(bias, bias_r_dst)
                    value_2 = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 32),
                            "f32",
                            ((4 @ scope_5.warp, 2, 8 @ scope_5.lane8, 4, 4 @ scope_5.lane4, 2), (16, 8, 1, 512, 128, 64)),
                            "rmem",
                        ]
                    )
                    T.binary(acc, bias_r_dst, value_2, kind=BinaryKind.ADD)
                    T.relu(value_2, acc_1)
                    explicit_dst = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 1),
                            "f32",
                            ((8 @ scope_5.lane8, 2, 4 @ scope_5.warp, 1, 1, 1), (8, 4, 1, 0, 0, 0)),
                            "rmem",
                        ]
                    )
                    T.reduce(acc_1, explicit_dst, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
                    value_3 = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 1),
                            "f32",
                            (4 @ scope_5.warp, 2, 8 @ scope_5.lane8, 1, 1, 1) @ {scope_5.lane4 @ P("sum")},
                            "rmem",
                        ]
                    )
                    T.reduce(acc_1, value_3, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
                    automatic = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 1),
                            "f32",
                            ((8 @ scope_5.lane8, 2, 4 @ scope_5.warp, 1, 1, 1), (8, 4, 1, 0, 0, 0)),
                            "rmem",
                        ]
                    )
                    T.reduce(value_3, automatic, axes=(), keepdim=True, kind=ReduceKind.SUM)
                    value_4 = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 1),
                            "f32",
                            ((8 @ scope_5.lane8, 2, 4 @ scope_5.warp, 1, 1, 1), (8, 4, 1, 0, 0, 0)),
                            "rmem",
                        ]
                    )
                    T.binary(explicit_dst, automatic, value_4, kind=BinaryKind.ADD)
                    result = T.alloc_tensor(
                        tensor_type=Tensor[
                            (64, 1),
                            "bf16",
                            ((8 @ scope_5.lane8, 2, 4 @ scope_5.warp, 1, 1, 1), (8, 4, 1, 0, 0, 0)),
                            "rmem",
                        ]
                    )
                    T.cast(value_4, result, dtype="bf16")
                    T.copy(result, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(64, 32), "bf16"], b_f32: Tensor[(32, 32), "f32"], bias: Tensor[(64, 32), "f32"], out: Tensor[(64, 1), "bf16"]
    ):
        launch(gemm, a, b_f32, bias, out, grid=(
        1,
        1,
        1,
    ), block=(
        256,
        1,
        1,
    ), dynamic_smem=6208)  # noqa: F821
