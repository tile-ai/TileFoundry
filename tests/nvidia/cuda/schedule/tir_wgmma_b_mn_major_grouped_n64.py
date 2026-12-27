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
class GroupedMnMajorB:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 128), "bf16"], out: Tensor[(64, 128), "f32"]
    ):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 256),), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
            ) as scope:
                T.fill(out, 0.0)
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (64, 128),
                        "f32",
                        ((4 @ scope.warp, 2, 8 @ scope.lane8, 2 @ scope.group, 8, 4 @ scope.lane4, 2), (16, 8, 1, 4096, 512, 128, 64)),
                        "rmem",
                    ]
                )
                T.fill(acc, 0.0)
                with scope[:1, :1, :1, :1] as scope_1:
                    value = T.tensor_view(
                        10240,
                        dtype="bf16",
                        storage="smem",
                        layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
                        shape=(64, 16),
                    )
                    T.copy(a, value)
                    value_1 = T.tensor_view(
                        0,
                        dtype="bf16",
                        storage="smem",
                        layout=Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 0, 1))) | Swizzle(3, 3, 3),
                        shape=(16, 128),
                    )
                    T.copy(b, value_1)
                T.fence_proxy_async()
                T.sync(scope)
                T.wgmma_fence()
                acc_pointer = T.ptr_of(acc)
                value_2 = T.tensor_view(
                    10240,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
                    shape=(64, 16),
                )
                value_1_2 = T.tensor_view(
                    0,
                    dtype="bf16",
                    storage="smem",
                    layout=Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 0, 1))) | Swizzle(3, 3, 3),
                    shape=(16, 128),
                )
                coord = scope.group
                rhs_pointer = T.ptr_of(value_1_2)
                acc_local = T.tensor_view(
                    acc_pointer,
                    layout=((4 @ scope.warp, 2, 8 @ scope.lane8, 8, 4 @ scope.lane4, 2), (16, 8, 1, 512, 128, 64)) @ {scope.group @ V()},
                    shape=(64, 64),
                )
                rhs_local = T.tensor_view(
                    rhs_pointer,
                    layout=Layout(((2, 8), (1, 64)), ((512, 64), (0, 1))) + (4096 * coord) | Swizzle(3, 3, 3),
                    shape=(16, 64),
                )
                rhs_view = T.tensor_view(
                    T.ptr_of(rhs_local),
                    layout=Layout(((2, 8), (1, 64)), ((512, 64), (0, 1))) + (4096 * coord) | Swizzle(3, 3, 3),
                    shape=(16, 64),
                )
                T.tiled_mma(
                    acc_local,
                    value_2,
                    rhs_view,
                    atom=T.cuda.sm90.Wgmma(n=64, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                )
                T.wgmma_commit_group()
                T.wgmma_wait_group(n=0)
                T.copy(acc, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 128), "bf16"], out: Tensor[(64, 128), "f32"]
    ):
        launch(gemm, a, b, out, grid=(
        1,
        1,
        1,
    ), block=(
        256,
        1,
        1,
    ), dynamic_smem=18432)
