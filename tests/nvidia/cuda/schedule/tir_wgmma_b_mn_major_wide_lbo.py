# RUN: canonical %s
# RUN: verify %s

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="gemm_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 128),),
)
class MnMajorB:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def gemm(
        a: Tensor[(64, 16), "f16"], v: Tensor[(32, 128), "f16"], out: Tensor[(64, 128), "f32"]
    ):
        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
            with Mesh(
                (Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4")
            ) as scope:
                T.fill(out, 0.0)
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (64, 128),
                        "f32",
                        ((4 @ scope.warp, 2, 8 @ scope.lane8, 16, 4 @ scope.lane4, 2), (16, 8, 1, 512, 128, 64)),
                        "rmem",
                    ]
                )
                T.fill(acc, 0.0)
                with scope[:1, :1, :1] as scope_1:
                    value = T.tensor_view(
                        8192,
                        dtype="f16",
                        storage="smem",
                        layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
                        shape=(64, 16),
                    )
                    T.copy(a, value)
                    value_1 = T.tensor_view(
                        0,
                        dtype="f16",
                        storage="smem",
                        layout=Layout((32, (2, 64)), (64, (2048, 1))) | Swizzle(3, 3, 3),
                        shape=(32, 128),
                    )
                    T.copy(v, value_1)
                T.fence_proxy_async()
                T.sync(scope)
                T.wgmma_fence()
                value_4 = T.tensor_view(
                    8192,
                    dtype="f16",
                    storage="smem",
                    layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
                    shape=(64, 16),
                )
                value_1_2 = T.tensor_view(
                    0,
                    dtype="f16",
                    storage="smem",
                    layout=Layout((32, (2, 64)), (64, (2048, 1))) | Swizzle(3, 3, 3),
                    shape=(32, 128),
                )
                value_2 = T.tensor_view(
                    T.ptr_of(value_1_2),
                    layout=Layout((16, (2, 64)), (64, (2048, 1))) | Swizzle(3, 3, 3),
                    shape=(16, 128),
                )
                value_3 = T.tensor_view(
                    T.ptr_of(value_2),
                    layout=Layout((16, (2, 64)), (64, (2048, 1))) | Swizzle(3, 3, 3),
                    shape=(16, 128),
                )
                tile = T.tensor_view(
                    T.ptr_of(value_3),
                    layout=Layout(((2, 8), (2, 64)), ((512, 64), (2048, 1))) | Swizzle(3, 3, 3),
                    shape=(16, 128),
                )
                acc_view = T.tensor_view(
                    T.ptr_of(acc),
                    layout=((4 @ scope.warp, 2, 8 @ scope.lane8, 16, 4 @ scope.lane4, 2), (16, 8, 1, 512, 128, 64)),
                    shape=(64, 128),
                )
                T.tiled_mma(
                    acc_view,
                    value_4,
                    tile,
                    atom=T.cuda.sm90.Wgmma(n=128, dtype="f16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN),
                )
                T.wgmma_commit_group()
                T.wgmma_wait_group(n=0)
                T.copy(acc, out)

    @prim_func(target=cpu.Target())
    def gemm_host(
        a: Tensor[(64, 16), "f16"], v: Tensor[(32, 128), "f16"], out: Tensor[(64, 128), "f32"]
    ):
        launch(gemm, a, v, out, grid=(
        1,
        1,
        1,
    ), block=(
        128,
        1,
        1,
    ), dynamic_smem=16384)
