# RUN: lower %s:GEMM_8192X17408X5120_TMA_STORE | filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:            with Mesh(
# SYNC0-NEXT:                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
# SYNC0-NEXT:            ) as [[MESH:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.fill({{.*}}
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                T.fence_proxy_async(storage="gmem")
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                T.sync([[MESH]])
# SYNC0:                for m in range(0, 8192, 128):
# SYNC0:                    for n in range(0, 17408, 256):
# SYNC0:                            T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        T.fence_proxy_async()
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        T.sync([[MESH]])
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        with [[MESH]][:1, :32] as {{[a-zA-Z_][a-zA-Z0-9_]*}}:
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                            T.cuda.copy_async_tensor_store({{.*}}

"""Store the winning three-stage schedule through shared memory with TMA.

A and B each occupy one SW128 TMA box. A ``T.copy`` stages the finished tile
in N-contiguous SW128 rows, then a reverse-direction TMA writes that box to
global memory. Its result already has the output window's storage and layout,
so the final ``tf.insert_slice`` identifies the destination without a copy.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 8192
K = 5120
N = 17408
BM = 128
BN = 256
BK = 64
STAGES = 3


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class GEMM_8192X17408X5120_TMA_STORE:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                out = tf.zeros(Tensor[(M, N), "bf16"])
                for m in tf.tile(M, BM):
                    for n in tf.tile(N, BN):
                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            acc = tf.zeros(Tensor[(BM, BN), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 32, 4 @ _compute.lane4, 2,), (16384, 16, 8, 1, 512, 128, 64)), "rmem"])

                        for k in tf.tile(K, BK):
                            with threads[0, :32] as _loader:
                                lhs_ring = tf.empty(
                                    Tensor[
                                        (128, 64), "bf16",
                                        Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                lhs = tf.schedule(
                                    (a[m, k], lhs_ring),
                                    op=T.copy_async_tensor(),
                                )
                                rhs_ring = tf.empty(
                                    Tensor[
                                        (64, 256), "bf16",
                                        Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                rhs = tf.schedule(
                                    (b[k, n], rhs_ring),
                                    op=T.copy_async_tensor(),
                                )

                            with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                                acc = tf.schedule(
                                    (acc, lhs, rhs),
                                    op=T.tiled_mma(atom=wgmma),
                                    repeat=(2, 1, 4),
                                )

                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            tile_out = tf.cast(acc, dtype="bf16")
                            staged_dst = tf.empty(
                                Tensor[
                                    (128, 256), "bf16",
                                    Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3),
                                    "smem",
                                ],
                            )
                            staged = tf.schedule((tile_out, staged_dst), op=T.copy())

                        with threads[0, :32] as _storer:
                            tile_dst = tf.empty(Tensor[(128, 256), "bf16", (128, 256)])
                            tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                            out = tf.insert_slice(out, tile, (m, n))
                return out
