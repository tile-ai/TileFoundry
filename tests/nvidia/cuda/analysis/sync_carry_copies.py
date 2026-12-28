# RUN: tilefoundry schedule finalize %s:CarryCopies %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for k in range(0, 64, 16):
# SYNC0:                    with Mesh(
# SYNC0:                        [[MESH0]][1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
# SYNC0:                    ) as scope_4:
# SYNC0:                        T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_commit_group()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_wait_group(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        (Topology("thread", 384),), layout=((1,), (1,)), names=("writer",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    ) as threads_6:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        (Topology("thread", 384),), layout=((1,), (1,)), names=("writer",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    ) as threads_7:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy({{.*}}

"""TMA loads into a ring at the end of each iteration, carried to the next iteration's WGMMA.

The carried slots are copied on entry and at the back edge. Each copy reads bytes
another thread wrote, so a barrier comes before it.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 128
N = 16
K = 64
BK = 16
STAGES = 2


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class CarryCopies:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K
                )
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2 @ compute.group, 4 @ compute.warp, 2, 8 @ compute.lane8, 2, 4 @ compute.lane4, 2,), (1024, 16, 8, 1, 512, 128, 64)), "rmem"])
                with threads[0, :32] as _loader:
                    lhs = tf.zeros(Tensor[(128, 16), "bf16", Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))), "smem"])
                    rhs = tf.zeros(Tensor[(16, 16), "bf16", Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))), "smem"])
                for k in tf.tile(K, BK):
                    with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as compute:
                        acc = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=wgmma))
                    with threads[0, :32] as _loader:
                        lhs_ring = tf.empty(
                            Tensor[(128, 16), "bf16", Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))), "smem"],
                            buffers=STAGES,
                        )
                        lhs = tf.schedule((a[:, k], lhs_ring), op=T.copy_async_tensor())
                        rhs_ring = tf.empty(
                            Tensor[(16, 16), "bf16", Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))), "smem"],
                            buffers=STAGES,
                        )
                        rhs = tf.schedule((b[k, :], rhs_ring), op=T.copy_async_tensor())
                output = tf.zeros(Tensor[(M, N), "bf16"])
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result
