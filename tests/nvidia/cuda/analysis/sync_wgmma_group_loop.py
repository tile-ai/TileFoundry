# RUN: roundtrip %s:WgmmaGroupLoop
# RUN: tilefoundry schedule finalize %s:WgmmaGroupLoop %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*T\.(sync|cp_async_commit|cp_async_wait|wgmma_fence|wgmma_commit_group|wgmma_wait_group|fence_proxy_async)\(.*}}
# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                ("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.fence_proxy_async()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                for _j in range(0, [[MESH0]].group + 1, 1):
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_commit_group()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_wait_group(n=0)

"""A chained WGMMA inside a loop whose trip count is the issuing warpgroup.

The WGMMA before the loop takes the fence, and the one in the loop chains on its
accumulator, so the loop holds no step. Two warpgroups loop a different number of
times, each of them as a whole, so each warpgroup issues its WGMMAs together.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

A = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), 16), ((512, 64), 1)))
B = ComposedLayout(
    Swizzle(3, 3, 3), 0, Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 1024, 1)))
)


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256)),
)
class WgmmaGroupLoop:
    @func
    def gemm(
        a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 128), "bf16"]
    ) -> Tensor[(64, 128), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
            ) as threads:
                output = tf.zeros(Tensor[(64, 128), "f32"])
                acc = tf.zeros(Tensor[
                    (64, 128), "f32",
                    ((4 @ threads.warp, 2, 8 @ threads.lane8, 2 @ threads.group, 8,
                      4 @ threads.lane4, 2),
                     (16, 8, 1, 4096, 512, 128, 64)), "rmem",
                ])
                with threads[0, 0, 0, 0] as _writer:
                    lhs = tf.schedule((a, tf.empty(Tensor[(64, 16), "bf16", A, "smem"])), op=T.copy())
                    rhs = tf.schedule((b, tf.empty(Tensor[(16, 128), "bf16", B, "smem"])), op=T.copy())
                wgmma = T.cuda.sm90.Wgmma(
                    n=64, dtype="bf16", form=T.cuda.sm90.Form.SS,
                    a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN,
                )
                acc = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=wgmma))
                for _j in range(threads.group + 1):
                    acc = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=wgmma))
                return tf.insert_slice(output, acc, (0, 0))
