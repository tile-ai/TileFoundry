# RUN: tilefoundry schedule finalize %s:SyncCurrentSlice %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("row",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with Mesh(
# SYNC0:                    [[MESH0]][1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
# SYNC0:                ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                    T.sync([[MESH1]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH1]])

"""The consumer warpgroups multiply, stage the result in shared memory and store it, in one slice.

Between writing the staged tile and reading it, the slice synchronizes its own
256 threads: the sync names the current sliced scope itself.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Q_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), (3, 4, 16)), ((512, 64), (4096, 16, 1))))
K_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((12, 8), (3, 4, 16)), ((512, 64), (6144, 16, 1))))
K_T16 = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((3, 4, 16), (2, 3, 2, 8)), ((6144, 16, 1), (3072, 1024, 512, 64))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 384)))
class SyncCurrentSlice:
    @func
    def gemm(q: Tensor[(128, 192), "bf16"], k: Tensor[(96, 192), "bf16"]) -> Tensor[(128, 96), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("row",)) as cta:
            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                out = tf.zeros(Tensor[(128, 96), "f32"])
                with threads[0, :32] as _loader:
                    q_s = tf.schedule((q[0:64, :], tf.empty(Tensor[(64, 192), "bf16", Q_SMEM, "smem"])), op=T.copy_async_tensor())
                    k_s = tf.schedule((k, tf.empty(Tensor[(96, 192), "bf16", K_SMEM, "smem"])), op=T.copy_async_tensor())
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as cg:
                    s = tf.schedule(
                        (tf.zeros(Tensor[(64, 96), "f32", ((4 @ cg.warp, 2, 8 @ cg.lane8, 2 @ cg.group, 3, 2, 4 @ cg.lane4, 2), (16, 8, 1, 3072, 1024, 512, 128, 64)), "rmem"]),
                         q_s, tf.bitcast(k_s, K_T16)),
                        op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K)),
                    )
                    staged = tf.schedule((s, tf.empty(Tensor[(64, 96), "f32", (64, 96), "smem"])), op=T.copy())
                    stored = tf.schedule((staged, tf.empty(Tensor[(64, 96), "f32", (64, 96)])), op=T.copy())
                    return tf.insert_slice(out, stored, (0, 0))
