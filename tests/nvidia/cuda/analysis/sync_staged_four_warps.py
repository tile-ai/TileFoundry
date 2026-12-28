# REQUIRES: sm89
# RUN: execute %s:FourWarps %s:ReferenceFourWarps
# RUN: tilefoundry schedule finalize %s:FourWarps %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC1 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC1:    def gemm({{.*}}
# SYNC1:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC1:            with Mesh(
# SYNC1:                (Topology("thread", 128),), layout=((2, 2, 4, 8), (64, 32, 1, 4)), names=("wm", "wn", "warp", "lane")
# SYNC1:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                with Mesh(
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1:                ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                    with [[MESH1]][:64] as scope_2_2:
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH2]][:32] as scope_4_2:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH3]][:64] as scope_2_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH4]][:32] as scope_4_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                for k in range(0, 128, 32):
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_wait(n=1)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.sync([[MESH0]])
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    if k + 64 < 128:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        ) as [[MESH5:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with [[MESH5]][:64] as scope_2_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        ) as [[MESH6:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with [[MESH6]][:32] as scope_4_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.tiled_mma({{.*}}

"""FourWarps staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

BK = 32


def four_warps(K, lhs_slots=1, rhs_slots=1):
    @module(
        entry="gemm",
        target=cuda.Target("nvidia.rtx_6000_ada"),
        topologies=(Topology("cta", 1), Topology("thread", 128)),
    )
    class FourWarps:
        @func
        def gemm(
            a: Tensor[(64, K), "fp8e4m3"],
            b: Tensor[(K, 32), "fp8e4m3", ((K, 32), (1, K))],
        ) -> Tensor[(64, 32), "f32", "umat"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(
                    ("thread",), layout=((2, 2, 4, 8), (64, 32, 1, 4)), names=("wm", "wn", "warp", "lane")
                ) as threads:
                    atom = T.cuda.sm89.Mma()
                    acc = tf.zeros(Tensor[
                        (64, 32), "f32",
                        (
                            (2 @ threads.wm, 2, 2, 8 @ threads.lane, 2 @ threads.wn, 2, 4 @ threads.warp, 2),
                            (1024, 256, 64, 8, 512, 128, 2, 1),
                        ),
                        "rmem",
                    ])
                    for k in tf.tile(K, BK):
                        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                            with flat[0:64] as rows:
                                lhs_runs = tf.reshard(
                                    a[:, k],
                                    ShardLayout(layout=Layout((64, BK), (K, 1)), attrs=(S(0),), mesh=rows),
                                )
                                lhs_stage = tf.empty(
                                    Tensor[
                                        (64, BK), "fp8e4m3",
                                        ShardLayout(layout=Layout((64, BK), (BK, 1)), attrs=(S(0),), mesh=rows),
                                        "smem",
                                    ],
                                    buffers=lhs_slots,
                                )
                                lhs = tf.schedule((lhs_runs, lhs_stage), op=T.copy_async())
                        lhs = tf.reshard(lhs, (64, BK))
                        lhs_frag_dst = tf.empty(
                            Tensor[
                                (64, BK), "fp8e4m3",
                                (
                                    (2 @ threads.wm, 2, 2, 8 @ threads.lane, 2, 4 @ threads.warp, 4),
                                    (1024, 512, 256, 32, 16, 4, 1),
                                ),
                                "rmem",
                            ]
                        )
                        lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.copy())
                        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                            with flat[0:32] as columns:
                                rhs_runs = tf.reshard(
                                    b[k, :],
                                    ShardLayout(layout=Layout((BK, 32), (1, K)), attrs=(S(1),), mesh=columns),
                                )
                                rhs_stage = tf.empty(
                                    Tensor[
                                        (BK, 32), "fp8e4m3",
                                        ShardLayout(layout=Layout((BK, 32), (1, BK)), attrs=(S(1),), mesh=columns),
                                        "smem",
                                    ],
                                    buffers=rhs_slots,
                                )
                                rhs = tf.schedule((rhs_runs, rhs_stage), op=T.copy_async())
                        rhs = tf.reshard(rhs, ((BK, 32), (1, BK)))
                        rhs_frag_dst = tf.empty(
                            Tensor[
                                (BK, 32), "fp8e4m3",
                                (
                                    (2, 4 @ threads.warp, 4, 2 @ threads.wn, 2, 8 @ threads.lane),
                                    (128, 32, 8, 512, 256, 1),
                                ),
                                "rmem",
                            ]
                        )
                        rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                        acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=atom))
                    output = tf.zeros(Tensor[(64, 32), "f32"])
                    return tf.insert_slice(output, acc, (0, 0))

    return FourWarps


FourWarps = four_warps(128, 3, 3)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceFourWarps:
    @func
    def run(a: Tensor[(64, 128), "fp8e4m3"], b: Tensor[(128, 32), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))
