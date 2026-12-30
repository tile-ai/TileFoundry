# REQUIRES: sm89
# RUN: roundtrip %s:SecondWarpMma
# RUN: execute %s:SecondWarpMma %s:ReferenceSecondWarpMma

"""The SM80 warp MMA of ``schedule/hir/sm80_mma_ldmatrix.py``, for an sm_89 card.

Warp 0 stages A and B in shared memory with ``T.copy_async``, as sm_89 has no TMA. Warp 1
loads A with ``T.ldmatrix`` and B with ``T.copy``, and accumulates in f32. Its accumulator
lies on a slice of a mesh that names the cta and the thread topology and starts at thread 32.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 16
N = 8
K = 32
BK = 16
STAGES = 2


@module(
    entry="gemm",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 64)),
)
class SecondWarpMma:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(2, 32), names=("role", "participant")) as threads:
                warp = T.cuda.sm80.Mma()

                with Mesh(threads[1, :], layout=((4, 8), (1, 4)), names=("warp", "lane")) as _compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2, 8 @ _compute.lane, 4 @ _compute.warp, 2), (64, 8, 2, 1)), "rmem"])

                for k in tf.tile(K, BK):
                    with Mesh(("thread",), layout=(64,), names=("thread",)) as flat:
                        with flat[0:16] as loader:
                            lhs_runs = tf.reshard(
                                a[:, k],
                                ShardLayout(layout=Layout((M, BK), (K, 1)), attrs=(S(0),), mesh=loader),
                            )
                            lhs_ring = tf.empty(
                                Tensor[
                                    (M, BK), "bf16",
                                    ShardLayout(layout=Layout((M, BK), (BK, 1)), attrs=(S(0),), mesh=loader),
                                    "smem",
                                ],
                                buffers=STAGES,
                            )
                            lhs = tf.schedule((lhs_runs, lhs_ring), op=T.copy_async())
                            rhs_runs = tf.reshard(
                                b[k, :],
                                ShardLayout(layout=Layout((BK, N), (N, 1)), attrs=(S(0),), mesh=loader),
                            )
                            rhs_ring = tf.empty(
                                Tensor[
                                    (BK, N), "bf16",
                                    ShardLayout(layout=Layout((BK, N), (N, 1)), attrs=(S(0),), mesh=loader),
                                    "smem",
                                ],
                                buffers=STAGES,
                            )
                            rhs = tf.schedule((rhs_runs, rhs_ring), op=T.copy_async())
                    lhs = tf.reshard(lhs, (M, BK))
                    rhs = tf.reshard(rhs, (BK, N))

                    with Mesh(threads[1, :], layout=((4, 8), (1, 4)), names=("warp", "lane")) as _compute:
                        lhs_frag_dst = tf.empty(
                            Tensor[
                                (M, BK), "bf16",
                                ((2, 8 @ _compute.lane, 2, 4 @ _compute.warp, 2), (128, 16, 8, 2, 1)),
                                "rmem",
                            ],
                        )
                        lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.ldmatrix())
                        rhs_frag_dst = tf.empty(
                            Tensor[
                                (BK, N), "bf16",
                                ((2, 4 @ _compute.warp, 2, 8 @ _compute.lane), (64, 16, 8, 1)),
                                "rmem",
                            ],
                        )
                        rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                        acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=warp))

                output = tf.empty(Tensor[(M, N), "f32"])
                with Mesh(threads[1, :], layout=((4, 8), (1, 4)), names=("warp", "lane")) as _compute:
                    result = tf.insert_slice(output, acc, (0, 0))
                return result


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceSecondWarpMma:
    @func
    def run(a: Tensor[(16, 32), "bf16"], b: Tensor[(32, 8), "bf16"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))
