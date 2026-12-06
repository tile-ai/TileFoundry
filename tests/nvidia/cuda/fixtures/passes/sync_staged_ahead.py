"""``sm89_e4m3_gemm.py`` with A and B staged through three-slot rings, for one and four K slices.

The schedule is the same; only the stage tiles declare ``buffers=3``. The sync plan issues
each slice's copies two slices ahead, so a slice's read waits for one group less than all.
``FourWarps`` is ``sm89_atom_windows.py:FourWarps`` with both rings of three slots.
``MixedSlots`` is that over eight K slices with a four-slot A ring, so each A copy refills the
slot read two slices before.
"""

from tests.nvidia.cuda.fixtures.integration.sm89_atom_windows import four_warps
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 16
N = 8
BK = 32


def _staged(K):
    @module(
        entry="gemm",
        target=cuda.Target("nvidia.rtx_6000_ada"),
        topologies=(Topology("cta", 1), Topology("thread", 32)),
    )
    class StagedGemm:
        @func
        def gemm(
            a: Tensor[(M, K), "fp8e4m3"],
            b: Tensor[(K, N), "fp8e4m3", ((K, N), (1, K))],
        ) -> Tensor[(M, N), "f32", "umat"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as threads:
                    atom = T.cuda.sm89.Mma()
                    acc = tf.zeros(Tensor[
                        (M, N), "f32",
                        ((2, 8 @ threads.lane, 4 @ threads.warp, 2), (64, 8, 2, 1)), "rmem",
                    ])
                    for k in tf.tile(K, BK):
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:M] as rows:
                                lhs_runs = tf.reshard(
                                    a[:, k],
                                    ShardLayout(layout=Layout((M, BK), (K, 1)), attrs=(S(0),), mesh=rows),
                                )
                                lhs_stage = tf.empty(
                                    Tensor[
                                        (M, BK), "fp8e4m3",
                                        ShardLayout(layout=Layout((M, BK), (BK, 1)), attrs=(S(0),), mesh=rows),
                                        "smem",
                                    ],
                                    buffers=3,
                                )
                                lhs = tf.schedule((lhs_runs, lhs_stage), op=T.copy_async())
                        lhs = tf.reshard(lhs, (M, BK))
                        lhs_frag_dst = tf.empty(
                            Tensor[
                                (M, BK), "fp8e4m3",
                                ((2, 8 @ threads.lane, 2, 4 @ threads.warp, 4), (256, 32, 16, 4, 1)),
                                "rmem",
                            ]
                        )
                        lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.copy())
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:N] as columns:
                                rhs_runs = tf.reshard(
                                    b[k, :],
                                    ShardLayout(layout=Layout((BK, N), (1, K)), attrs=(S(1),), mesh=columns),
                                )
                                rhs_stage = tf.empty(
                                    Tensor[
                                        (BK, N), "fp8e4m3",
                                        ShardLayout(layout=Layout((BK, N), (1, BK)), attrs=(S(1),), mesh=columns),
                                        "smem",
                                    ],
                                    buffers=3,
                                )
                                rhs = tf.schedule((rhs_runs, rhs_stage), op=T.copy_async())
                        rhs = tf.reshard(rhs, ((BK, N), (1, BK)))
                        rhs_frag_dst = tf.empty(
                            Tensor[
                                (BK, N), "fp8e4m3",
                                ((2, 4 @ threads.warp, 4, 8 @ threads.lane), (128, 32, 8, 1)),
                                "rmem",
                            ]
                        )
                        rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                        acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=atom))
                    output = tf.zeros(Tensor[(M, N), "f32"])
                    return tf.insert_slice(output, acc, (0, 0))

    return StagedGemm


OneSlice = _staged(32)
FourSlices = _staged(128)
FourWarps = four_warps(128, 3, 3)
MixedSlots = four_warps(256, 4, 3)
