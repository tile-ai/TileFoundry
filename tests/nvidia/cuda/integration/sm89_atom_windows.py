# REQUIRES: sm89
# RUN: roundtrip %s:OneWarp
# RUN: execute %s:OneWarp %s:ReferenceOneWarp
# RUN: execute %s:FourWarps %s:ReferenceFourWarps

"""One accumulator over several SM89 MMA atoms of a warp, staged as ``sm89_e4m3_gemm.py`` does.

Each warp holds its F32 tile, its A fragments and its B fragments as one register tensor each,
so lowering issues every atom on windows of them. ``OneWarp`` is one warp over 2 x 2 atoms.
``FourWarps`` is 2 x 2 such warps: wm splits the rows of A and C, wn the columns of B and C.
``four_warps`` builds it for another K and with rings of A and B slots.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

K = 128
BK = 32


@module(
    entry="gemm",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class OneWarp:
    @func
    def gemm(
        a: Tensor[(32, K), "fp8e4m3"],
        b: Tensor[(K, 16), "fp8e4m3", ((K, 16), (1, K))],
    ) -> Tensor[(32, 16), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as threads:
                atom = T.cuda.sm89.Mma()
                acc = tf.zeros(Tensor[
                    (32, 16), "f32",
                    ((2, 2, 8 @ threads.lane, 2, 4 @ threads.warp, 2), (256, 64, 8, 128, 2, 1)),
                    "rmem",
                ])
                for k in tf.tile(K, BK):
                    with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                        with flat[0:32] as rows:
                            lhs_runs = tf.reshard(
                                a[:, k],
                                ShardLayout(layout=Layout((32, BK), (K, 1)), attrs=(S(0),), mesh=rows),
                            )
                            lhs_stage = tf.empty(
                                Tensor[
                                    (32, BK), "fp8e4m3",
                                    ShardLayout(layout=Layout((32, BK), (BK, 1)), attrs=(S(0),), mesh=rows),
                                    "smem",
                                ]
                            )
                            lhs = tf.schedule((lhs_runs, lhs_stage), op=T.copy_async())
                    lhs = tf.reshard(lhs, (32, BK))
                    lhs_frag_dst = tf.empty(
                        Tensor[
                            (32, BK), "fp8e4m3",
                            ((2, 2, 8 @ threads.lane, 2, 4 @ threads.warp, 4), (512, 256, 32, 16, 4, 1)),
                            "rmem",
                        ]
                    )
                    lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.copy())
                    with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                        with flat[0:16] as columns:
                            rhs_runs = tf.reshard(
                                b[k, :],
                                ShardLayout(layout=Layout((BK, 16), (1, K)), attrs=(S(1),), mesh=columns),
                            )
                            rhs_stage = tf.empty(
                                Tensor[
                                    (BK, 16), "fp8e4m3",
                                    ShardLayout(layout=Layout((BK, 16), (1, BK)), attrs=(S(1),), mesh=columns),
                                    "smem",
                                ]
                            )
                            rhs = tf.schedule((rhs_runs, rhs_stage), op=T.copy_async())
                    rhs = tf.reshard(rhs, ((BK, 16), (1, BK)))
                    rhs_frag_dst = tf.empty(
                        Tensor[
                            (BK, 16), "fp8e4m3",
                            ((2, 4 @ threads.warp, 4, 2, 8 @ threads.lane), (128, 32, 8, 256, 1)),
                            "rmem",
                        ]
                    )
                    rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                    acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=atom))
                output = tf.zeros(Tensor[(32, 16), "f32"])
                return tf.insert_slice(output, acc, (0, 0))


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


FourWarps = four_warps(K)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceOneWarp:
    @func
    def run(a: Tensor[(32, 128), "fp8e4m3"], b: Tensor[(128, 16), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceFourWarps:
    @func
    def run(a: Tensor[(64, 128), "fp8e4m3"], b: Tensor[(128, 32), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))
