# RUN: tilefoundry analyze %s:PersistentTileUnionCount %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:PersistentTileUnionCount %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-DAG: $.functions[0].meshes[5].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[5].memory.peaks[1].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 163840

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:PersistentTileUnionCount %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}CopyAsyncTensor dst and CopyAsyncTensor dst reach one global element

"""Persistent split-K work rasterized in groups of 33 across 128 CTAs.

Each CTA writes its K-piece into a separate workspace band. The first wave's
weight tiles exercise the union of mesh-parameter fibers without quantifiers.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 4224
K = 512
N = 2048
BM = 128
BN = 256
BK = 64
STAGES = 2
CTAS = 128
PIECES = 4
GROUP = 33
PIECE_TILES = K // (PIECES * BK)


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS), Topology("thread", 384)),
)
class PersistentTileUnionCount:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(PIECES * M, N), "bf16"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                out = tf.empty(Tensor[(PIECES * M, N), "bf16"])
                for work in range(_cta.block, (M // BM) * (N // BN) * PIECES, CTAS):
                    tile = work // PIECES
                    piece = work % PIECES
                    m = (tile % GROUP) * BM
                    n = (tile // GROUP) * BN
                    with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                        acc = tf.zeros(Tensor[(BM, BN), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 32, 4 @ _compute.lane4, 2,), (16384, 16, 8, 1, 512, 128, 64)) @ {_cta.block @ V()}, "rmem"])

                    for kk in range(PIECE_TILES):
                        k = (piece * PIECE_TILES + kk) * BK
                        with threads[0, :32] as _loader:
                            lhs_ring = tf.empty(
                                Tensor[
                                    (128, 64), "bf16",
                                    (Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3)) @ {_cta.block @ V()},
                                    "smem",
                                ],
                                buffers=STAGES,
                            )
                            lhs = tf.schedule(
                                (a[m:m + BM, k:k + BK], lhs_ring),
                                op=T.copy_async_tensor(),
                            )
                            rhs_ring = tf.empty(
                                Tensor[
                                    (64, 256), "bf16",
                                    (Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3)) @ {_cta.block @ V()},
                                    "smem",
                                ],
                                buffers=STAGES,
                            )
                            rhs = tf.schedule(
                                (b[k:k + BK, n:n + BN], rhs_ring),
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
                                (Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3)) @ {_cta.block @ V()},
                                "smem",
                            ],
                        )
                        staged = tf.schedule((tile_out, staged_dst), op=T.copy())

                    with threads[0, :32] as _storer:
                        tile_dst = tf.empty(Tensor[(128, 256), "bf16", (128, 256)])
                        tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                        out = tf.insert_slice(out, tile, (piece * M + m, n))
                return out
