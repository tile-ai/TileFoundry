# RUN: tilefoundry analyze %s:FP8_BLOCK_SCALED_GEMM %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 3
# RUN: tilefoundry schedule candidates %s:FP8_BLOCK_SCALED_GEMM %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-DAG: $.functions[0].meshes[5].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[5].memory.peaks[1].peak_bytes = 4
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].peak_bytes = 131584
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 65536
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 131584
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].peak_bytes = 65536
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 65536

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:FP8_BLOCK_SCALED_GEMM %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: evaluate %s:FP8_BLOCK_SCALED_GEMM %s:Reference --rtol 0.0078125

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=65632{{[,)]}}

"""Schedule the block-scaled FP8 GEMM: TMA loads, FP8 WGMMA, per-block scaling.

Each 128-wide K block is staged by TMA: A as a 128 x 128 K-major tile with
128-byte swizzle, B from the K-contiguous view of the (N, K) weight. Two
warpgroups own 64 rows each; one FP8 WGMMA issue reads 32 bytes of K, so a
block is two M groups by four K slices into a fresh f32 block product. Only
then are the block's row and tile scales copied into registers, multiplied in,
and the scaled block added to the f32 accumulator.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

M = 128
N = 128
K = 512
BLOCK = 128
K_BLOCKS = K // BLOCK
N_BLOCKS = N // BLOCK
STAGES = 2


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class FP8_BLOCK_SCALED_GEMM:
    @func
    def gemm(
        a: Tensor[(M, K), "fp8e4m3"],
        b: Tensor[(K, N), "fp8e4m3", ((K, N), (1, K))],
        a_scale: Tensor[(M, K_BLOCKS), "f32"],
        b_scale: Tensor[(K_BLOCKS, N_BLOCKS), "f32"],
    ) -> Tensor[(M, N), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(n=128, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS)

                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 16, 4 @ _compute.lane4, 2,), (8192, 16, 8, 1, 512, 128, 64)), "rmem"])

                for kb in range(K_BLOCKS):
                    with threads[0, :32] as _loader:
                        lhs_ring = tf.empty(
                            Tensor[
                                (128, 128), "fp8e4m3",
                                Layout(((2, 8, 8), (4, 32)), ((8192, 1024, 128), (32, 1))) | Swizzle(3, 4, 3),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        lhs = tf.schedule(
                            (a[:, kb * BLOCK:kb * BLOCK + BLOCK], lhs_ring),
                            op=T.copy_async_tensor(),
                        )
                        rhs_ring = tf.empty(
                            Tensor[
                                (128, 128), "fp8e4m3",
                                Layout(((4, 32), (16, 8)), ((32, 1), (1024, 128))) | Swizzle(3, 4, 3),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        rhs = tf.schedule(
                            (b[kb * BLOCK:kb * BLOCK + BLOCK, :], rhs_ring),
                            op=T.copy_async_tensor(),
                        )

                    with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                        part = tf.zeros(Tensor[(M, N), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 16, 4 @ _compute.lane4, 2,), (8192, 16, 8, 1, 512, 128, 64)), "rmem"])
                        part = tf.schedule(
                            (part, lhs, rhs),
                            op=T.tiled_mma(atom=wgmma),
                            repeat=(2, 1, 4),
                        )
                        row_scale_dst = tf.empty(
                            Tensor[
                                (128, 1), "f32",
                                ((2 @ _compute.group, 8 @ _compute.lane8, 2, 4 @ _compute.warp), (64, 1, 8, 16)),
                                "rmem",
                            ],
                        )
                        row_scale = tf.schedule(
                            (a_scale[:, kb:kb + 1], row_scale_dst), op=T.copy()
                        )
                        tile_scale_dst = tf.empty(
                            Tensor[
                                (1, 1), "f32",
                                (1, 1),
                                "rmem",
                            ],
                        )
                        tile_scale = tf.schedule(
                            (b_scale[kb:kb + 1, :], tile_scale_dst), op=T.copy()
                        )
                        scaled = part * row_scale * tile_scale
                        acc = tf.schedule((acc, scaled, acc), op=T.binary(kind=BinaryKind.ADD))

                output = tf.zeros(Tensor[(M, N), "bf16"])
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result




@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(a: Tensor[(128, 512), "fp8e4m3"], b: Tensor[(512, 128), "fp8e4m3"], a_scale: Tensor[(128, 4), "f32"], b_scale: Tensor[(4, 1), "f32"]):
        acc = tf.zeros(Tensor[(128, 128), "f32"])
        for kb in range(4):
            lhs = tf.cast(a[:, kb * 128:(kb + 1) * 128], dtype="f32")
            rhs = tf.cast(b[kb * 128:(kb + 1) * 128, :], dtype="f32")
            block = tf.matmul(lhs, rhs)
            acc = acc + block * a_scale[:, kb:kb + 1] * b_scale[kb:kb + 1, :]
        return tf.cast(acc, dtype="bf16")
