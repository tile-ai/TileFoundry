# RUN: analyze %s:Gemm_MK_NN64x128x32_w1x132.gemm --cli-source %s:Gemm_MK_NN64x128x32_w1x132.gemm | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:Gemm_MNK_NN128.gemm --cli-source %s:Gemm_MNK_NN128.gemm | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:Gemm_MNK_NN128x128x64_w12x11_k16384.gemm --cli-source %s:Gemm_MNK_NN128x128x64_w12x11_k16384.gemm | filecheck %s --check-prefix=CASE2
# RUN: analyze %s:Gemm_MNK_NN128x128x64_w12x11_k4096.gemm --cli-source %s:Gemm_MNK_NN128x128x64_w12x11_k4096.gemm | filecheck %s --check-prefix=CASE3
# RUN: analyze %s:Gemm_MNK_NN64.gemm --cli-source %s:Gemm_MNK_NN64.gemm | filecheck %s --check-prefix=CASE4
# RUN: analyze %s:Gemm_MNK_NN64x128x32_w11x12.gemm --cli-source %s:Gemm_MNK_NN64x128x32_w11x12.gemm | filecheck %s --check-prefix=CASE5
# RUN: analyze %s:Gemm_MNK_NN64x128x32_w12x11.gemm | filecheck %s --check-prefix=CASE6
# RUN: analyze %s:Gemm_MNK_NT128x128x64_w17x8.gemm --cli-source %s:Gemm_MNK_NT128x128x64_w17x8.gemm | filecheck %s --check-prefix=CASE7

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "footprint": {
# CASE0: "buffers": {
# CASE0: "a": {
# CASE0: "gmem": {
# CASE0: "logical": 4096,
# CASE0: }
# CASE0: },
# CASE0: "b": {
# CASE0: "gmem": {
# CASE0: "logical": 1081344,
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 3244032,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 49152,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 12288,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: "traffic": {
# CASE0: "gmem": {
# CASE0: "total": {
# CASE0: "read": 428212224,
# CASE0: "write": 0{{$}}
# CASE0: }
# CASE0: },
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "footprint": {
# CASE1: "buffers": {
# CASE1: "a": {
# CASE1: "gmem": {
# CASE1: "logical": 32768,
# CASE1: }
# CASE1: },
# CASE1: "b": {
# CASE1: "gmem": {
# CASE1: "logical": 32768,
# CASE1: }
# CASE1: }
# CASE1: },
# CASE1: },
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 131072,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 98304,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "smem",
# CASE1-NEXT: "peak_bytes": 65536,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: "traffic": {
# CASE1: "gmem": {
# CASE1: "total": {
# CASE1: "read": 262144,
# CASE1: "write": 0{{$}}
# CASE1: }
# CASE1: },
# CASE1: }
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "functions": [
# CASE2: {
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 268435456,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 98304,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "smem",
# CASE2-NEXT: "peak_bytes": 32768,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

# CASE3: "allocation_over_bound": [],
# CASE3: "functions": [
# CASE3: {
# CASE3: "function_records": {
# CASE3: "memory": {
# CASE3: "footprint": {
# CASE3: "buffers": {
# CASE3: "a": {
# CASE3: "gmem": {
# CASE3: "logical": 196608,
# CASE3: }
# CASE3: },
# CASE3: "b": {
# CASE3: "gmem": {
# CASE3: "logical": 180224,
# CASE3: }
# CASE3: }
# CASE3: },
# CASE3: },
# CASE3: "peaks": [
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "gmem",
# CASE3-NEXT: "peak_bytes": 67108864,
# CASE3: },
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "rmem",
# CASE3-NEXT: "peak_bytes": 98304,
# CASE3: },
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "smem",
# CASE3-NEXT: "peak_bytes": 32768,
# CASE3: }
# CASE3-NOT: "memory_level":
# CASE3: ],
# CASE3: "reuse_windows": [
# CASE3: {
# CASE3: "buffer": "b",
# CASE3: "fits": true,
# CASE3: "holds_bytes": 46137344,
# CASE3: "reuse_bytes": 1174405120,
# CASE3: "space": "cta.x",
# CASE3: "time": "mi"
# CASE3: },
# CASE3: {
# CASE3: "buffer": "a",
# CASE3: "fits": true,
# CASE3: "holds_bytes": 24117248,
# CASE3: "reuse_bytes": 402653184,
# CASE3: "space": "cta.y",
# CASE3: "time": "ni"
# CASE3: }
# CASE3: ],
# CASE3: },
# CASE3: },
# CASE3: }
# CASE3: ],

# CASE4: "allocation_over_bound": [],
# CASE4: "functions": [
# CASE4: {
# CASE4: "function_records": {
# CASE4: "memory": {
# CASE4: "footprint": {
# CASE4: "buffers": {
# CASE4: "a": {
# CASE4: "gmem": {
# CASE4: "logical": 8192,
# CASE4: }
# CASE4: },
# CASE4: "b": {
# CASE4: "gmem": {
# CASE4: "logical": 8192,
# CASE4: }
# CASE4: }
# CASE4: },
# CASE4: },
# CASE4: "peaks": [
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "gmem",
# CASE4-NEXT: "peak_bytes": 131072,
# CASE4: },
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "rmem",
# CASE4-NEXT: "peak_bytes": 24576,
# CASE4: },
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "smem",
# CASE4-NEXT: "peak_bytes": 16384,
# CASE4: }
# CASE4-NOT: "memory_level":
# CASE4: ],
# CASE4: "traffic": {
# CASE4: "gmem": {
# CASE4: "total": {
# CASE4: "read": 524288,
# CASE4: "write": 0{{$}}
# CASE4: }
# CASE4: },
# CASE4: }
# CASE4: },
# CASE4: },
# CASE4: }
# CASE4: ],

# CASE5: "allocation_over_bound": [],
# CASE5: "functions": [
# CASE5: {
# CASE5: "function_records": {
# CASE5: "memory": {
# CASE5: "footprint": {
# CASE5: "buffers": {
# CASE5: "a": {
# CASE5: "gmem": {
# CASE5: "logical": 45056,
# CASE5: }
# CASE5: },
# CASE5: "b": {
# CASE5: "gmem": {
# CASE5: "logical": 98304,
# CASE5: }
# CASE5: }
# CASE5: },
# CASE5: },
# CASE5: "peaks": [
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "gmem",
# CASE5-NEXT: "peak_bytes": 3244032,
# CASE5: },
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "rmem",
# CASE5-NEXT: "peak_bytes": 49152,
# CASE5: },
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "smem",
# CASE5-NEXT: "peak_bytes": 12288,
# CASE5: }
# CASE5-NOT: "memory_level":
# CASE5: ],
# CASE5: "traffic": {
# CASE5: "gmem": {
# CASE5: "total": {
# CASE5: "read": 428212224,
# CASE5: "write": 0{{$}}
# CASE5: }
# CASE5: },
# CASE5: }
# CASE5: },
# CASE5: },
# CASE5: }
# CASE5: ],

# CASE6: "allocation_over_bound": [],
# CASE6: "functions": [
# CASE6: {
# CASE6: "function_records": {
# CASE6: "memory": {
# CASE6: "footprint": {
# CASE6: "buffers": {
# CASE6: "a": {
# CASE6: "gmem": {
# CASE6: "logical": 49152,
# CASE6: }
# CASE6: },
# CASE6: "b": {
# CASE6: "gmem": {
# CASE6: "logical": 90112,
# CASE6: }
# CASE6: }
# CASE6: },
# CASE6: },
# CASE6: "peaks": [
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "gmem",
# CASE6-NEXT: "peak_bytes": 3244032,
# CASE6: },
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "rmem",
# CASE6-NEXT: "peak_bytes": 49152,
# CASE6: },
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "smem",
# CASE6-NEXT: "peak_bytes": 12288,
# CASE6: }
# CASE6-NOT: "memory_level":
# CASE6: ],
# CASE6: "traffic": {
# CASE6: "gmem": {
# CASE6: "total": {
# CASE6: "read": 428212224,
# CASE6: "write": 0{{$}}
# CASE6: }
# CASE6: },
# CASE6: }
# CASE6: },
# CASE6: },
# CASE6: }
# CASE6: ],

# CASE7: "allocation_over_bound": [],
# CASE7: "functions": [
# CASE7: {
# CASE7: "function_records": {
# CASE7: "memory": {
# CASE7: "footprint": {
# CASE7: "buffers": {
# CASE7: "a": {
# CASE7: "gmem": {
# CASE7: "logical": 278528,
# CASE7: }
# CASE7: },
# CASE7: "b": {
# CASE7: "gmem": {
# CASE7: "logical": 131072,
# CASE7: }
# CASE7: }
# CASE7: },
# CASE7: },
# CASE7: "peaks": [
# CASE7: {
# CASE7-NOT: "memory_level":
# CASE7: "memory_level": "gmem",
# CASE7-NEXT: "peak_bytes": 52428800,
# CASE7: },
# CASE7: {
# CASE7-NOT: "memory_level":
# CASE7: "memory_level": "rmem",
# CASE7-NEXT: "peak_bytes": 98304,
# CASE7: },
# CASE7: {
# CASE7-NOT: "memory_level":
# CASE7: "memory_level": "smem",
# CASE7-NEXT: "peak_bytes": 32768,
# CASE7: }
# CASE7-NOT: "memory_level":
# CASE7: ],
# CASE7: "reuse_windows": [
# CASE7: {
# CASE7: "buffer": "b",
# CASE7: "fits": true,
# CASE7: "holds_bytes": 409600,
# CASE7: "reuse_bytes": 2097152,
# CASE7: "space": "cta.x",
# CASE7: "time": ""
# CASE7: },
# CASE7: {
# CASE7: "buffer": "a",
# CASE7: "fits": true,
# CASE7: "holds_bytes": 409600,
# CASE7: "reuse_bytes": 1949696,
# CASE7: "space": "cta.y",
# CASE7: "time": ""
# CASE7: }
# CASE7: ],
# CASE7: },
# CASE7: },
# CASE7: }
# CASE7: ],

"""Dense BF16 GEMM schedules with hand-checkable first-iteration footprints."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")

TILE_M = 256
TILE_N = 256
TILE_K = 128

WAVE_C = 132
WAVE_G = 12
WAVE_OTHER = 11
WAVE_BM = 64
WAVE_BN = 128
WAVE_BK = 32
WAVE_M = 132 * WAVE_BM
WAVE_N = 132 * WAVE_BN
WAVE_K = 64

RESIDENT_M = 4096
RESIDENT_N = 4096
RESIDENT_BM = 128
RESIDENT_BN = 128
RESIDENT_BK = 64
RESIDENT_X = 12
RESIDENT_Y = 11
RESIDENT_K_FITS = 4096
RESIDENT_K_OVER = 16384

DEEPGEMM_X = 17
DEEPGEMM_Y = 8
DEEPGEMM_M = DEEPGEMM_X * RESIDENT_BM
DEEPGEMM_N = DEEPGEMM_Y * RESIDENT_BN
DEEPGEMM_K = 8192


@module(entry="gemm", target=_H200, topologies=(Topology("cta", 1),))
class Gemm_MNK_NN64:
    """A 64-square tile reaches two 64-square bf16 operand tiles.

    One K iteration reaches ``2 * 64 * 64 * 2 = 16384 B``. The full schedule
    reloads operands across the M/N tile loops, giving a different traffic
    total from the 128-square schedule below.
    """

    @func
    def gemm(a: Tensor[(TILE_M, TILE_K), "bf16"], b: Tensor[(TILE_K, TILE_N), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            result = tf.zeros(Tensor[(64, 64), "bf16", (64, 64), "rmem"])
            for m in tf.tile(TILE_M, 64):
                for n in tf.tile(TILE_N, 64):
                    for k in tf.tile(TILE_K, 64):
                        lhs = tf.reshard(a[m, k], (64, 64), "smem")
                        rhs = tf.reshard(b[k, n], (64, 64), "smem")
                        result = tf.reshard(tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"), (64, 64), "rmem")
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", 1),))
class Gemm_MNK_NN128:
    """A 128-square tile reaches two 128-square bf16 operand tiles.

    One K iteration reaches ``2 * 128 * 128 * 2 = 65536 B``, four times the
    64-square footprint, while the larger tiles change whole-Function traffic.
    """

    @func
    def gemm(a: Tensor[(TILE_M, TILE_K), "bf16"], b: Tensor[(TILE_K, TILE_N), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            result = tf.zeros(Tensor[(128, 128), "bf16", (128, 128), "rmem"])
            for m in tf.tile(TILE_M, 128):
                for n in tf.tile(TILE_N, 128):
                    for k in tf.tile(TILE_K, 128):
                        lhs = tf.reshard(a[m, k], (128, 128), "smem")
                        rhs = tf.reshard(b[k, n], (128, 128), "smem")
                        result = tf.reshard(tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"), (128, 128), "rmem")
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", WAVE_C),))
class Gemm_MK_NN64x128x32_w1x132:
    """A row-major wave reuses A once and takes 132 distinct B tiles.

    The first K iteration reaches
    ``(1 * 64 + 132 * 128) * 32 * 2 = 1085440 B``.
    """

    @func
    def gemm(a: Tensor[(WAVE_M, WAVE_K), "bf16"], b: Tensor[(WAVE_K, WAVE_N), "bf16"]):
        with Mesh(("cta",), layout=(1, WAVE_C), names=("x", "y")) as cta:
            result = tf.zeros(Tensor[(WAVE_BM, WAVE_BN), "bf16", (WAVE_BM, WAVE_BN), "rmem"])
            b_columns = tf.reshape(b, (WAVE_K, WAVE_C, WAVE_BN))
            for yi in range(cta.y, WAVE_C, WAVE_C):
                for mi in tf.tile(WAVE_M, WAVE_BM):
                    for ki in tf.tile(WAVE_K, WAVE_BK):
                        lhs = tf.reshard(a[mi, ki], (WAVE_BM, WAVE_BK), "smem")
                        rhs = tf.reshard(
                            b_columns[ki, yi, :], (WAVE_BK, WAVE_BN), "smem"
                        )
                        result = tf.reshard(
                            tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"), (WAVE_BM, WAVE_BN), "rmem"
                        )
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", WAVE_C),))
class Gemm_MNK_NN64x128x32_w11x12:
    """DeepGEMM's reuse-A candidate has 11 A tiles and 12 B tiles.

    The first K iteration reaches
    ``(ceil(132 / 12) * 64 + 12 * 128) * 32 * 2 = 143360 B``.
    Each CTA still covers an equal chunk of the same dense GEMM as reuse-B.
    """

    @func
    def gemm(a: Tensor[(WAVE_M, WAVE_K), "bf16"], b: Tensor[(WAVE_K, WAVE_N), "bf16"]):
        with Mesh(
            ("cta",),
            layout=(WAVE_OTHER, WAVE_G),
            names=("x", "y"),
        ) as cta:
            result = tf.zeros(Tensor[(WAVE_BM, WAVE_BN), "bf16", (WAVE_BM, WAVE_BN) @ {cta.y @ V()}, "rmem"])
            a_groups = tf.reshape(a, (WAVE_OTHER, WAVE_M // WAVE_OTHER, WAVE_K))
            b_groups = tf.reshape(b, (WAVE_K, WAVE_G, WAVE_N // WAVE_G))
            for xi in range(cta.x, WAVE_OTHER, WAVE_OTHER):
                for yi in range(cta.y, WAVE_G, WAVE_G):
                    for mi in tf.tile(WAVE_M // WAVE_OTHER, WAVE_BM):
                        for ni in tf.tile(WAVE_N // WAVE_G, WAVE_BN):
                            for ki in tf.tile(WAVE_K, WAVE_BK):
                                lhs = tf.reshard(
                                    a_groups[xi, mi, ki],
                                    (WAVE_BM, WAVE_BK),
                                    "smem",
                                )
                                rhs = tf.reshard(
                                    b_groups[ki, yi, ni],
                                    (WAVE_BK, WAVE_BN),
                                    "smem",
                                )
                                result = tf.reshard(
                                    tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"),
                                    (WAVE_BM, WAVE_BN),
                                    "rmem",
                                )
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", WAVE_C),))
class Gemm_MNK_NN64x128x32_w12x11:
    """DeepGEMM's reuse-B candidate has 12 A tiles and 11 B tiles.

    The first K iteration reaches
    ``(12 * 64 + ceil(132 / 12) * 128) * 32 * 2 = 139264 B``.
    This is the smaller of the two official scheduler candidates.
    """

    @func
    def gemm(a: Tensor[(WAVE_M, WAVE_K), "bf16"], b: Tensor[(WAVE_K, WAVE_N), "bf16"]):
        with Mesh(
            ("cta",),
            layout=(WAVE_G, WAVE_OTHER),
            names=("x", "y"),
        ) as cta:
            result = tf.zeros(Tensor[(WAVE_BM, WAVE_BN), "bf16", (WAVE_BM, WAVE_BN) @ {cta.y @ V()}, "rmem"])
            a_groups = tf.reshape(a, (WAVE_G, WAVE_M // WAVE_G, WAVE_K))
            b_groups = tf.reshape(b, (WAVE_K, WAVE_OTHER, WAVE_N // WAVE_OTHER))
            for xi in range(cta.x, WAVE_G, WAVE_G):
                for yi in range(cta.y, WAVE_OTHER, WAVE_OTHER):
                    for mi in tf.tile(WAVE_M // WAVE_G, WAVE_BM):
                        for ni in tf.tile(WAVE_N // WAVE_OTHER, WAVE_BN):
                            for ki in tf.tile(WAVE_K, WAVE_BK):
                                lhs = tf.reshard(
                                    a_groups[xi, mi, ki],
                                    (WAVE_BM, WAVE_BK),
                                    "smem",
                                )
                                rhs = tf.reshard(
                                    b_groups[ki, yi, ni],
                                    (WAVE_BK, WAVE_BN),
                                    "smem",
                                )
                                result = tf.reshard(
                                    tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"),
                                    (WAVE_BM, WAVE_BN),
                                    "rmem",
                                )
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", RESIDENT_X * RESIDENT_Y),))
class Gemm_MNK_NN128x128x64_w12x11_k4096:
    """A persistent wave gives A and B distinct nested reuse windows.

    One panel is ``128 * 4096 * 2 = 1048576 B``. A's inner ``ni`` window holds
    12 A panels and 11 B panels: ``(12 + 11) MB = 24117248 B`` (48.2% of the
    50000000 B L2), and saves ``(3 * 11 - 1) * 12 MB = 402653184 B``. B's
    outer ``mi`` window contains the full nested ``ni`` sweep, so it holds 12 A
    panels plus all 32 B panels: ``(12 + 32) MB = 46137344 B`` (92.3%), and
    saves ``(3 * 12 - 1) * 32 MB = 1174405120 B``.
    """

    @func
    def gemm(
        a: Tensor[(RESIDENT_M, RESIDENT_K_FITS), "bf16"],
        b: Tensor[(RESIDENT_K_FITS, RESIDENT_N), "bf16"],
    ):
        with Mesh(
            ("cta",),
            layout=(RESIDENT_X, RESIDENT_Y),
            names=("x", "y"),
        ) as cta:
            result = tf.zeros(
                Tensor[
                    (RESIDENT_BM, RESIDENT_BN),
                    "bf16",
                    (RESIDENT_BM, RESIDENT_BN) @ {cta.y @ V()},
                    "rmem",
                ]
            )
            for mi in range(
                cta.x * RESIDENT_BM,
                RESIDENT_M,
                RESIDENT_X * RESIDENT_BM,
            ):
                for ni in range(
                    cta.y * RESIDENT_BN,
                    RESIDENT_N,
                    RESIDENT_Y * RESIDENT_BN,
                ):
                    for ki in tf.tile(RESIDENT_K_FITS, RESIDENT_BK):
                        lhs = tf.reshard(
                            a[mi : mi + RESIDENT_BM, ki],
                            (RESIDENT_BM, RESIDENT_BK),
                            "smem",
                        )
                        rhs = tf.reshard(
                            b[ki, ni : ni + RESIDENT_BN],
                            (RESIDENT_BK, RESIDENT_BN),
                            "smem",
                        )
                        result = tf.reshard(
                            tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"),
                            (RESIDENT_BM, RESIDENT_BN),
                            "rmem",
                        )
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", RESIDENT_X * RESIDENT_Y),))
class Gemm_MNK_NN128x128x64_w12x11_k16384:
    """The same persistent wave exceeds L2 when K grows to 16384.

    One panel is ``128 * 16384 * 2 = 4194304 B``. A's inner ``ni`` window
    holds ``(12 + 11) * 4 MB = 96468992 B`` (92 MB), and saves
    ``(3 * 11 - 1) * 48 MB = 1610612736 B``. B's outer ``mi`` window holds
    ``48 MB + 128 MB = 184549376 B`` (176 MB), and saves
    ``(3 * 12 - 1) * 128 MB = 4697620480 B``. Both exceed the 50000000 B L2,
    so the two distinct windows each state one finding.
    """

    @func
    def gemm(
        a: Tensor[(RESIDENT_M, RESIDENT_K_OVER), "bf16"],
        b: Tensor[(RESIDENT_K_OVER, RESIDENT_N), "bf16"],
    ):
        with Mesh(
            ("cta",),
            layout=(RESIDENT_X, RESIDENT_Y),
            names=("x", "y"),
        ) as cta:
            result = tf.zeros(
                Tensor[
                    (RESIDENT_BM, RESIDENT_BN),
                    "bf16",
                    (RESIDENT_BM, RESIDENT_BN) @ {cta.y @ V()},
                    "rmem",
                ]
            )
            for mi in range(
                cta.x * RESIDENT_BM,
                RESIDENT_M,
                RESIDENT_X * RESIDENT_BM,
            ):
                for ni in range(
                    cta.y * RESIDENT_BN,
                    RESIDENT_N,
                    RESIDENT_Y * RESIDENT_BN,
                ):
                    for ki in tf.tile(RESIDENT_K_OVER, RESIDENT_BK):
                        lhs = tf.reshard(
                            a[mi : mi + RESIDENT_BM, ki],
                            (RESIDENT_BM, RESIDENT_BK),
                            "smem",
                        )
                        rhs = tf.reshard(
                            b[ki, ni : ni + RESIDENT_BN],
                            (RESIDENT_BK, RESIDENT_BN),
                            "smem",
                        )
                        result = tf.reshard(
                            tf.cast(tf.matmul(lhs, rhs, out_dtype="f32"), "bf16"),
                            (RESIDENT_BM, RESIDENT_BN),
                            "rmem",
                        )
            return result


@module(entry="gemm", target=_H200, topologies=(Topology("cta", DEEPGEMM_X * DEEPGEMM_Y),))
class Gemm_MNK_NT128x128x64_w17x8:
    """Write DeepGEMM's 132-SM block-index decode as a two-axis mesh.

    For 128-square output tiles, candidates 8 and 16 both have usage 3200, so
    DeepGEMM chooses the first. One 132-CTA wave covers ``ceil(132 / 8) = 17``
    M blocks and all 8 N blocks: the first 132 positions of this ``(17, 8)``
    mesh. Its space-only window is one near-lockstep K iteration and holds
    ``(17 + 8) * 128 * 64 * 2 = 409600 B`` (400.00 KB). This proves the same
    tile set as DeepGEMM's rasterization; its ``usage`` chooses a group size,
    not a cache-capacity estimate.
    """

    @func
    def gemm(
        a: Tensor[(DEEPGEMM_M, DEEPGEMM_K), "bf16"],
        b: Tensor[(DEEPGEMM_N, DEEPGEMM_K), "bf16"],
    ):
        with Mesh(
            ("cta",),
            layout=(DEEPGEMM_X, DEEPGEMM_Y),
            names=("x", "y"),
        ) as cta:
            result = tf.zeros(
                Tensor[
                    (RESIDENT_BM, RESIDENT_BN),
                    "bf16",
                    (RESIDENT_BM, RESIDENT_BN) @ {cta.y @ V()},
                    "rmem",
                ]
            )
            for mi in range(
                cta.x * (DEEPGEMM_M // DEEPGEMM_X),
                (cta.x + 1) * (DEEPGEMM_M // DEEPGEMM_X),
                RESIDENT_BM,
            ):
                for ni in range(
                    cta.y * (DEEPGEMM_N // DEEPGEMM_Y),
                    (cta.y + 1) * (DEEPGEMM_N // DEEPGEMM_Y),
                    RESIDENT_BN,
                ):
                    for ki in tf.tile(DEEPGEMM_K, RESIDENT_BK):
                        lhs = tf.reshard(
                            a[mi : mi + RESIDENT_BM, ki],
                            (RESIDENT_BM, RESIDENT_BK),
                            "smem",
                        )
                        rhs = tf.reshard(
                            b[ni : ni + RESIDENT_BN, ki],
                            (RESIDENT_BN, RESIDENT_BK),
                            "smem",
                        )
                        result = tf.reshard(
                            tf.cast(tf.matmul(lhs, rhs, b_layout="NK", out_dtype="f32"), "bf16"),
                            (RESIDENT_BM, RESIDENT_BN),
                            "rmem",
                        )
            return result


__all__ = [
    "Gemm_MK_NN64x128x32_w1x132",
    "Gemm_MNK_NN128",
    "Gemm_MNK_NN128x128x64_w12x11_k4096",
    "Gemm_MNK_NN128x128x64_w12x11_k16384",
    "Gemm_MNK_NN64",
    "Gemm_MNK_NN64x128x32_w11x12",
    "Gemm_MNK_NN64x128x32_w12x11",
    "Gemm_MNK_NT128x128x64_w17x8",
    "WAVE_BK",
    "WAVE_BM",
    "WAVE_BN",
    "WAVE_C",
    "WAVE_G",
    "WAVE_OTHER",
]
