"""FSDP dual-orientation MXFP8 weight refill: temporary copies vs. direct destination.

Models square 32x32 MXFP8 RCEIL scaling, shared [N, K] FP8-E4M3 qdata, and both
physical SWIZZLE_32_4_4 scale orientations (fprop and dgrad) on SM100.
TemporaryThenCopy mirrors TorchTitan's current fresh-quantize + three-copy refill;
DirectDestination writes directly into caller-supplied FSDP-owned buffers.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = 128
K = 128
BLOCK = 32
NB = N // BLOCK
KB = K // BLOCK
INV_448 = 0.002232142857142857
MIN_E8M0 = 5.877471754111438e-39
INF = float("inf")
NAN = float("nan")
TARGET = cuda.Target("nvidia.b200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))

SCALE_FPROP = Layout(((NB, BLOCK), KB), ((4, 16), 1))
SCALE_DGRAD = Layout(((KB, BLOCK), NB), ((4, 16), 1))
SCALE_STORAGE = Layout((1, 1, 32, 16))
QTYPE = Tensor[(N, K), "fp8e4m3", "gmem"]
STYPE = Tensor[(1, 1, 32, 16), "u8", "gmem"]


@module(entry="refill", target=TARGET, topologies=TOPOLOGIES)
class QuantizedWeight:
    """Shared 32x32 MXFP8 RCEIL quantizer writing into caller-supplied buffers."""

    @func
    def refill(
        weight_NK: Tensor[(N, K), "bf16", "gmem"],
        q_dest_NK: QTYPE,
        fprop_dest: STYPE,
        dgrad_dest: STYPE,
    ):
        with Mesh(("thread",), (32,), ("lane",)):
            held_NK = tf.schedule(
                (weight_NK, tf.empty(Tensor[(N, K), "bf16", "rmem"])),
                op=T.copy(),
            )
            blocks_NPKB = tf.reshape(tf.cast(held_NK, "f32"), (NB, BLOCK, KB, BLOCK))
            finite_or_inf_NPKB = tf.where(
                blocks_NPKB == blocks_NPKB,
                blocks_NPKB,
                tf.full_like(blocks_NPKB, INF),
            )
            amax_NK11 = tf.reduce(finite_or_inf_NPKB, (1, 3), True, ReduceKind.ABS_MAX)
            descale_NK11 = amax_NK11 * INV_448
            is_inf = descale_NK11 == INF
            is_zero = descale_NK11 == 0.0
            is_tiny = descale_NK11 <= MIN_E8M0
            safe_NK11 = tf.where(
                is_tiny,
                tf.full_like(descale_NK11, 1.0),
                tf.where(is_inf, tf.full_like(descale_NK11, 1.0), descale_NK11),
            )
            biased_raw = tf.ceil(tf.log2(safe_NK11) + 127.0)
            biased_NK11 = tf.where(
                is_inf,
                tf.full_like(descale_NK11, 255.0),
                tf.where(
                    biased_raw >= 255.0,
                    tf.full_like(descale_NK11, 255.0),
                    tf.where(is_tiny, tf.full_like(descale_NK11, 0.0), biased_raw),
                ),
            )
            reciprocal_NK11 = tf.where(
                biased_NK11 == 255.0,
                tf.full_like(descale_NK11, NAN),
                tf.where(
                    is_zero,
                    tf.full_like(descale_NK11, 0.0),
                    tf.where(
                        biased_NK11 == 254.0,
                        tf.full_like(descale_NK11, MIN_E8M0),
                        tf.exp2(127.0 - biased_NK11),
                    ),
                ),
            )
            q_NPKB = tf.cast(blocks_NPKB * reciprocal_NK11, "fp8e4m3")
            scale_NK = tf.reshape(tf.cast(biased_NK11, "u8"), (NB, KB))
            fprop_NK = tf.bitcast(
                tf.reshard(
                    tf.repeat_interleave(scale_NK, BLOCK, axis=0), SCALE_FPROP
                ),
                SCALE_STORAGE,
            )
            scale_KN = tf.transpose(scale_NK, (1, 0))
            dgrad_KN = tf.bitcast(
                tf.reshard(
                    tf.repeat_interleave(scale_KN, BLOCK, axis=0), SCALE_DGRAD
                ),
                SCALE_STORAGE,
            )
            q_result_NK = tf.schedule(
                (tf.reshape(q_NPKB, (N, K)), q_dest_NK), op=T.copy()
            )
            return (
                q_result_NK,
                tf.schedule((fprop_NK, fprop_dest), op=T.copy()),
                tf.schedule((dgrad_KN, dgrad_dest), op=T.copy()),
            )


@module(entry="refill", target=TARGET, topologies=TOPOLOGIES)
class TemporaryThenCopy:
    """Baseline FSDP refill: allocate fresh outputs, quantize, then copy three buffers."""

    quantizer = QuantizedWeight

    @func
    def refill(
        weight_NK: Tensor[(N, K), "bf16", "gmem"],
        q_dest_NK: QTYPE,
        fprop_dest: STYPE,
        dgrad_dest: STYPE,
    ):
        with Mesh(("thread",), (32,), ("lane",)):
            q_tmp_NK = tf.empty(QTYPE)
            fprop_tmp = tf.empty(STYPE)
            dgrad_tmp = tf.empty(STYPE)
            q_tmp_NK, fprop_tmp, dgrad_tmp = quantizer(  # noqa: F821
                weight_NK, q_tmp_NK, fprop_tmp, dgrad_tmp
            )
            return (
                tf.insert_slice(q_dest_NK, q_tmp_NK, (0, 0)),
                tf.insert_slice(fprop_dest, fprop_tmp, (0, 0, 0, 0)),
                tf.insert_slice(dgrad_dest, dgrad_tmp, (0, 0, 0, 0)),
            )


@module(entry="refill", target=TARGET, topologies=TOPOLOGIES)
class DirectDestination:
    """Proposed FSDP refill: write qdata and both swizzled scales directly in place."""

    quantizer = QuantizedWeight

    @func
    def refill(
        weight_NK: Tensor[(N, K), "bf16", "gmem"],
        q_dest_NK: QTYPE,
        fprop_dest: STYPE,
        dgrad_dest: STYPE,
    ):
        with Mesh(("thread",), (32,), ("lane",)):
            return quantizer(weight_NK, q_dest_NK, fprop_dest, dgrad_dest)  # noqa: F821
