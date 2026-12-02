"""Dense FP8 activation scale-layout dataflow with exact RCEIL and SWIZZLE_32_4_4.

SeparateNaturalScale mirrors TorchTitan's two-kernel activation path
(mxfp8_quantize_cuda -> natural gmem scales -> triton_mx_block_rearrange).
DirectBlockedScale performs identical 1x32 RCEIL conversion and emits the permuted
SWIZZLE_32_4_4 [K/128, 32, M/32, 4] scale tensor directly from local ownership.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 128
K = 128
KB = 32
MB = M // 32
BLOCKS = K // KB
GROUPS = BLOCKS // 4
INV_448 = 0.002232142857142857
MIN_E8M0 = 5.877471754111438e-39
INF = float("inf")
NAN = float("nan")
TARGET = cuda.Target("nvidia.b200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))

# Physical SWIZZLE_32_4_4 offset for logical ((m_outer, m_inner), kb):
# flat_index = m_inner * 16 + m_outer * 4 + kb -> strides ((4, 16), 1).
BLOCKED_MAP = Layout(((MB, 32), BLOCKS), ((4, 16), 1))
BLOCKED_STORAGE = Layout((GROUPS, 32, MB, 4))


@module(entry="quantize_tile", target=TARGET, topologies=TOPOLOGIES)
class LocalActivationQuantizer:
    """Exact 1x32 MXFP8 RCEIL conversion returning local qdata and natural scale bytes."""

    @func
    def quantize_tile(activation_MK: Tensor[(M, K), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            held_dst = tf.empty(
                Tensor[(M, K), "bf16", (MB @ threads.row_group, 32 @ threads.lane, K), "rmem"]
            )
            held_MK = tf.schedule((activation_MK, held_dst), op=T.copy())
            blocks_MBK = tf.reshape(tf.cast(held_MK, "f32"), (M, BLOCKS, KB))
            finite_MBK = tf.where(
                blocks_MBK == blocks_MBK, blocks_MBK, tf.full_like(blocks_MBK, INF)
            )
            amax_MB1 = tf.reduce(finite_MBK, (-1,), True, ReduceKind.ABS_MAX)
            amax_dst = tf.empty(Tensor[(M, BLOCKS, 1), "f32", (M, BLOCKS, 1), "rmem"])
            amax_MB1 = tf.schedule((amax_MB1, amax_dst), op=T.copy())
            descale_MB1 = amax_MB1 * INV_448
            is_inf = descale_MB1 == INF
            is_tiny = descale_MB1 <= MIN_E8M0
            safe_MB1 = tf.where(
                is_tiny,
                tf.full_like(descale_MB1, 1.0),
                tf.where(is_inf, tf.full_like(descale_MB1, 1.0), descale_MB1),
            )
            biased_raw = tf.ceil(tf.log2(safe_MB1) + 127.0)
            biased_MB1 = tf.where(
                is_inf,
                tf.full_like(descale_MB1, 255.0),
                tf.where(
                    biased_raw >= 255.0,
                    tf.full_like(descale_MB1, 255.0),
                    tf.where(is_tiny, tf.full_like(descale_MB1, 0.0), biased_raw),
                ),
            )
            recip_MB1 = tf.where(
                biased_MB1 == 255.0,
                tf.full_like(descale_MB1, NAN),
                tf.where(
                    biased_MB1 == 254.0,
                    tf.full_like(descale_MB1, MIN_E8M0),
                    tf.exp2(127.0 - biased_MB1),
                ),
            )
            q_MBK = tf.cast(blocks_MBK * recip_MB1, "fp8e4m3")
            scale_u8_MB = tf.reshape(tf.cast(biased_MB1, "u8"), (M, BLOCKS))
            return tf.reshape(q_MBK, (M, K)), scale_u8_MB


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class SeparateNaturalScale:
    """Baseline two-stage path: materialize natural [M, K/32] scales in gmem, reload, swizzle."""

    quantizer = LocalActivationQuantizer

    @func
    def write_natural(scale_local: Tensor[(M, BLOCKS), "u8", "rmem"]):
        natural = tf.empty(Tensor[(M, BLOCKS), "u8"])
        return tf.insert_slice(natural, scale_local, (0, 0))

    @func
    def run(activation_MK: Tensor[(M, K), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            q_local, scale_local = quantizer(activation_MK)  # noqa: F821
            scale_natural = write_natural(scale_local)  # noqa: F821
            with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
                nat_dst = tf.empty(
                    Tensor[(M, BLOCKS), "u8", (MB @ threads.row_group, 32 @ threads.lane, BLOCKS), "rmem"]
                )
                nat_rmem = tf.schedule((scale_natural, nat_dst), op=T.copy())
                scale_blocked = tf.transpose(
                    tf.reshape(nat_rmem, (MB, GROUPS, 32, 4)),
                    perm=(1, 2, 0, 3),
                )
                q_gmem = tf.insert_slice(tf.empty(Tensor[(M, K), "fp8e4m3"]), q_local, (0, 0))
                blocked_gmem = tf.insert_slice(
                    tf.empty(Tensor[(GROUPS, 32, MB, 4), "u8"]),
                    scale_blocked,
                    (0, 0, 0, 0),
                )
            return q_gmem, blocked_gmem


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class DirectBlockedScale:
    """Proposed fused path: permute scales to SWIZZLE_32_4_4 locally without natural gmem IO."""

    quantizer = LocalActivationQuantizer

    @func
    def run(activation_MK: Tensor[(M, K), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            q_local, scale_local = quantizer(activation_MK)  # noqa: F821
            with Mesh(("thread",), (4, 32), ("row_group", "lane")):
                permuted = tf.reshard(scale_local, BLOCKED_MAP)
                scale_blocked = tf.bitcast(permuted, BLOCKED_STORAGE)
                q_gmem = tf.insert_slice(tf.empty(Tensor[(M, K), "fp8e4m3"]), q_local, (0, 0))
                blocked_gmem = tf.insert_slice(
                    tf.empty(Tensor[(GROUPS, 32, MB, 4), "u8"]),
                    scale_blocked,
                    (0, 0, 0, 0),
                )
            return q_gmem, blocked_gmem
