"""SiTU-GLU + MXFP8 forward fusion and three-way forward/backward co-design in HIR.

Models Kimi K3's SiTU-GLU activation (beta_1 = 4, beta_2 = 25) evaluated in FP32
with one BF16 landing, paired with exact 1x32 RCEIL MXFP8 conversion:
1. Forward-only fusion: SeparateSituMxfp8 vs. FusedSituMxfp8.
2. Full fwd+bwd co-design for W13 -> SiTU-GLU -> W2 (plus SonicMoE router-prob dot):
   - BaselineBf16SaveStep: materialize BF16 SiTU output in gmem, save BF16 SiTU +
     (gate, up), reload BF16 SiTU in backward for 32x1 columnwise W2-wgrad MXFP8.
   - FusedDualMxfp8SaveStep: keep BF16 SiTU in rmem during forward to emit both 1x32
     rowwise (fprop) and 32x1 columnwise (saved for wgrad) MXFP8 operands.
   - K3RecomputeSituStep: per Kimi K3 Report Section 5.2.2, emit only 1x32 rowwise
     MXFP8 in forward (saving 0 bytes of SiTU output) and recompute FP32 SiTU once
     in backward to simultaneously emit (dgate, dup), 32x1 columnwise MXFP8, and
     SonicMoE's act_output . doutput router-probability gradient reduction.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

R = 128
F = 128
BLOCK = 32
RB = R // BLOCK
FB = F // BLOCK
GROUPS = FB // 4
BETA1 = 4.0
BETA2 = 25.0
INV_448 = 0.002232142857142857
MIN_E8M0 = 5.877471754111438e-39
INF = float("inf")
NAN = float("nan")
TARGET = cuda.Target("nvidia.b200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))

SCALE_MAP = Layout(((RB, 32), FB), ((4, 16), 1))
SCALE_STORAGE = Layout((GROUPS, 32, RB, 4))


@module(entry="quantize_1x32", target=TARGET, topologies=TOPOLOGIES)
class RowwiseMxfp8:
    """Exact 1x32 MXFP8 RCEIL + SWIZZLE_32_4_4 conversion from local BF16 registers."""

    @func
    def quantize_1x32(x_RF: Tensor[(R, F), "bf16", "rmem"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")):
            blocks = tf.reshape(tf.cast(x_RF, "f32"), (R, FB, BLOCK))
            finite = tf.where(blocks == blocks, blocks, tf.full_like(blocks, INF))
            amax = tf.reduce(finite, (-1,), True, ReduceKind.ABS_MAX)
            amax_rmem = tf.reshard(amax, (R, FB, 1), "rmem")
            descale = amax_rmem * INV_448
            is_inf = descale == INF
            is_tiny = descale <= MIN_E8M0
            safe = tf.where(
                is_tiny,
                tf.full_like(descale, 1.0),
                tf.where(is_inf, tf.full_like(descale, 1.0), descale),
            )
            biased_raw = tf.ceil(tf.log2(safe) + 127.0)
            biased = tf.where(
                is_inf,
                tf.full_like(descale, 255.0),
                tf.where(
                    biased_raw >= 255.0,
                    tf.full_like(descale, 255.0),
                    tf.where(is_tiny, tf.full_like(descale, 0.0), biased_raw),
                ),
            )
            recip = tf.where(
                biased == 255.0,
                tf.full_like(descale, NAN),
                tf.where(
                    biased == 254.0,
                    tf.full_like(descale, MIN_E8M0),
                    tf.exp2(127.0 - biased),
                ),
            )
            q_RF = tf.reshape(tf.cast(blocks * recip, "fp8e4m3"), (R, F))
            s_u8 = tf.reshape(tf.cast(biased, "u8"), (R, FB))
            s_blocked = tf.bitcast(tf.reshard(s_u8, SCALE_MAP), SCALE_STORAGE)
            return q_RF, s_blocked


@module(entry="prepare", target=TARGET, topologies=TOPOLOGIES)
class SeparateSituMxfp8:
    """Baseline forward: materialize BF16 SiTU output in gmem before MXFP8 conversion."""

    quant = RowwiseMxfp8

    @func
    def situ_gmem(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            gb = BETA1 * tf.tanh(gf / BETA1) * tf.sigmoid(gf)
            ub = BETA2 * tf.tanh(uf / BETA2)
            y = tf.cast(gb * ub, "bf16")
            return tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), y, (0, 0))

    @func
    def prepare(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            y_gmem = situ_gmem(gate, up)  # noqa: F821
            with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
                y = tf.schedule(
                    (y_gmem, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                    op=T.copy(),
                )
                q_r, s_r = quant(y)  # noqa: F821
                return (
                    tf.insert_slice(tf.empty(Tensor[(R, F), "fp8e4m3"]), q_r, (0, 0)),
                    tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_r, (0, 0, 0, 0)),
                )


@module(entry="prepare", target=TARGET, topologies=TOPOLOGIES)
class FusedSituMxfp8:
    """Proposed forward: keep FP32 SiTU -> BF16 landing in rmem and emit MXFP8 directly."""

    quant = RowwiseMxfp8

    @func
    def prepare(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
                g = tf.schedule(
                    (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                    op=T.copy(),
                )
                u = tf.schedule(
                    (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                    op=T.copy(),
                )
                gf = tf.cast(g, "f32")
                uf = tf.cast(u, "f32")
                gb = BETA1 * tf.tanh(gf / BETA1) * tf.sigmoid(gf)
                ub = BETA2 * tf.tanh(uf / BETA2)
                y = tf.cast(gb * ub, "bf16")
                q_r, s_r = quant(y)  # noqa: F821
                return (
                    tf.insert_slice(tf.empty(Tensor[(R, F), "fp8e4m3"]), q_r, (0, 0)),
                    tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_r, (0, 0, 0, 0)),
                )


@module(entry="step", target=TARGET, topologies=TOPOLOGIES)
class BaselineBf16SaveStep:
    """Co-design A (TorchTitan default): save BF16 SiTU + (gate, up), separate casts."""

    quant_row = RowwiseMxfp8
    quant_col = RowwiseMxfp8

    @func
    def situ_fwd_gmem(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            gb = BETA1 * tf.tanh(gf / BETA1) * tf.sigmoid(gf)
            ub = BETA2 * tf.tanh(uf / BETA2)
            y = tf.cast(gb * ub, "bf16")
            return tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), y, (0, 0))

    @func
    def quant_fwd_gmem(y_gmem: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            y = tf.schedule(
                (y_gmem, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            q_r, s_r = quant_row(y)  # noqa: F821
            return (
                tf.insert_slice(tf.empty(Tensor[(R, F), "fp8e4m3"]), q_r, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_r, (0, 0, 0, 0)),
            )

    @func
    def quant_bwd_col_gmem(y_saved: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            y = tf.schedule(
                (y_saved, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            yt = tf.reshard(tf.transpose(y, (1, 0)), (FB @ threads.row_group, 32 @ threads.lane, R), "rmem")
            q_c, s_c = quant_col(yt)  # noqa: F821
            return (
                tf.insert_slice(tf.empty(Tensor[(F, R), "fp8e4m3"]), q_c, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_c, (0, 0, 0, 0)),
            )

    @func
    def situ_bwd_gmem(
        gate: Tensor[(R, F), "bf16"],
        up: Tensor[(R, F), "bf16"],
        y_saved: Tensor[(R, F), "bf16"],
        dy: Tensor[(R, F), "bf16"],
    ):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            y = tf.schedule(
                (y_saved, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            d = tf.schedule(
                (dy, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            df = tf.cast(d, "f32")
            tg = tf.tanh(gf / BETA1)
            sg = tf.sigmoid(gf)
            tu = tf.tanh(uf / BETA2)
            gb = (tg * BETA1) * sg
            ub = BETA2 * tu
            cot_b = ub * df
            dg_t = ((cot_b * sg) * BETA1) * (1.0 - tg * tg) / BETA1
            dg_s = ((cot_b * (BETA1 * tg)) * (1.0 - sg)) * sg
            dg = tf.cast(dg_t + dg_s, "bf16")
            du = tf.cast(((gb * df) * BETA2) * (1.0 - tu * tu) / BETA2, "bf16")
            prob_dot = tf.reshard(
                tf.reduce(tf.cast(y, "f32") * df, (-1,), True, ReduceKind.SUM),
                (RB @ threads.row_group, 32 @ threads.lane, 1),
                "rmem",
            )
            return (
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), dg, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), du, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, 1), "f32"]), prob_dot, (0, 0)),
            )

    @func
    def step(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"], dy: Tensor[(R, F), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            y_saved = situ_fwd_gmem(gate, up)  # noqa: F821
            q_row, s_row = quant_fwd_gmem(y_saved)  # noqa: F821
            q_col, s_col = quant_bwd_col_gmem(y_saved)  # noqa: F821
            dg, du, prob_dot = situ_bwd_gmem(gate, up, y_saved, dy)  # noqa: F821
            return q_row, s_row, q_col, s_col, dg, du, prob_dot


@module(entry="step", target=TARGET, topologies=TOPOLOGIES)
class FusedDualMxfp8SaveStep:
    """Co-design B (Fused dual MXFP8): emit row+col MXFP8 in forward; save col MXFP8."""

    quant_row = RowwiseMxfp8
    quant_col = RowwiseMxfp8

    @func
    def fused_fwd_dual(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            gb = BETA1 * tf.tanh(gf / BETA1) * tf.sigmoid(gf)
            ub = BETA2 * tf.tanh(uf / BETA2)
            y = tf.cast(gb * ub, "bf16")
            q_r, s_r = quant_row(y)  # noqa: F821
            yt = tf.reshard(tf.transpose(y, (1, 0)), (FB @ threads.row_group, 32 @ threads.lane, R), "rmem")
            q_c, s_c = quant_col(yt)  # noqa: F821
            return (
                tf.insert_slice(tf.empty(Tensor[(R, F), "fp8e4m3"]), q_r, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_r, (0, 0, 0, 0)),
                tf.insert_slice(tf.empty(Tensor[(F, R), "fp8e4m3"]), q_c, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_c, (0, 0, 0, 0)),
            )

    @func
    def fused_bwd_recompute_prob(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"], dy: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            d = tf.schedule(
                (dy, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            df = tf.cast(d, "f32")
            tg = tf.tanh(gf / BETA1)
            sg = tf.sigmoid(gf)
            tu = tf.tanh(uf / BETA2)
            gb = (tg * BETA1) * sg
            ub = BETA2 * tu
            y = tf.cast(gb * ub, "bf16")
            cot_b = ub * df
            dg_t = ((cot_b * sg) * BETA1) * (1.0 - tg * tg) / BETA1
            dg_s = ((cot_b * (BETA1 * tg)) * (1.0 - sg)) * sg
            dg = tf.cast(dg_t + dg_s, "bf16")
            du = tf.cast(((gb * df) * BETA2) * (1.0 - tu * tu) / BETA2, "bf16")
            prob_dot = tf.reshard(
                tf.reduce(tf.cast(y, "f32") * df, (-1,), True, ReduceKind.SUM),
                (RB @ threads.row_group, 32 @ threads.lane, 1),
                "rmem",
            )
            return (
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), dg, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), du, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, 1), "f32"]), prob_dot, (0, 0)),
            )

    @func
    def step(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"], dy: Tensor[(R, F), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            q_row, s_row, q_col, s_col = fused_fwd_dual(gate, up)  # noqa: F821
            dg, du, prob_dot = fused_bwd_recompute_prob(gate, up, dy)  # noqa: F821
            return q_row, s_row, q_col, s_col, dg, du, prob_dot


@module(entry="step", target=TARGET, topologies=TOPOLOGIES)
class K3RecomputeSituStep:
    """Co-design C (Kimi K3 Section 5.2.2): save 0B SiTU; fused bwd recomputes all."""

    quant_row = RowwiseMxfp8
    quant_col = RowwiseMxfp8

    @func
    def fused_fwd_row_only(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            gb = BETA1 * tf.tanh(gf / BETA1) * tf.sigmoid(gf)
            ub = BETA2 * tf.tanh(uf / BETA2)
            y = tf.cast(gb * ub, "bf16")
            q_r, s_r = quant_row(y)  # noqa: F821
            return (
                tf.insert_slice(tf.empty(Tensor[(R, F), "fp8e4m3"]), q_r, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_r, (0, 0, 0, 0)),
            )

    @func
    def fused_bwd_recompute_all(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"], dy: Tensor[(R, F), "bf16"]):
        with Mesh(("thread",), (4, 32), ("row_group", "lane")) as threads:
            g = tf.schedule(
                (gate, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            u = tf.schedule(
                (up, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            d = tf.schedule(
                (dy, tf.empty(Tensor[(R, F), "bf16", (RB @ threads.row_group, 32 @ threads.lane, F), "rmem"])),
                op=T.copy(),
            )
            gf = tf.cast(g, "f32")
            uf = tf.cast(u, "f32")
            df = tf.cast(d, "f32")
            tg = tf.tanh(gf / BETA1)
            sg = tf.sigmoid(gf)
            tu = tf.tanh(uf / BETA2)
            gb = (tg * BETA1) * sg
            ub = BETA2 * tu
            y = tf.cast(gb * ub, "bf16")
            yt = tf.reshard(tf.transpose(y, (1, 0)), (FB @ threads.row_group, 32 @ threads.lane, R), "rmem")
            q_c, s_c = quant_col(yt)  # noqa: F821
            cot_b = ub * df
            dg_t = ((cot_b * sg) * BETA1) * (1.0 - tg * tg) / BETA1
            dg_s = ((cot_b * (BETA1 * tg)) * (1.0 - sg)) * sg
            dg = tf.cast(dg_t + dg_s, "bf16")
            du = tf.cast(((gb * df) * BETA2) * (1.0 - tu * tu) / BETA2, "bf16")
            prob_dot = tf.reshard(
                tf.reduce(tf.cast(y, "f32") * df, (-1,), True, ReduceKind.SUM),
                (RB @ threads.row_group, 32 @ threads.lane, 1),
                "rmem",
            )
            return (
                tf.insert_slice(tf.empty(Tensor[(F, R), "fp8e4m3"]), q_c, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(GROUPS, 32, RB, 4), "u8"]), s_c, (0, 0, 0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), dg, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, F), "bf16"]), du, (0, 0)),
                tf.insert_slice(tf.empty(Tensor[(R, 1), "f32"]), prob_dot, (0, 0)),
            )

    @func
    def step(gate: Tensor[(R, F), "bf16"], up: Tensor[(R, F), "bf16"], dy: Tensor[(R, F), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            q_row, s_row = fused_fwd_row_only(gate, up)  # noqa: F821
            q_col, s_col, dg, du, prob_dot = fused_bwd_recompute_all(gate, up, dy)  # noqa: F821
            return q_row, s_row, q_col, s_col, dg, du, prob_dot
