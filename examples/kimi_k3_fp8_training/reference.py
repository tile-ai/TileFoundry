"""Independent PyTorch bit-level MXFP8 RCEIL, SWIZZLE_32_4_4, SiTU-GLU, and HSDP oracles."""

from __future__ import annotations

import torch

BETA1 = 4.0
BETA2 = 25.0


def mxfp8_rceil_1d(x: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent IEEE-754 bit-manipulation MXFP8 RCEIL oracle along the last axis.

    Matches TorchAO ``to_mx(..., torch.float8_e4m3fn, 32, ScaleCalculationMode.RCEIL)``
    bitwise across all 65,536 BF16 bit patterns (including zero, subnormals, NaN, Inf).
    """
    orig_shape = x.shape
    num_blocks = orig_shape[-1] // block_size
    blocks = x.float().reshape(*orig_shape[:-1], num_blocks, block_size)
    finite_or_inf = torch.where(blocks == blocks, blocks, torch.full_like(blocks, float("inf")))
    amax = finite_or_inf.abs().amax(dim=-1, keepdim=True)
    scale_in = amax * (1.0 / 448.0)
    bits = scale_in.view(torch.int32)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    round_up = torch.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    biased = torch.where(
        exponent != 255,
        exponent + round_up.to(torch.int32),
        torch.full_like(exponent, 255),
    )
    recip = torch.where(
        biased == 255,
        torch.full_like(scale_in, float("nan")),
        torch.where(
            biased == 254,
            torch.full_like(scale_in, 2.0**-127),
            ((254 - biased) << 23).view(torch.float32),
        ),
    )
    qdata = (blocks * recip).to(torch.float8_e4m3fn).reshape(orig_shape)
    scales = biased.squeeze(-1).to(torch.uint8)
    return qdata, scales


def to_swizzle_32_4_4(natural_scales_u8: torch.Tensor) -> torch.Tensor:
    """Convert [M, K_blocks] uint8 scales to [K_blocks // 4, 32, M // 32, 4] SWIZZLE_32_4_4."""
    rows, k_blocks = natural_scales_u8.shape
    groups = k_blocks // 4
    mb = rows // 32
    out = torch.empty((groups, 32, mb, 4), dtype=torch.uint8)
    r_idx, c_idx = torch.meshgrid(torch.arange(rows), torch.arange(k_blocks), indexing="ij")
    r128 = r_idx % 128
    flat = (((r_idx // 128) * groups + c_idx // 4) * 32 + r128 % 32) * 16 + (
        (r128 // 32) * 4 + c_idx % 4
    )
    out.reshape(-1)[flat.reshape(-1)] = natural_scales_u8.reshape(-1)
    return out


def mxfp8_weight_refill_32x32(
    weight_NK: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent 32x32 weight quantizer returning qdata [N,K] and fprop/dgrad swizzled scales."""
    n, k = weight_NK.shape
    nb, kb = n // 32, k // 32
    blocks = weight_NK.float().reshape(nb, 32, kb, 32)
    finite_or_inf = torch.where(blocks == blocks, blocks, torch.full_like(blocks, float("inf")))
    amax = finite_or_inf.abs().amax(dim=(1, 3), keepdim=True)
    scale_in = amax * (1.0 / 448.0)
    bits = scale_in.view(torch.int32)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    round_up = torch.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    biased = torch.where(
        exponent != 255,
        exponent + round_up.to(torch.int32),
        torch.full_like(exponent, 255),
    )
    recip = torch.where(
        biased == 255,
        torch.full_like(scale_in, float("nan")),
        torch.where(
            biased == 254,
            torch.full_like(scale_in, 2.0**-127),
            torch.where(
                scale_in == 0.0,
                torch.zeros_like(scale_in),
                ((254 - biased) << 23).view(torch.float32),
            ),
        ),
    )
    qdata = (blocks * recip).to(torch.float8_e4m3fn).reshape(n, k)
    tile_scale = biased.to(torch.uint8).reshape(nb, kb)
    fprop_nat = tile_scale.repeat_interleave(32, dim=0)
    dgrad_nat = tile_scale.t().contiguous().repeat_interleave(32, dim=0)
    sf = to_swizzle_32_4_4(fprop_nat).reshape(1, 1, 32, 16)
    sd = to_swizzle_32_4_4(dgrad_nat).reshape(1, 1, 32, 16)
    return qdata, sf, sd


def situ_glu_fwd_bwd_reference(
    gate: torch.Tensor,
    up: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Independent PyTorch autograd + bit-level MXFP8 oracle for SiTU-GLU fwd+bwd."""
    g = gate.detach().clone().requires_grad_(True)
    u = up.detach().clone().requires_grad_(True)
    gf = g.float()
    uf = u.float()
    y_bf16 = ((BETA1 * torch.tanh(gf / BETA1) * torch.sigmoid(gf)) * (BETA2 * torch.tanh(uf / BETA2))).to(
        torch.bfloat16
    )
    dg, du = torch.autograd.grad(y_bf16, (g, u), grad_outputs=dy)
    q_row, s_row_nat = mxfp8_rceil_1d(y_bf16, 32)
    s_row = to_swizzle_32_4_4(s_row_nat)
    q_col, s_col_nat = mxfp8_rceil_1d(y_bf16.t().contiguous(), 32)
    s_col = to_swizzle_32_4_4(s_col_nat)
    prob_dot = (y_bf16.float() * dy.float()).sum(dim=-1, keepdim=True)
    return q_row, s_row, q_col, s_col, dg, du, prob_dot


def hsdp_step_reference(
    x: torch.Tensor,
    w: torch.Tensor,
    momentum: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Independent PyTorch autograd oracle for one HSDP mixed-precision step."""
    w_param = w.detach().clone().requires_grad_(True)
    h = (x @ w_param.to(torch.bfloat16).t()).float()
    loss = (h * h).sum() * 0.25
    (grad,) = torch.autograd.grad(loss, (w_param,))
    next_m = momentum * 0.9 + grad
    next_w = w - next_m * 0.01
    return loss, grad, next_w, next_m, next_w.to(torch.bfloat16)


def make_refill_cases() -> dict[str, torch.Tensor]:
    """Diverse 128x128 BF16 weight cases with 16 distinct tile scales (fprop != dgrad)."""
    gen = torch.Generator().manual_seed(20261202)
    varied_random = torch.randn((128, 128), generator=gen, dtype=torch.float32)
    tile_scales = torch.exp2(torch.arange(-14, 18, 2, dtype=torch.float32)).reshape(4, 1, 4, 1)
    varied_random = (varied_random.reshape(4, 32, 4, 32) * tile_scales).reshape(128, 128).bfloat16()

    ties = torch.zeros((4, 32, 4, 32), dtype=torch.float32)
    for nb in range(4):
        for kb in range(4):
            exp = nb * 4 + kb - 8
            ties[nb, :, kb, :] = (2.0**exp) * 1.03125 * 448.0
            ties[nb, 1::2, kb, :] *= -0.5
    ties_NK = ties.reshape(128, 128).bfloat16()

    nan_inf = varied_random.clone()
    nan_inf[0, 0] = float("nan")
    nan_inf[33, 65] = float("inf")
    nan_inf[97, 2] = float("-inf")

    return {
        "varied_16_tile_random": varied_random,
        "zero": torch.zeros((128, 128), dtype=torch.bfloat16),
        "powers_and_ties_16_tiles": ties_NK,
        "nan_inf": nan_inf,
    }


def make_activation_scale_cases() -> dict[str, torch.Tensor]:
    """Diverse 128x128 BF16 activations covering 28+ block scales, 1.25 RCEIL, zero, NaN/Inf."""
    gen = torch.Generator().manual_seed(42)
    row_exp = torch.exp2(torch.linspace(-14.0, 9.0, 128))[:, None]
    col_exp = torch.tensor([0.5, 1.25, 3.0, 7.0]).repeat_interleave(32)[None, :]
    varied = (torch.randn((128, 128), generator=gen) * row_exp * col_exp).bfloat16()
    varied[0, :32] = 0.0
    varied[33, 32:64] = 0.0
    varied[33, 32] = 1.25

    edge = varied.clone()
    edge[67, 64] = float("nan")
    edge[99, 96] = float("inf")
    edge[12, 96:128] = torch.tensor(2.0**-130, dtype=torch.bfloat16)
    return {"varied_multiscale": varied, "edge_nan_inf_subnormal": edge}
