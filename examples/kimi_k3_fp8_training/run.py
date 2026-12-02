"""Verify Kimi K3 FP8 pretraining dataflows, HIR boundaries, and codegen requirements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import tilefoundry
from tilefoundry import inspection, passes, schedule
from tilefoundry.analysis import RegionMemoryMetadata, analyze, check_program
from tilefoundry.analysis.allocation import AllocationSummaryMetadata
from tilefoundry.dsl import differentiate
from tilefoundry.interfaces.evaluator import evaluate
from tilefoundry.ir.expr import StorageKind, get_metadata
from tilefoundry.passes import transforms
from tilefoundry.runtime import DictResource

from .activation_scales import DirectBlockedScale, SeparateNaturalScale
from .probes import (
    HsdpFusedRefresh,
    HsdpSeparateRefresh,
    HsdpStagedGradient,
    MinimalE8m0CodegenProbe,
    OrdinaryE8m0CastProbe,
    OutDtypeMatmulAutodiffProbe,
    PureSituAutodiffProbe,
    TmaBf16CodegenProbe,
    TmaFp8ScaleStaging,
    TmemStorageProbe,
)
from .reference import (
    hsdp_step_reference,
    make_activation_scale_cases,
    make_refill_cases,
    mxfp8_rceil_1d,
    mxfp8_weight_refill_32x32,
    situ_glu_fwd_bwd_reference,
    to_swizzle_32_4_4,
)
from .refill import DirectDestination, TemporaryThenCopy
from .situ_codesign import (
    BaselineBf16SaveStep,
    FusedDualMxfp8SaveStep,
    FusedSituMxfp8,
    K3RecomputeSituStep,
    RowwiseMxfp8,
    SeparateSituMxfp8,
)


def raw_bits(t: torch.Tensor) -> torch.Tensor:
    """View floating-point tensors as unsigned/signed integer bit patterns."""
    if t.element_size() == 1:
        return t.view(torch.uint8)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    """Assert identical shapes and exact bit patterns."""
    assert tuple(actual.shape) == tuple(expected.shape), (label, actual.shape, expected.shape)
    assert torch.equal(raw_bits(actual), raw_bits(expected)), (
        f"{label}: {int((raw_bits(actual) != raw_bits(expected)).sum())} / {actual.numel()} differ"
    )


def memory_metrics(module) -> dict[str, object]:
    """Run static HIR memory analysis and extract logical gmem/smem/tmem/rmem metrics."""
    checked = check_program(module, module.entry_function())
    result = analyze(*checked, analysis=("compute-cost", "memory"))
    rendered = inspection.render_analysis(result).data
    mem = rendered["functions"][0]["function_records"]["memory"]
    storage = mem["traffic"].get("storage", {})
    gmem = storage.get("gmem", {}).get("logical", {"read": 0, "write": 0})
    smem = storage.get("smem", {}).get("logical", {"read": 0, "write": 0})
    peaks = {row["memory_level"]: row["peak_bytes"] for row in mem["peaks"]}
    return {
        "gmem_read_bytes": gmem["read"],
        "gmem_write_bytes": gmem["write"],
        "smem_read_bytes": smem["read"],
        "smem_write_bytes": smem["write"],
        "peaks_bytes": peaks,
    }


def verify_exhaustive_bf16_rceil() -> dict[str, object]:
    """Verify RowwiseMxfp8 HIR against IEEE-754 RCEIL across all 65,536 BF16 bit patterns."""
    checked, _ = check_program(RowwiseMxfp8, RowwiseMxfp8.entry_function())
    loaded = checked.load(DictResource({}))
    codes = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    blocks = torch.zeros((65536, 32), dtype=torch.bfloat16)
    blocks[:, 0] = codes
    blocks[:, 1] = torch.tensor(0.25, dtype=torch.bfloat16)
    batches = blocks.reshape(128, 128, 128)
    for idx in range(128):
        tile = batches[idx]
        q_got, s_got = evaluate(loaded, tile)
        q_ref, s_nat = mxfp8_rceil_1d(tile, 32)
        s_ref = to_swizzle_32_4_4(s_nat)
        assert_bitwise_equal(q_got, q_ref, f"exhaustive_bf16_qdata[{idx}]")
        assert_bitwise_equal(s_got, s_ref, f"exhaustive_bf16_scale[{idx}]")
    return {"bf16_bit_patterns_verified": 65536, "blocks_verified": 65536, "passed": True}


def verify_part1_dataflows() -> dict[str, object]:
    """Verify Part 1 dataflow improvements, persistent aliases, and fwd/bwd co-designs."""
    refill_cases = make_refill_cases()
    for variant_name, mod in (("temporary", TemporaryThenCopy), ("direct", DirectDestination)):
        checked = check_program(mod, mod.entry_function())
        loaded = checked[0].load(DictResource({}))
        for case_name, weight in refill_cases.items():
            q_ref, sf_ref, sd_ref = mxfp8_weight_refill_32x32(weight)
            if "16_tile" in case_name:
                assert not torch.equal(sf_ref, sd_ref), f"{case_name} must distinguish fprop/dgrad"
                assert sf_ref.unique().numel() == 16, f"{case_name} must exercise 16 unique scales"
            q_dst = torch.full((128, 128), 7, dtype=torch.uint8).view(torch.float8_e4m3fn)
            sf_dst = torch.full((1, 1, 32, 16), 201, dtype=torch.uint8)
            sd_dst = torch.full((1, 1, 32, 16), 202, dtype=torch.uint8)
            q_got, sf_got, sd_got = evaluate(loaded, weight, q_dst, sf_dst, sd_dst)
            assert_bitwise_equal(q_got, q_ref, f"refill/{variant_name}/{case_name}/q")
            assert_bitwise_equal(sf_got, sf_ref, f"refill/{variant_name}/{case_name}/sf")
            assert_bitwise_equal(sd_got, sd_ref, f"refill/{variant_name}/{case_name}/sd")

    direct_checked = check_program(DirectDestination, DirectDestination.entry_function())
    direct_analyzed = analyze(*direct_checked, analysis="memory")
    alloc = get_metadata(direct_analyzed.function, AllocationSummaryMetadata)
    param_names = {id(p): p.name for p in direct_analyzed.function.params}
    persistent_roots = sum(1 for v in alloc.values if id(v.value.expr) in param_names)
    assert persistent_roots == 4, f"expected 4 persistent parameter allocations, got {persistent_roots}"

    refill_tmp_mem = memory_metrics(TemporaryThenCopy)
    refill_dir_mem = memory_metrics(DirectDestination)
    assert refill_tmp_mem["gmem_read_bytes"] - refill_dir_mem["gmem_read_bytes"] == 17408
    assert refill_tmp_mem["gmem_write_bytes"] - refill_dir_mem["gmem_write_bytes"] == 17408
    assert refill_tmp_mem["peaks_bytes"]["gmem"] - refill_dir_mem["peaks_bytes"]["gmem"] == 17408

    act_cases = make_activation_scale_cases()
    for variant_name, mod in (("separate", SeparateNaturalScale), ("direct", DirectBlockedScale)):
        checked, _ = check_program(mod, mod.entry_function())
        loaded = checked.load(DictResource({}))
        for case_name, act in act_cases.items():
            q_ref, s_nat = mxfp8_rceil_1d(act, 32)
            s_ref = to_swizzle_32_4_4(s_nat)
            assert s_ref.unique().numel() >= 20, "activation test must exercise diverse scales"
            q_got, s_got = evaluate(loaded, act)
            assert_bitwise_equal(q_got, q_ref, f"act_scale/{variant_name}/{case_name}/q")
            assert_bitwise_equal(s_got, s_ref, f"act_scale/{variant_name}/{case_name}/s")
            if case_name == "varied_multiscale":
                assert int(s_got[0, 1, 1, 1]) == 119, "1.25 absmax must emit RCEIL byte 119"

    act_sep_mem = memory_metrics(SeparateNaturalScale)
    act_dir_mem = memory_metrics(DirectBlockedScale)
    assert act_sep_mem["gmem_read_bytes"] - act_dir_mem["gmem_read_bytes"] == 512
    assert act_sep_mem["gmem_write_bytes"] - act_dir_mem["gmem_write_bytes"] == 512
    assert act_sep_mem["peaks_bytes"]["gmem"] - act_dir_mem["peaks_bytes"]["gmem"] == 512

    gen = torch.Generator().manual_seed(17)
    gate = (torch.randn((128, 128), generator=gen) * 8.0).bfloat16()
    up = (torch.randn((128, 128), generator=gen) * 30.0).bfloat16()
    dy = torch.randn((128, 128), generator=gen).bfloat16()
    gate_nf = gate.clone()
    gate_nf[0, 0] = float("nan")
    gate_nf[1, 0] = float("inf")
    ref_fwd_nf_q, ref_fwd_nf_s_nat = mxfp8_rceil_1d(
        (
            (4.0 * torch.tanh(gate_nf.float() / 4.0) * torch.sigmoid(gate_nf.float()))
            * (25.0 * torch.tanh(up.float() / 25.0))
        ).bfloat16(),
        32,
    )
    ref_fwd_nf_s = to_swizzle_32_4_4(ref_fwd_nf_s_nat)
    for variant_name, mod in (("separate", SeparateSituMxfp8), ("fused", FusedSituMxfp8)):
        checked, _ = check_program(mod, mod.entry_function())
        q_got, s_got = evaluate(checked.load(DictResource({})), gate_nf, up)
        assert_bitwise_equal(q_got, ref_fwd_nf_q, f"situ_fwd/{variant_name}/q_with_nan_inf")
        assert_bitwise_equal(s_got, ref_fwd_nf_s, f"situ_fwd/{variant_name}/s_with_nan_inf")

    situ_sep_mem = memory_metrics(SeparateSituMxfp8)
    situ_fus_mem = memory_metrics(FusedSituMxfp8)
    assert situ_sep_mem["gmem_read_bytes"] - situ_fus_mem["gmem_read_bytes"] == 32768
    assert situ_sep_mem["gmem_write_bytes"] - situ_fus_mem["gmem_write_bytes"] == 32768

    ref_step = situ_glu_fwd_bwd_reference(gate, up, dy)
    codesign_metrics = {}
    saved_activation_bytes = {
        "baseline_bf16_save": 2 * 128 * 128 * 2 + 128 * 128 * 2,
        "fused_dual_mxfp8_save": 2 * 128 * 128 * 2 + 128 * 128 + 512,
        "k3_recompute_situ": 2 * 128 * 128 * 2,
    }
    codesign_outputs = {}
    for key, mod in (
        ("baseline_bf16_save", BaselineBf16SaveStep),
        ("fused_dual_mxfp8_save", FusedDualMxfp8SaveStep),
        ("k3_recompute_situ", K3RecomputeSituStep),
    ):
        checked, _ = check_program(mod, mod.entry_function())
        got = evaluate(checked.load(DictResource({})), gate, up, dy)
        codesign_outputs[key] = got
        for idx in (0, 1, 2, 3, 5):
            assert_bitwise_equal(got[idx], ref_step[idx], f"situ_codesign/{key}/out[{idx}]")
        dg_ulp = (got[4].view(torch.int16).to(torch.int32) - ref_step[4].view(torch.int16).to(torch.int32)).abs().max().item()
        assert dg_ulp <= 1, f"situ_codesign/{key}/dg exceeded 1 BF16 ULP vs ATen FMA autograd: {dg_ulp}"
        torch.testing.assert_close(got[6], ref_step[6], rtol=1e-6, atol=1e-5)
        codesign_metrics[key] = {
            **memory_metrics(mod),
            "saved_activation_bytes_for_bwd": saved_activation_bytes[key],
            "dg_max_bf16_ulp_vs_aten_autograd": int(dg_ulp),
        }
    for key in ("fused_dual_mxfp8_save", "k3_recompute_situ"):
        for idx in range(7):
            assert_bitwise_equal(
                codesign_outputs[key][idx],
                codesign_outputs["baseline_bf16_save"][idx],
                f"situ_codesign/{key}_vs_baseline/out[{idx}]",
            )

    exhaustive = verify_exhaustive_bf16_rceil()
    return {
        "exhaustive_bf16_rceil": exhaustive,
        "fsdp_weight_refill_128x128": {
            "baseline_temporary_then_copy": refill_tmp_mem,
            "proposed_direct_destination": refill_dir_mem,
            "removed_gmem_read_bytes": 17408,
            "removed_gmem_write_bytes": 17408,
            "removed_gmem_peak_bytes": 17408,
        },
        "activation_scale_swizzle_128x128": {
            "baseline_separate_natural_scale": act_sep_mem,
            "proposed_direct_blocked_scale": act_dir_mem,
            "removed_gmem_read_bytes": 512,
            "removed_gmem_write_bytes": 512,
            "removed_gmem_peak_bytes": 512,
        },
        "situ_mxfp8_forward_128x128": {
            "baseline_separate": situ_sep_mem,
            "proposed_fused": situ_fus_mem,
            "removed_gmem_read_bytes": 32768,
            "removed_gmem_write_bytes": 32768,
        },
        "situ_fwd_bwd_codesign_128x128": codesign_metrics,
    }


def verify_part2_and_part3_probes() -> dict[str, object]:
    """Run Part 2 HIR boundary probes and Part 3 lowering/codegen requirement checks."""
    tma_mem = memory_metrics(TmaFp8ScaleStaging)
    assert tma_mem["smem_read_bytes"] == 16896 and tma_mem["smem_write_bytes"] == 16896, tma_mem
    tmem_mem = memory_metrics(TmemStorageProbe)
    assert tmem_mem["peaks_bytes"]["tmem"] == 65536, tmem_mem

    ord_checked, _ = check_program(OrdinaryE8m0CastProbe, OrdinaryE8m0CastProbe.entry_function())
    probe_vals = torch.tensor([0.0, 1.0, 1.25, 2.0, 448.0, 449.0, 896.0, 897.0], dtype=torch.float32)
    ord_bytes = evaluate(ord_checked.load(DictResource({})), probe_vals).view(torch.uint8).tolist()
    rceil_blocks = torch.zeros((8, 32), dtype=torch.float32)
    rceil_blocks[:, 0] = probe_vals
    _, rceil_bytes_t = mxfp8_rceil_1d(rceil_blocks, 32)
    rceil_bytes = rceil_bytes_t.squeeze(-1).tolist()
    assert ord_bytes != rceil_bytes, "ordinary E8M0 cast must differ from MX RCEIL"

    gen = torch.Generator().manual_seed(99)
    x1 = torch.randn((4, 8), generator=gen, dtype=torch.bfloat16)
    x2 = torch.randn((4, 8), generator=gen, dtype=torch.bfloat16)
    w0 = torch.randn((8, 8), generator=gen, dtype=torch.float32) * 0.25
    m0 = torch.zeros((8, 8), dtype=torch.float32)
    hsdp_mem = {}
    for label, mod in (("fused_refresh", HsdpFusedRefresh), ("separate_refresh", HsdpSeparateRefresh)):
        checked = check_program(mod, mod.entry_function())
        loaded = checked[0].load(DictResource({}))
        got1 = evaluate(loaded, x1, w0, m0)
        ref1 = hsdp_step_reference(x1, w0, m0)
        for idx, (a, e) in enumerate(zip(got1, ref1, strict=True)):
            assert_bitwise_equal(a, e, f"hsdp/{label}/step1[{idx}]")
        got2 = evaluate(loaded, x2, got1[2], got1[3])
        ref2 = hsdp_step_reference(x2, ref1[2], ref1[3])
        for idx, (a, e) in enumerate(zip(got2, ref2, strict=True)):
            assert_bitwise_equal(a, e, f"hsdp/{label}/step2[{idx}]")
        hsdp_mem[label] = memory_metrics(mod)
    assert hsdp_mem["fused_refresh"] == hsdp_mem["separate_refresh"]

    staged_checked = check_program(HsdpStagedGradient, HsdpStagedGradient.entry_function())
    staged_mem = analyze(*staged_checked, analysis="memory")
    assert get_metadata(staged_mem.function, RegionMemoryMetadata) is not None

    codegen_gaps: dict[str, str] = {}

    def record_failure(key: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            codegen_gaps[key] = f"{type(exc).__name__}: {exc}".splitlines()[0]
        else:
            raise AssertionError(f"expected compiler gap {key!r} to raise")

    def finalize_hir(mod):
        chk, entry = check_program(mod, mod.entry_function())
        lowering = chk.resolve_target().resolve(transforms.ConvertHIRToTIR, passes.Options())
        analyzed = analyze(chk, entry, analysis=lowering.analyses)
        return schedule.finalize(analyzed)

    def compile_e8m0():
        tilefoundry.compile(finalize_hir(MinimalE8m0CodegenProbe))

    def finalize_repeat_interleave():
        finalize_hir(DirectDestination)

    def finalize_tanh():
        finalize_hir(FusedSituMxfp8)

    def autodiff_outdtype_matmul():
        differentiate(OutDtypeMatmulAutodiffProbe, wrt=("w",))

    def autodiff_situ_tanh():
        differentiate(PureSituAutodiffProbe, wrt=("gate", "up"))

    def finalize_hsdp_tuple_launch():
        finalize_hir(HsdpFusedRefresh)

    def compile_tma_tensormap():
        tilefoundry.compile(finalize_hir(TmaBf16CodegenProbe))

    def check_subbyte_fp4_tma():
        from .probes import build_subbyte_fp4_tma_probe

        build_subbyte_fp4_tma_probe()

    record_failure("cuda_codegen_f8e8m0_dtype", compile_e8m0)
    record_failure("hir_lowering_repeat_interleave", finalize_repeat_interleave)
    record_failure("hir_lowering_tanh", finalize_tanh)
    record_failure("autodiff_matmul_out_dtype_f32", autodiff_outdtype_matmul)
    record_failure("autodiff_situ_tanh", autodiff_situ_tanh)
    record_failure("tir_launch_backward_saved_tuple", finalize_hsdp_tuple_launch)
    record_failure("cuda_codegen_tma_tensormap", compile_tma_tensormap)
    record_failure("schedule_tma_subbyte_f4e2m1", check_subbyte_fp4_tma)

    return {
        "part2_hir_boundaries": {
            "tma_fp8_e8m0_2stage_ring": tma_mem,
            "tmem_accumulator_staging": tmem_mem,
            "ordinary_e8m0_cast_vs_rceil": {
                "probe_absmax": probe_vals.tolist(),
                "ordinary_f32_to_e8m0_bytes": ord_bytes,
                "mxfp8_rceil_bytes": rceil_bytes,
            },
            "hsdp_same_kernel_child_call_static_equivalence": hsdp_mem,
        },
        "part3_observed_lowering_and_codegen_gaps": codegen_gaps,
    }


def main() -> int:
    """Execute all Kimi K3 FP8 HIR checks and emit JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional path to write full JSON summary.")
    args = parser.parse_args()

    summary = {
        "part1_verified_improvements_and_codesign": verify_part1_dataflows(),
        **verify_part2_and_part3_probes(),
    }
    rendered = json.dumps(summary, indent=2)
    if args.json is not None:
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
