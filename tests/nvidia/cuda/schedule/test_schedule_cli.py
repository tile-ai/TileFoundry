"""CLI argument units and file-backed torch references (D6)."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest
import torch

from tilefoundry import cli


def _attention_tensor(name: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(9)
    q = torch.randn(1, 2, 128, 64, generator=generator).to(torch.bfloat16)
    kv = torch.randn(1, 256, 1, 64, generator=generator).to(torch.bfloat16)
    idx = torch.arange(64, dtype=torch.int64) * 3
    idx[1], idx[17] = -1, 256
    live = (idx >= 0) & (idx < 256)
    rows = torch.zeros(64, 64, dtype=torch.bfloat16)
    rows[live] = kv.reshape(256, 64)[idx[live]]
    scores = q[0, 1, 32:96].float() @ rows.float().t()
    scores[:, ~live] = -torch.inf
    probabilities = torch.softmax(scores, dim=1).to(torch.bfloat16)
    reference = (probabilities.float() @ rows.float()).to(torch.bfloat16)
    return {"q": q, "kv": kv, "idx": idx, "expected": reference}[name]


def _e4m3_gemm_tensor(name: str) -> torch.Tensor:
    """Integer inputs in [-4, 4] keep every partial sum of the product exact."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-4, 5, (16, 128), generator=generator).float().to(torch.float8_e4m3fn)
    weight = torch.randint(-4, 5, (8, 128), generator=generator).float().to(torch.float8_e4m3fn)
    return {"a": a, "b": weight.t(), "expected": a.float() @ weight.float().t()}[name]


def _reshape_tensor(expected: bool = False) -> torch.Tensor:
    x = torch.arange(128, dtype=torch.float32).reshape(1, 8, 1, 16)
    return x.reshape(8, 16) if expected else x


def _check_files(argv, files, tmp_path, capsys):
    for name, make in files.items():
        torch.save(make(), tmp_path / name)
    out = tmp_path / "out"
    assert cli.main([arg.format(tmp=tmp_path, out=out) for arg in argv]) == 0
    assert capsys.readouterr() == ("", "")
    return json.loads(out.read_text())


def test_check_binds_two_dimvars(tmp_path, capsys):
    report = _check_files(
        [
            "check",
            "tests/nvidia/cuda/analysis/two_dimvar_reshape.py:TwoDimVarReshape",
            "--inputs",
            "files:{tmp}/x.pt",
            "--expected",
            "{tmp}/expected.pt",
            "--dim",
            "T=8",
            "--dim",
            "C=16",
            "--device",
            "cpu",
            "--out",
            "output",
            "--fn",
            "allclose",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
            "{out}",
        ],
        {"x.pt": _reshape_tensor, "expected.pt": partial(_reshape_tensor, True)},
        tmp_path,
        capsys,
    )
    assert report["passed"]
    comparison = report["runs"][0]["outputs"][0]["fns"][0]
    assert comparison["fn"] == "allclose" and comparison["passed"]


@pytest.mark.parametrize("stage", ["plain", "hir"])
def test_sparse_attention_matches_torch(stage, tmp_path, capsys):
    report = _check_files(
        [
            "check",
            f"tests/nvidia/cuda/schedule/{stage}_sparse_decode.py:SparseDecode",
            "--inputs",
            "files:{tmp}/q.pt,{tmp}/kv.pt,{tmp}/idx.pt",
            "--expected",
            "{tmp}/expected.pt",
            "--device",
            "cpu",
            "--out",
            "output",
            "--fn",
            "allclose",
            "--rtol",
            str(2**-7),
            "--atol",
            "0",
            "--json",
            "{out}",
        ],
        {f"{key}.pt": partial(_attention_tensor, key) for key in ("q", "kv", "idx", "expected")},
        tmp_path,
        capsys,
    )
    comparison = report["runs"][0]["outputs"][0]["fns"][0]
    assert comparison["fn"] == "allclose"
    assert comparison["rtol"] == 2**-7 and comparison["atol"] == 0
    assert report["passed"] and comparison["passed"]


@pytest.mark.parametrize("stage", ["plain", "hir"])
def test_e4m3_gemm_matches_torch(stage, tmp_path, capsys):
    source = "sm89_e4m3_gemm" if stage == "hir" else "plain_sm89_e4m3_gemm"
    report = _check_files(
        [
            "check",
            f"tests/nvidia/cuda/schedule/{source}.py:SM89_E4M3_GEMM",
            "--inputs",
            "files:{tmp}/a.pt,{tmp}/b.pt",
            "--expected",
            "{tmp}/expected.pt",
            "--device",
            "cpu",
            "--out",
            "output",
            "--fn",
            "allclose",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
            "{out}",
        ],
        {f"{key}.pt": partial(_e4m3_gemm_tensor, key) for key in ("a", "b", "expected")},
        tmp_path,
        capsys,
    )
    comparison = report["runs"][0]["outputs"][0]["fns"][0]
    assert comparison["fn"] == "allclose"
    assert comparison["rtol"] == 0 and comparison["atol"] == 0
    assert report["passed"] and comparison["passed"]


def test_facts_describe_all_h200_instructions(tmp_path, capsys):
    out = tmp_path / "facts"
    assert cli.main(["schedule", "facts", "--target", "nvidia.h200_sxm", str(out)]) == 0
    assert capsys.readouterr() == ("", "")
    assert out.read_bytes() == (Path(__file__).parent / "Inputs/h200.facts.txt").read_bytes()


@pytest.mark.parametrize(
    "instruction,target,message",
    [
        ("T.cuda.sm90.Unknown", "nvidia.h200_sxm", "unknown op 'T.cuda.sm90.Unknown'"),
        ("T.cuda.sm90.Wgmma", "nvidia.unknown", "unknown target identity 'nvidia.unknown'"),
    ],
)
def test_facts_refuses_unknown_arguments(instruction, target, message, tmp_path, capsys):
    out = tmp_path / "failed"
    assert cli.main(["schedule", "facts", instruction, "--target", target, str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("tilefoundry: error: ")
    assert message in captured.err
    assert not out.exists()


def test_analyze_help_names_only_module_function(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", "--help"])
    assert error.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "model.py[:Module[.function]]" in captured.out
    assert "child_module" not in captured.out
