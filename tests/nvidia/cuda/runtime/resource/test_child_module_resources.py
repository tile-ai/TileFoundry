"""Placement and converter boundaries of child module resources."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tilefoundry import cli, runtime
from tilefoundry.interfaces import evaluator

SCALED_MODULES = Path(__file__).parents[2] / "parser" / "Inputs" / "scaled_modules.py"
RUNTIME = Path(__file__).parents[2] / "Inputs" / "runtime"


def test_child_weight_wrong_device_refused() -> None:
    elsewhere = torch.ones(4, device="meta")
    FusedScaledParent = cli.load_authored_ir(f"{SCALED_MODULES}:FusedScaledParent")
    reading = FusedScaledParent.load(runtime.DictResource({"scaled.w": elsewhere}))

    with pytest.raises(ValueError, match="weight 'w' is on meta"):
        evaluator.evaluate(reading.fused, torch.ones(4))
    assert str(reading.resource.subtree("scaled").load("w").device) == "meta"


def test_converter_calls_staged_child(tmp_path) -> None:
    _Converted = cli.load_authored_ir(f"{RUNTIME / 'converter_calls_child.py'}:_Converted")
    raw = runtime.DictResource({"w": torch.full((4,), 3.0), "scaled.w": torch.full((4,), 2.0)})
    _Converted.prepare(raw, str(tmp_path), device="cpu")

    prepared = load_file(str(tmp_path / "model-00001-of-00001.safetensors"))
    assert torch.equal(prepared["w"], torch.full((4,), 6.0))
    assert torch.equal(prepared["scaled.w"], torch.full((4,), 2.0))


def test_squaring_converter() -> None:
    """A converter runs on the requested device, and what it produced stays there."""
    state = cli.load_authored_ir(str(RUNTIME / "squaring_converter.py"))
    staged: dict[str, object] = {}
    reading = runtime.prepare_into(state, runtime.DictResource({"w": torch.full((4,), 3.0)}), "", staged, "meta")

    assert str(staged["w"].device) == "meta"
    assert str(reading.resource.load("w").device) == "meta"
