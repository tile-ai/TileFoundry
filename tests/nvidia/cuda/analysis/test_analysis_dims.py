"""Concrete dimensions select and preserve the checked analysis view."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.nvidia.cuda.models.qwen3_1_7b.case import CASE as QWEN3_1_7B
from tilefoundry import analysis, cli
from tilefoundry.interfaces import valuation
from tilefoundry.ir import types
from tilefoundry_nvidia import cuda

CONTEXT = 32


DIMS = {"ctx_len": CONTEXT}


FAMILIES = ("compute-cost", "memory", "roofline", "performance")


def _aimed():
    """The decode example, aimed at one machine."""
    gqa_decode = Path(__file__).parents[3] / "core/ir/core/Inputs/gqa_decode.py"
    GqaOnline = cli.load_authored_ir(f"{gqa_decode}:GqaOnline")
    return replace(
        GqaOnline, target=cuda.Target("nvidia.h200_sxm"), topologies=(types.Topology("cta", 8),)
    )


def test_malformed_dims_refused() -> None:
    """A caller who believes they stated a size must not be left believing it."""
    module = _aimed()
    entry = module.entry_function()

    with pytest.raises(valuation.SpecializationError, match="non-empty mapping"):
        analysis.check_program(module, entry, dims={})
    with pytest.raises(valuation.SpecializationError, match="takes an integer extent"):
        analysis.check_program(module, entry, dims={"ctx_len": 32.0})


def test_foreign_function_refused() -> None:
    """Ownership is settled before a size is looked at.

    Ownership is settled before a size is looked at, so a foreign function
    is refused for being foreign rather than for its dimensions.
    """
    module = _aimed()
    foreign = QWEN3_1_7B.build().lookup("mlp")

    with pytest.raises(analysis.Error, match="is owned by no single node of module"):
        analysis.check_program(module, foreign, dims=DIMS)


def test_scope_tree_counts_one_root_execution():
    source = Path(__file__).with_name("rmsnorm.py")
    module = cli.load_authored_ir(f"{source}:RmsnormModule")
    checked, function = analysis.check_program(module, module.entry_function())
    root = analysis.build_scopes(checked, function)
    assert root.counted() == (1, analysis.Precision.EXACT)
