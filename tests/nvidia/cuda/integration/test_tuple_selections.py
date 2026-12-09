"""Tuple elements selected where lowering cannot resolve them, finalized for an sm_89 card.

Lowering binds each such selection, so the TIR verifies and each kernel reads the element it
picks. CUDA codegen writes neither a computed scalar a ``LetStmt`` binds nor a tuple parameter,
so only the TIR of ScalarRuntimePick and ParameterPicks is checked. See
[passes §7.1](docs/spec/passes.md#71-converthirtotir).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import analysis, cli, verifier
from tilefoundry.schedule import finalize

FIXTURE = Path(__file__).parents[1] / "fixtures" / "integration" / "tuple_selections.py"
KERNELS = {
    "RuntimePick": lambda x, y: torch.stack((x, y)),
    "RuntimePickOfWindows": lambda x, y: torch.stack((x[:16], y[16:])),
    "WindowOfRuntimePick": lambda x, y: torch.stack((x[16:], y[16:])),
    "NestedRuntimePick": lambda x, y: torch.stack((y, x)),
}


def _lowered(name):
    module = cli.load_authored_ir(f"{FIXTURE}:{name}")
    checked = analysis.check_program(module, module.entry_function())
    return finalize(analysis.analyze(*checked, analysis=("memory", "sync")))


@pytest.mark.parametrize("name", [*KERNELS, "ScalarRuntimePick", "ParameterPicks"])
def test_selections_lower_to_bound_values(name):
    verifier.verify_module(_lowered(name))


@pytest.mark.sm89
@pytest.mark.parametrize("name", KERNELS)
def test_runtime_selections_match_on_the_card(name):
    x = torch.arange(32, dtype=torch.float32)
    y = -1 - x
    expected = KERNELS[name](x, y)
    result = torch.full(tuple(expected.shape), float("nan"), device="cuda")
    tilefoundry.build(_lowered(name))(x.cuda(), y.cuda(), result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), expected)
