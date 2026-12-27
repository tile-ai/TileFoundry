"""Scalars a loop carries are lowered to registers and keep their values, on an sm_89 card.

See [passes §7.1](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/passes.md#71-converthirtotir).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import analysis, cli
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize

FIXTURE = Path(__file__).parents[1] / "fixtures/passes/loop_scalars.py"


def _finalized(name: str):
    module = cli.load_authored_ir(f"{FIXTURE}:{name}")
    return finalize(
        analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory", "sync"))
    )


@pytest.mark.sm89
@pytest.mark.parametrize(
    "name",
    ("CountDown", "SwapTwice", "StepAlongside"),
    ids=(
        "one scalar stepped each round",
        "two scalars swapped each round",
        "a scalar carried beside a tile",
    ),
)
def test_carried_scalars_pick_each_row(name):
    """Every row of the result is the row of ``x`` the carried scalars name."""
    compiled = tilefoundry.build(_finalized(name))
    x = torch.randn((4, 8), generator=torch.Generator().manual_seed(0)).cuda()
    out = torch.full((4, 8), float("nan"), device="cuda")
    compiled(x, out)
    torch.cuda.synchronize()
    assert torch.equal(out, x)


@pytest.mark.sm89
@pytest.mark.parametrize(
    "name",
    ("StepPastFloat", "ResetPastFloat"),
    ids=("a start a float cannot hold", "a reset a float cannot hold"),
)
def test_carried_scalars_keep_every_digit(name):
    """A carried ``i64`` set to 16777219 before the loop or at the end of a round keeps it."""
    compiled = tilefoundry.build(_finalized(name))
    x = torch.randn((5, 8), generator=torch.Generator().manual_seed(0)).cuda()
    out = torch.full((4, 8), float("nan"), device="cuda")
    compiled(x, out)
    torch.cuda.synchronize()
    assert torch.equal(out, x[:4])


def test_a_float_scalar_is_not_carried():
    with pytest.raises(
        transforms.LoweringError, match=r"cannot carry the f32 scalar 'scale'.*\n\s+at .*loop_scalars\.py:\d+"
    ):
        _finalized("DoubleTwice")
