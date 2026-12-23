"""Register windows for MMA and nested or strided slices."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import analysis, cli
from tilefoundry.schedule import finalize

FIXTURE = Path(__file__).parents[1] / "fixtures" / "integration" / "sm89_atom_windows.py"
ROWS = FIXTURE.with_name("register_rows.py")
NESTED = FIXTURE.with_name("nested_windows.py")


def _lowered(name, fixture=FIXTURE):
    module = cli.load_authored_ir(f"{fixture}:{name}")
    checked = analysis.check_program(module, module.entry_function())
    return module, finalize(analysis.analyze(*checked, analysis=("memory", "sync")))


@pytest.mark.sm89
@pytest.mark.parametrize("name", ["OneWarp", "FourWarps"])
def test_atoms_on_windows_match_on_the_card(name):
    """Integer-valued E4M3 operands keep every partial sum exact."""
    module, lowered = _lowered(name)
    lhs, rhs = module.entry_function().params
    (m, k), (_, n) = lhs.type.shape, rhs.type.shape
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-4, 5, (m, k), generator=generator).float().to(torch.float8_e4m3fn)
    weight = torch.randint(-4, 5, (n, k), generator=generator).float().to(torch.float8_e4m3fn)
    compiled = tilefoundry.build(lowered)
    (out,) = compiled.type.output_params
    result = torch.full(tuple(out.type.shape), float("nan"), device="cuda")
    compiled(a.cuda(), weight.t().cuda(), result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), a.float() @ weight.float().t())


@pytest.mark.sm89
def test_block_sliced_from_registers_matches_on_the_card():
    """A slice across two axes keeps the gaps between rows in each lane's registers."""
    _, lowered = _lowered("MiddleBlock", ROWS)
    a = torch.arange(512, dtype=torch.float32).reshape(4, 4, 32)
    result = torch.full((2, 2, 32), float("nan"), device="cuda")
    tilefoundry.build(lowered)(a.cuda(), result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), a[1:3, 1:3])


@pytest.mark.sm89
def test_row_through_two_windows_matches_on_the_card():
    """Row 1 of the window starting at row 2 is row 3 of the tensor."""
    expected = torch.ones(8, 32)
    expected[3] = 0.0
    result = torch.full((8, 32), float("nan"), device="cuda")
    tilefoundry.compile(cli.load_authored_ir(f"{NESTED}:RowThroughTwoWindows"))(result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), expected)
