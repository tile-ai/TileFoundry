"""Atoms issued on windows of one register tensor per operand, finalized for an sm_89 card.

A view over a window reads its own shape from the window's first register. A view that numbers
its registers apart from its tensor is refused, and so is one that leaves its tensor or one over
a window that skips elements. A window or view inline in another is checked as if bound, and a
view over another view, inline or bound, where that view starts.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import analysis, cli
from tilefoundry.schedule import finalize

FIXTURE = Path(__file__).parents[1] / "fixtures" / "integration" / "sm89_atom_windows.py"
APART = FIXTURE.with_name("windows_numbered_apart.py")
OTHER_VIEWS = FIXTURE.with_name("window_views_refused.py")
ROWS = FIXTURE.with_name("register_rows.py")
NESTED = FIXTURE.with_name("nested_windows.py")
OVER = FIXTURE.with_name("views_over_views.py")
STEPS = "only through a window that steps 1 on each axis"
LEAVES = "does not lie within its base"
APART_FROM = "numbers them apart from its base"
REFUSALS = {
    "WindowSteppingTwo": (OTHER_VIEWS, STEPS),
    "ViewOfLowerRank": (OTHER_VIEWS, LEAVES),
    "ViewPastItsBase": (OTHER_VIEWS, LEAVES),
    "ViewBeforeItsBase": (OTHER_VIEWS, LEAVES),
    "WindowOfSteppingWindow": (NESTED, STEPS),
    "WindowOfViewOverSteppingWindow": (NESTED, STEPS),
    "WindowOfViewPastItsBase": (NESTED, LEAVES),
    "WindowOfViewNumberedApart": (NESTED, APART_FROM),
    "WindowOfPlainView": (NESTED, APART_FROM),
    "InlineViewPastItsBase": (OVER, LEAVES),
    "InlineViewNumberedApart": (OVER, APART_FROM),
    "BoundViewPastItsBase": (OVER, LEAVES),
    "BoundViewNumberedApart": (OVER, APART_FROM),
    "BoundPointerPastItsBase": (OVER, LEAVES),
    "TupleViewPastItsBase": (OVER, LEAVES),
    "TupleAtRunTimePastItsBase": (OVER, LEAVES),
    "WindowOfBoundViewPastItsBase": (OVER, LEAVES),
}
ROW_THREE = {
    "RowThroughTwoWindows": NESTED,
    "RowThroughWindowedView": NESTED,
    "RowThroughBoundPointer": OVER,
    "RowThroughNestedTuple": OVER,
}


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
def test_rows_sliced_from_registers_match_on_the_card():
    """The window lowering cuts is one row long, the view two; each lane reads rows 1 and 2."""
    _, lowered = _lowered("MiddleRows", ROWS)
    a = torch.arange(128, dtype=torch.float32).reshape(4, 32)
    result = torch.full((2, 32), float("nan"), device="cuda")
    tilefoundry.build(lowered)(a.cuda(), result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), a[1:3])


def test_block_sliced_from_registers_is_refused():
    """Its window is one element long on both axes it cuts; the view's two of each are no run."""
    _, lowered = _lowered("MiddleBlock", ROWS)
    with pytest.raises(NotImplementedError, match=APART_FROM):
        tilefoundry.build(lowered)


def test_window_numbered_apart_from_its_tensor_is_refused():
    """By hand; the MMA atoms fix a window's strides, so lowering drops modes numbered last."""
    module = cli.load_authored_ir(f"{APART}:WindowsNumberedApart")
    with pytest.raises(NotImplementedError, match=APART_FROM):
        tilefoundry.compile(module)


@pytest.mark.parametrize("name", list(REFUSALS))
def test_view_off_its_registers_is_refused(name):
    """By hand; every window lowering cuts steps 1, and each view lies within its tensor."""
    fixture, refusal = REFUSALS[name]
    module = cli.load_authored_ir(f"{fixture}:{name}")
    with pytest.raises(NotImplementedError, match=refusal):
        tilefoundry.compile(module)


@pytest.mark.sm89
@pytest.mark.parametrize("name", list(ROW_THREE))
def test_row_three_through_windows_and_views_matches_on_the_card(name):
    """Row 1 of rows 2 to 5 inline, or row 0 of a bound view from row 3, is row 3 of registers."""
    expected = torch.ones(8, 32)
    expected[3] = 0.0
    result = torch.full((8, 32), float("nan"), device="cuda")
    tilefoundry.compile(cli.load_authored_ir(f"{ROW_THREE[name]}:{name}"))(result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), expected)
