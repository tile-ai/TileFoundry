"""Parser diagnostics for the conditions of a prim_func."""

from __future__ import annotations

from pathlib import Path

import pytest

from tilefoundry import cli, parser

DIAGNOSTICS = Path(__file__).parents[1] / "fixtures" / "diagnostics"


@pytest.mark.parametrize(
    "case", ("ArithmeticInNestedComparison", "ArithmeticBesideNestedComparison", "ArithmeticAlone")
)
def test_condition_arithmetic_outside_its_only_comparison_is_refused(case: str) -> None:
    """Integer arithmetic reads in a condition only as a side of its one comparison.

    Inside or beside a nested comparison, or alone, it stays the predicate error it was before
    lowering's scalar arithmetic loaded back: a nested one's print would not load again.
    """
    with pytest.raises(parser.ParseError, match="TIR if predicate must be"):
        cli.load_authored_ir(f"{DIAGNOSTICS / 'parser_condition_arithmetic.py'}:{case}")
