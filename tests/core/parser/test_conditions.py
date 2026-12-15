"""Loading and printing the conditions of a prim_func."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.core._corpus import reload
from tilefoundry import cli, inspection
from tilefoundry.ir import expr

FIXTURE = Path(__file__).parents[1] / "fixtures" / "diagnostics" / "parser_condition_arithmetic.py"


@pytest.mark.parametrize(
    "case",
    (
        "ArithmeticInNestedComparison",
        "NestedComparisonInWhile",
        "PlainNestedComparison",
        "Conjunction",
        "ConjunctionInComparison",
        "NestedConjunction",
    ),
)
def test_condition_roundtrip(case: str) -> None:
    module = cli.load_authored_ir(f"{FIXTURE}:{case}")
    printed = inspection.as_script(module)
    assert inspection.as_script(reload(printed, module.name)) == printed


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("ArithmeticBesideNestedComparison", "Binary EQ: dtype mismatch"),
        ("ArithmeticAlone", "condition must be rank-0 bool"),
    ),
)
def test_condition_requires_valid_boolean_expression(case: str, message: str) -> None:
    with pytest.raises(expr.VerifyError, match=message):
        cli.load_authored_ir(f"{FIXTURE}:{case}")


def test_condition_accepts_arithmetic_on_integer_literals() -> None:
    cli.load_authored_ir(f"{FIXTURE}:LiteralArithmetic")
