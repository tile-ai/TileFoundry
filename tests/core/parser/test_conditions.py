"""Loading and printing the conditions of a prim_func."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.core._corpus import reload
from tilefoundry import cli, inspection
from tilefoundry.ir import core, expr

FIXTURE = Path(__file__).parents[1] / "fixtures" / "diagnostics" / "parser_condition_arithmetic.py"


def _expression_tree(node):
    if isinstance(node, expr.Var):
        return type(node), node.type, node.name
    if isinstance(node, expr.Constant):
        return type(node), node.type, node.value
    return (
        type(node),
        node.type,
        type(node.target),
        getattr(node.target, "kind", None),
        tuple(_expression_tree(arg) for arg in node.args),
    )


class _Conditions(core.StmtVisitor[None]):
    def visit_If(self, stmt, found):
        found.append((type(stmt), _expression_tree(stmt.cond)))
        self.generic_visit(stmt, found)

    visit_While = visit_If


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
    rebuilt = reload(printed, module.name)
    assert inspection.as_script(rebuilt) == printed
    before, after = [], []
    _Conditions().visit(module.entry_function(), before)
    _Conditions().visit(rebuilt.entry_function(), after)
    assert len(before) == 1 and after == before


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
