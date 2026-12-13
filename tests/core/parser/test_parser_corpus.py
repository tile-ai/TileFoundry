"""Core inspection programs parsed and printed once per input."""

import math
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tests.core._corpus import case, cases, reload
from tests.core.parser._parser_case import ParserCase, check_parser_case, unique_parser_cases
from tilefoundry import parser, services
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import expr

FIXTURES = Path(__file__).parents[1] / "fixtures"
TILE_WINDOWS = FIXTURES / "shapes/tile_window_syntax.py"
NEGATIVE_LITERALS = FIXTURES / "parser/negative_literals.py"


@dataclass(frozen=True)
class ScalarRange(ParserCase):
    def guard(self, state, problems):
        assert "for i in tf.tile(" not in state.printed


@case
class GatherUnit(ScalarRange):
    path: Path = FIXTURES / "inspection/gather_unit.py"
    prints: tuple[str, ...] = ("for i in range(8):",)


@case
class GatherStride(ScalarRange):
    path: Path = FIXTURES / "inspection/gather_stride.py"
    prints: tuple[str, ...] = ("for i in range(0, 8, 2):",)


@case
class Lp(ParserCase):
    path: Path = FIXTURES / "inspection/lp.py"
    prints: tuple[str, ...] = ("fp8e4m3", "f8e8m0", "f4e2m1")

    def guard(self, state, problems):
        ir, rebuilt = state.ir, state.rebuilt
        expected = [expr.DType.fp8e4m3, expr.DType.f8e8m0, expr.DType.f4e2m1]
        assert [p.type.dtype for p in ir.entry_function().params] == expected
        assert [p.type.dtype for p in rebuilt.entry_function().params] == expected


@case
class Online(ParserCase):
    path: Path = FIXTURES / "inspection/online.py"

    def guard(self, state, problems):
        ir, printed, rebuilt = state.ir, state.printed, state.rebuilt
        loop_lines = printed[printed.index("        for i in range(4):") :].splitlines()

        assert loop_lines[-3:] == [
            "            o = o_2",
            "            m = m_new",
            "        return (m, o)",
        ]
        assert loop_lines.index("            m_new = tf.max(m, x)") < loop_lines.index(
            "            corr = tf.sub(m, m_new)"
        )
        assert repr(ir.entry_function().body) == repr(rebuilt.entry_function().body)


@case
class NanValueTuple(ParserCase):
    path: Path = FIXTURES / "inspection/nan_value_tuple.py"
    prints: tuple[str, ...] = ("math.nan",)

    def guard(self, state, problems):
        body = state.rebuilt.entry_function().body
        assert isinstance(body.elements[1], expr.Constant)
        assert math.isnan(body.elements[1].value)


@case
class NanValueAttr(ParserCase):
    path: Path = FIXTURES / "inspection/nan_value_attr.py"
    prints: tuple[str, ...] = ("math.nan",)

    def guard(self, state, problems):
        assert math.isnan(state.rebuilt.entry_function().body.target.value)


@case
class NestedScanCopy(ParserCase):
    path: Path = TILE_WINDOWS
    name: str | None = "NestedScanCopy"
    prints: tuple[str, ...] = ("x[row, col]",)

    def guard(self, state, problems):
        lines = state.printed.splitlines()
        inner = next(
            i for i, line in enumerate(lines) if line.strip() == "for col in tf.tile(4, 2):"
        )
        assert lines[inner - 1].strip() != "out = out"
        assert lines[-2].strip() == "out = out"


@case
class SequentialScanCopy(ParserCase):
    path: Path = TILE_WINDOWS
    name: str | None = "SequentialScanCopy"
    prints: tuple[str, ...] = ("x[row, :]",)

    def guard(self, state, problems):
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        torch.testing.assert_close(evaluator.evaluate(state.rebuilt.entry_function(), x), (x + 1) * 2)


EXPECTED = {
    "inspection/f_positional": dict(same_as=FIXTURES / "inspection/f_keyword.py"),
    "inspection/cut": dict(prints=("tf.slice(x, (start, 0), sizes=(2, 4), strides=(1, 1))",)),
    "inspection/sh": dict(prints=("topk = tf.topk(",)),
    "inspection/f_mesh_tuple": dict(prints=("return (", "mesh=Mesh(")),
    "inspection/f_nested_layout": dict(prints=("layout=ComposedLayout(", "outer=ShardLayout(")),
    "inspection/mixed": dict(prints=("@func", "@prim_func")),
    "inspection/control": dict(prints=("for i in range(0, 2, 1):", "if i < 1:")),
    "inspection/tuple_parameter": dict(prints=("saved: Tuple[",)),
    "inspection/dims_sharing_a_name": dict(
        prints=('_N_3 = DimVar("N", 1, 16)', '_N_2 = DimVar("N_2", 1, 4)', "2 * _N_3")
    ),
    "inspection/mixed_tuple_parameter": dict(
        prints=('_M = DimVar("M", 1, 8)', 'N_2 = DimVar("N", 1, 8)', "saved: Tuple[")
    ),
}
NAMED = (
    ParserCase(path=TILE_WINDOWS, name="ScanCopy", prints=("x[row, :]",)),
    NestedScanCopy(),
    SequentialScanCopy(),
    ParserCase(path=NEGATIVE_LITERALS, name="Backward", prints=("((32,), (-1,)) + 31", "(32,) + -32")),
)
CASES = cases(FIXTURES / "inspection", case_type=ParserCase, expected=EXPECTED) + NAMED
CASES = unique_parser_cases(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_parser_case(case: ParserCase) -> None:
    check_parser_case(case)


NEGATED_BOOLEAN_SHAPE = '''from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class NegatedBooleanShape:
    @func
    def run(x: Tensor[(-True,), "f32"]):
        return x
'''


def test_a_negated_boolean_is_no_dimension_literal() -> None:
    """``-True`` is ``-1`` in Python, but a dimension reads a minus only before an integer."""
    with pytest.raises(parser.ParseError, match="tensor_dim_expr"):
        reload(NEGATED_BOOLEAN_SHAPE, "NegatedBooleanShape")


CONSTANT_PAST_I64_SHAPE = '''from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 7)


@module(entry="run", target=cpu.Target())
class ConstantPastI64Shape:
    @func
    def run(x: Tensor[(4 + (N - 9223372036854775807 - 2),), "f32"]):
        return x
'''


def test_a_shape_isl_folds_past_i64_keeps_its_value() -> None:
    """Folding this shape's constants passes ``i64`` in isl, and each integer is read exactly."""
    module = reload(CONSTANT_PAST_I64_SHAPE, "ConstantPastI64Shape")
    (dim,) = module.entry_function().params[0].type.shape
    assert services.dim_range(dim) == (4 - 2**63, 11 - 2**63)
