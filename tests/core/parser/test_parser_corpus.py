"""Core inspection programs parsed and printed once per input."""

from pathlib import Path

import pytest
import torch

from tests.core._corpus import case
from tests.core.parser._parser_case import ParserCase, check_parser_case, unique_parser_cases
from tilefoundry import cli, services
from tilefoundry.interfaces import evaluator

FIXTURES = Path(__file__).parents[1] / "fixtures"
TILE_WINDOWS = FIXTURES / "shapes/tile_window_syntax.py"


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


NAMED = (
    ParserCase(path=TILE_WINDOWS, name="ScanCopy", prints=("x[row, :]",)),
    NestedScanCopy(),
    SequentialScanCopy(),
)
CASES = NAMED
CASES = unique_parser_cases(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_parser_case(case: ParserCase) -> None:
    check_parser_case(case)


def test_a_shape_isl_folds_past_i64_keeps_its_value():
    """An affine shape keeps its interval when constant folding passes i64."""
    module = cli.load_authored_ir(str(Path(__file__).with_name("constant_past_i64_shape.py")))
    (dimension,) = module.entry_function().params[0].type.shape
    assert services.dim_range(dimension) == (4 - 2**63, 11 - 2**63)
