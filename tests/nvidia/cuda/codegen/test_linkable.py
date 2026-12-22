"""A translation unit is assembled from its functions, in one place."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, special
from tilefoundry import codegen

SQUARE = Path(__file__).parents[1] / "fixtures" / "tir" / "square.py"


def _param_types(parameter_list: str) -> list[str]:
    """The C++ types of a parameter list, with any parameter names dropped."""
    inner = parameter_list[parameter_list.index("(") + 1 : parameter_list.rindex(")")]
    return [part.strip().rsplit(" ", 1)[0].strip() for part in inner.split(",")]


def _host_unit(square) -> codegen.LinkableModule:
    """The host translation unit of a module whose entry launches a shape-dispatched kernel."""
    entry = square.entry_function()
    root = codegen.build_context(square)
    group = next(group for group in root.groups if entry in group.functions)
    emitter = entry.target.resolve(codegen.CppEmitter, root, group)
    emitter.visit(entry)
    return emitter.finish()


class LinkableCase(Case):
    """The host translation unit emitted for one program."""


@case
class SquareHostUnit(LinkableCase):
    path: Path = SQUARE

    def guard(self, state, problems):
        source = _host_unit(state).source
        symbol = codegen.mangle(state, state.entry_function())
        problems.run("entry declaration matches definition", self.entry_declaration_matches_definition, source, symbol)

    @staticmethod
    def entry_declaration_matches_definition(source, symbol):
        declaration, definition = re.findall(rf"^void {symbol}\([^\n]*\)", source, re.MULTILINE)
        assert _param_types(declaration) == _param_types(definition)
        assert source.index(declaration + ";") < source.index(definition + " {")
        assert source.index("#include") < source.index(declaration + ";")


CASES = special(LinkableCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_linkable_case(case: LinkableCase) -> None:
    check_case(case)
