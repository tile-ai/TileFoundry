"""Analyze obtains its complete dependency closure from the Target value."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from tilefoundry import analysis, cli, target
from tilefoundry.ir import core


@dataclass(frozen=True)
class _AnalysisTarget(target.Target):
    name: ClassVar[str] = "test.analysis"
    services: tuple[target.Analyzer, ...] = ()

    def get_analyzer(self, selector: str) -> target.Analyzer:
        for service in self.services:
            if service.selector == selector:
                return service
        return super().get_analyzer(selector)


RMSNORM = f"{Path(__file__).parents[1] / 'analysis/rmsnorm.py'}:RmsnormModule"


def _module(tgt: target.Target) -> tuple[core.Module, object]:
    function = cli.load_authored_ir(RMSNORM).entry_function()
    return core.Module("rmsnorm", (function,), function.name, target=tgt), function


def test_analyze_runs_dependency_union_once() -> None:
    ran: list[tuple[str, int]] = []

    def service(selector: str, requires: tuple[str, ...] = ()) -> target.Analyzer:
        return target.Analyzer(
            selector,
            lambda function, _context: ran.append((selector, id(function))),
            requires=requires,
        )

    tgt = _AnalysisTarget(
        (
            service("base"),
            service("left", ("base",)),
            service("right", ("base",)),
            service("top", ("left", "right")),
        )
    )
    module, function = _module(tgt)

    result = analysis.analyze(*analysis.check_program(module, function), analysis=("left", "top", "right", "left"))

    assert result.analyses == ("left", "top", "right")
    assert result.executed == ("base", "left", "right", "top")
    assert [selector for selector, _function in ran] == list(result.executed)
    assert {function for _selector, function in ran} == {id(result.function)}
