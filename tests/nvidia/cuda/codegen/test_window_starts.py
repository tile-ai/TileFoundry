"""A window started at integer arithmetic is emitted as the window started at its value."""

from __future__ import annotations

from pathlib import Path

from tilefoundry import cli, codegen, passes
from tilefoundry_nvidia import cuda

_STARTS = Path(__file__).parents[1] / "fixtures" / "codegen" / "window_start_values.py"


def _source(selection: str) -> str:
    """The CUDA source a program in the starts fixture emits, with its module's name taken out."""
    module = cli.load_authored_ir(f"{_STARTS}:{selection}")
    module = passes.default_pipeline(module).run(module)
    root = codegen.build_context(module)
    (group,) = [group for group in root.groups if isinstance(group.target, cuda.Target)]
    context = group.target.resolve(codegen.EmitContext, root.for_group(group))
    source = group.target.resolve(codegen.LinkableModule, module, group.functions, context).source
    return source.replace(f"{len(selection)}{selection}", "")


def test_a_window_started_at_arithmetic_emits_as_at_its_value() -> None:
    """The copy's coordinate and the launch check read the start as its value."""
    assert _source("StagedArithmetic") == _source("StagedLiteral")


def test_a_runtime_start_divided_by_a_negative_literal_emits_as_python_divides() -> None:
    """``index + 7 // (0 - 3) + 3`` is emitted as ``index + -3 + 3``, not with C's ``/``."""
    assert _source("FlooredArithmetic") == _source("FlooredLiteral")
