"""A relabelled selection that starts at thread 0 runs behind the runtime's ``contains`` guard."""

from __future__ import annotations

from pathlib import Path

from tests.common import lower
from tilefoundry import cli
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen

CODEGEN = Path(__file__).parents[1] / "fixtures" / "codegen"


def test_a_relabelled_head_is_guarded() -> None:
    module = cli.load_authored_ir(str(CODEGEN.parent.parent / "codegen/relabelled_head.py"))
    lowered = lower(module)
    (kernel,) = [function for function in lowered.functions if isinstance(function.target, cuda.Target)]
    emitter = codegen.CudaEmitter(target=kernel.target)
    context = emitter.context()
    emitter.visit(kernel.body, context)
    assert context.source().count("if (tilefoundry::contains(") == 1
