"""TIR verifier guards reached only when calling verification on constructed IR."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.common import _lower_for_build
from tilefoundry import cli, verifier
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, tir, types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def test_verifier_rejects_recursive_tir_call():
    call = core.Evaluate(core.FunctionRef((), "caller"), ())
    caller = core.PrimFunction("caller", (), core.Sequential((call,)), target=cuda.Target("nvidia.h200_sxm"))
    module = core.Module("Calls", (caller,))
    with pytest.raises(expr.VerifyError, match="recursion not allowed"):
        verifier.verify_prim_function(caller, ctx=valuation.Context(module, caller))


def test_verifier_rejects_noninteger_slot_index():
    source = Path(__file__).parents[1] / "schedule/hir_module_instances.py"
    lowered = _lower_for_build(cli.load_authored_ir(str(source)))
    index = expr.Constant(0.5, type=types.TensorType.from_scalar(expr.DType.f32))
    target = core.FunctionRef(("layers", None), None)
    root = replace(lowered.lookup("gemm"), body=core.Sequential((core.Evaluate(target, (index,)),)))
    functions = tuple(
        root if function is lowered.lookup("gemm") else function for function in lowered.functions
    )
    malformed = replace(lowered, functions=functions)
    with pytest.raises(expr.VerifyError, match="index must be an integer scalar"):
        verifier.verify_module(malformed)


def test_standalone_launch_checks_abi_without_resolving_the_callee():
    """[tir §1.3](docs/spec/tir.md#13-primfunction): ctx=None resolves no reference."""
    argument = expr.Var(
        "x", type=types.TensorType((2,), expr.DType.f32, types.Layout((2,), (1,)), expr.StorageKind.GMEM)
    )
    one = expr.Constant(1, type=types.TensorType.from_scalar(expr.DType.i64))
    launch = core.Evaluate(
        tir.launch.Launch(), (core.FunctionRef((), "nonexistent_device"), *(one,) * 6, argument)
    )
    host = core.PrimFunction("host", (argument,), core.Sequential((launch,)), target=cpu.Target())
    verifier.verify_prim_function(host)
