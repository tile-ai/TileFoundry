"""Scheduling tir verifier checks."""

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


@pytest.mark.parametrize(
    "wrong,refused",
    [
        ("count", "arg count"),
        ("type", r"arg\[0\] type"),
        ("recursion", "recursion not allowed"),
        ("device-launch", "a launch must be in a CPU function"),
    ],
)
def test_verifier_rejects_malformed_tir_calls(wrong, refused):
    param = expr.Var("x", type=types.TensorType.from_scalar(expr.DType.f32))
    callee = core.PrimFunction("callee", (param,), core.Sequential(()), target=cuda.Target("nvidia.h200_sxm"))
    args = () if wrong == "count" else (expr.Constant(0, type=types.TensorType.from_scalar(expr.DType.i32)),)
    named = "caller" if wrong == "recursion" else "callee"
    call = core.Evaluate(core.FunctionRef((), named), () if wrong == "recursion" else args)
    if wrong == "device-launch":
        one = expr.Constant(1, type=types.TensorType.from_scalar(expr.DType.i64))
        call = core.Evaluate(tir.launch.Launch(), (core.FunctionRef((), "callee"), *(one,) * 6, param))
    caller_params = (param,) if wrong == "device-launch" else ()
    caller = core.PrimFunction("caller", caller_params, core.Sequential((call,)), target=callee.target)
    module = core.Module("Calls", (callee, caller))
    ctx = None if wrong == "device-launch" else valuation.Context(module, caller)
    with pytest.raises(expr.VerifyError, match=refused):
        verifier.verify_prim_function(caller, ctx=ctx)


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



def test_standalone_launch_checks_local_abi_without_resolving_the_callee():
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
    shared = expr.Var("x", type=replace(argument.type, storage=expr.StorageKind.SMEM))
    invalid = replace(
        host,
        params=(shared,),
        body=core.Sequential((replace(launch, args=(*launch.args[:-1], shared)),)),
    )
    with pytest.raises(expr.VerifyError, match="must be in global or host memory"):
        verifier.verify_prim_function(invalid)
