"""Verification of a hand-built launch with a dynamic child-slot index."""

import pytest

from tilefoundry import verifier
from tilefoundry.ir import core, expr, tir, types
from tilefoundry.target import cpu


def test_verify_tir_launch_refuses_dynamic_index():
    tensor = expr.Var(
        "x", type=types.TensorType((8,), expr.DType.f32, types.Layout((8,), (1,)), expr.StorageKind.GMEM)
    )
    one = expr.Constant(1, type=types.TensorType.from_scalar(expr.DType.i64))
    launch = core.Evaluate(
        tir.launch.Launch(),
        (core.FunctionRef(("layers", None), "run"), *(one,) * 6, tensor),
    )
    host = core.PrimFunction("host", (tensor,), core.Sequential((launch,)), target=cpu.Target())
    with pytest.raises(expr.VerifyError, match="a launch index must be a constant"):
        verifier.verify_prim_function(host)
