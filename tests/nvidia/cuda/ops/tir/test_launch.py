"""Verify a mismatched launch in a flat iterable of TIR functions."""

from __future__ import annotations

import pytest

from tilefoundry import verifier
from tilefoundry.dsl import Tensor
from tilefoundry.ir import core, expr, tir, types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def test_launch_rejects_forwarded_type_mismatch() -> None:
    device_type = Tensor[(8,), 'f32', None, 'gmem']
    host_type = Tensor[(8,), "f32", types.Layout(shape=(8,), strides=(2,)), "gmem"]
    device_arg = expr.Var(type=device_type, name="device_arg")
    device = core.PrimFunction(
        name="device",
        params=(device_arg,),
        body=core.Sequential(body=()),
        target=cuda.Target("nvidia.h200_sxm"),
    )

    host_arg = expr.Var(type=host_type, name="host_arg")
    extent_type = Tensor[(), "i64", None, "rmem"]
    one = expr.Constant(type=extent_type, value=1)
    ref = core.FunctionRef((), device.name)
    launch = core.Evaluate(callable=tir.launch.Launch(), args=(ref, one, one, one, one, one, one, host_arg))
    host = core.PrimFunction(
        name="host",
        params=(host_arg,),
        body=core.Sequential(body=(launch,)),
        target=cpu.Target(),
    )

    with pytest.raises(expr.VerifyError, match=r"forwarded arg\[0\] type"):
        verifier.verify_module((host, device))
