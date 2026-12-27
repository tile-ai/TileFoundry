"""Host lowering checks for entries containing several CUDA launches."""

from __future__ import annotations

import pytest

from tilefoundry import codegen, verifier
from tilefoundry.dsl import *
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, tir
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _tensor(name: str, shape=(8,)) -> expr.Var:
    return expr.Var(
        name=name,
        type=TensorType(
            shape=shape,
            dtype=DType.f32,
            layout=Layout(shape),
            storage=StorageKind.GMEM,
        ),
    )


def _device(name: str) -> core.PrimFunction:
    return core.PrimFunction(
        name=name,
        params=(_tensor("a"),),
        body=core.Sequential(body=()),
        target=cuda.Target("nvidia.h200_sxm"),
    )


def _launch(device: core.PrimFunction, *args: expr.Var, block: int = 32) -> core.Evaluate:
    ref = core.FunctionRef((), device.name)
    i64 = TensorType.from_scalar(DType.i64, storage=StorageKind.RMEM)
    one = expr.Constant(type=i64, value=1)
    block_expr = expr.Constant(type=i64, value=block)
    return core.Evaluate(
        callable=tir.launch.Launch(),
        args=(ref, one, one, one, block_expr, one, one, *args),
    )


def _module(devices, launches, params) -> tuple[core.Module, core.PrimFunction]:
    host = core.PrimFunction(
        name="host",
        params=tuple(params),
        body=core.Sequential(body=tuple(launches)),
        target=cpu.Target(),
    )
    return core.Module(name="multi", functions=(*devices, host), entry="host"), host


def _source(devices, launches, params) -> str:
    mod, host = _module(devices, launches, params)
    written = {}
    for ref, scope in valuation.collect_functions(mod).items():
        written[id(scope.function)] = codegen.build_function(mod, ref, scope, written)
    return host.target.resolve(codegen.LinkableModule, mod, (written[id(host)],)).source


def test_undeclared_launch_arg_rejected() -> None:
    device = _device("device")
    outside = _tensor("outside")
    _, host = _module((device,), (_launch(device, outside),), (_tensor("a"),))
    with pytest.raises(expr.VerifyError, match="outside is used outside the scope that binds it"):
        verifier.verify_prim_function(host)


def test_device_function_launches_twice() -> None:
    a = _tensor("a")
    device = _device("device")
    source = _source((device,), (_launch(device, a, block=32), _launch(device, a, block=64)), (a,))
    mod, _ = _module((device,), (), ())
    symbol = f"{codegen.mangle(mod, core.FunctionRef((), "device"))}_launch"
    assert source.count(f'extern "C" const char* {symbol}') == 1
    assert source.count(f"{symbol}(a.data_ptr()") == 2
