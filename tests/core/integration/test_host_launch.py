"""Invalid symbolic launch extents at the host boundary."""

from __future__ import annotations

import pytest

from tilefoundry.dsl import *
from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import core, expr, tir, types
from tilefoundry.target import cpu


def _launch_entry_with_grid_x(extent, *, ref=None):
    """A standalone CPU entry whose launch uses *extent* as ``grid_x``."""
    t = TensorType(shape=(8,), dtype=DType.f32, layout=types.Layout((8,)), storage="gmem")
    a = expr.Var(type=t, name="a")
    i64 = TensorType.from_scalar(DType.i64, storage=StorageKind.RMEM)
    one = expr.Constant(type=i64, value=1)
    ref = core.FunctionRef((), "dev") if ref is None else ref
    args = (ref, extent, one, one, one, one, one, a)
    body = core.Sequential(body=(core.Evaluate(callable=tir.launch.Launch(), args=args),))
    return core.PrimFunction(name="host", params=(a,), body=body, target=cpu.Target())


def test_launch_extent_rejects_raw_dimvar() -> None:
    """A grid/block extent slot must be an Expr.

    A grid/block extent slot must be an Expr; a raw ``DimVar`` Op (which is
    not an Expr) is rejected by verify ([tir §1.3](docs/spec/tir.md#13-primfunction)).
    """
    entry = _launch_entry_with_grid_x(DimVar("S", 1, 7))
    with pytest.raises(expr.VerifyError, match="non-IR node DimVar"):
        typeinfer.infer_prim_function(entry)


def test_launch_extent_rejects_external_shapeof() -> None:
    """A grid/block ``ShapeOf`` extent must reference a visible tensor Var."""
    external = expr.Var(
        type=TensorType(shape=(8,), dtype=DType.f32, layout=types.Layout((8,)), storage="gmem"),
        name="y_external",
    )
    bad = core.ShapeOf(
        type=TensorType.from_scalar(DType.i32, storage=StorageKind.RMEM),
        param=external,
        axis=0,
    )
    entry = _launch_entry_with_grid_x(bad)
    with pytest.raises(expr.VerifyError, match="y_external is used outside the scope that binds it"):
        typeinfer.infer_prim_function(entry)


@pytest.mark.parametrize("with_operand", (False, True))
def test_launch_requires_a_function_reference(with_operand) -> None:
    var = expr.Var(type=types.TensorType.from_scalar(DType.i64), name="callee")
    args = (var,) if with_operand else ()
    stmt = core.Evaluate(tir.launch.Launch(), args)
    fn = core.PrimFunction("host", (var,), core.Sequential((stmt,)), target=cpu.Target())

    with pytest.raises(expr.VerifyError, match=r"args\[0\] must be a FunctionRef callee"):
        typeinfer.infer_prim_function(fn)


def test_standalone_launch_checks_abi_without_resolving_callee() -> None:
    extent = expr.Constant(1, type=types.TensorType.from_scalar(DType.i64))
    typeinfer.infer_prim_function(_launch_entry_with_grid_x(extent))


def test_standalone_launch_rejects_dynamic_index() -> None:
    extent = expr.Constant(1, type=types.TensorType.from_scalar(DType.i64))
    entry = _launch_entry_with_grid_x(extent, ref=core.FunctionRef(("layers", None), "run"))

    with pytest.raises(expr.VerifyError, match="a launch index must be a constant"):
        typeinfer.infer_prim_function(entry)
