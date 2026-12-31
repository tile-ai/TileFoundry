"""Check expression and statement boundaries during type inference.

See [hir §1.2](docs/spec/hir.md#12-loopregion).
"""

from __future__ import annotations

import pytest

from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import core, expr, tir, types


def test_loop_cannot_yield_more_values_than_parameters():
    """Each yielded value must have a corresponding parameter."""
    vector = types.TensorType.from_shape((8,), expr.DType.f32)
    params = tuple(expr.Var(type=vector, name=f"p{i}") for i in range(4))
    region = core.LoopRegion(
        type=vector,
        induction_var=expr.Var(type=types.TensorType.from_shape((), expr.DType.i64), name="i"),
        params=params,
        args=tuple(expr.Var(type=vector, name=f"x{i}") for i in range(4)),
        body=params[0],
        yield_values=(params[0],) * 5,
        extent=8,
        step=1,
    )

    with pytest.raises(expr.IRError, match="LoopRegion yields 5 values but has 4 params"):
        typeinfer.inference_type(region)


def test_hir_body_rejects_nested_statement() -> None:
    result = types.TupleType.Void
    body = expr.Tuple((core.Return(),), type=result)
    fn = core.Function.from_parts(name="broken", params=(), body=body, return_type=result)

    with pytest.raises(expr.IRError, match="expected an Expr, got Stmt node Return"):
        typeinfer.inference_type(fn)


def test_inference_type_rejects_standalone_statement() -> None:
    with pytest.raises(expr.IRError, match="^expected an Expr, got Stmt node Sequential$"):
        typeinfer.inference_type(core.Sequential(()))


def test_evaluate_rejects_value_op() -> None:
    tensor = expr.Var("tensor", type=types.TensorType.from_shape((8,)))
    stmt = core.Evaluate(tir.memory.PtrOf(), (tensor,))
    fn = core.PrimFunction("invalid_evaluate", (tensor,), core.Sequential((stmt,)))

    with pytest.raises(expr.IRError, match="Evaluate: a statement invocation must return Void"):
        typeinfer.inference_type(fn)
