"""Verify TIR bindings and allocation placement."""

from __future__ import annotations

import pytest

from tilefoundry import verifier
from tilefoundry.ir import core, expr, types
from tilefoundry.passes import transforms


def _pf(*stmts) -> core.PrimFunction:
    return core.PrimFunction(name="fn", params=(), body=core.Sequential(body=stmts))


def test_binding_requires_fresh_var():
    """Repeated names produce distinct Vars in the DSL. Reusing the same object is invalid."""
    scalar = types.TensorType.from_shape((), storage="rmem")
    var = expr.Var(type=scalar, name="v")

    def binding():
        return core.LetStmt(var, expr.Constant(0, type=scalar))

    nested = core.Sequential(body=(binding(), core.Sequential(body=(binding(),))))
    with pytest.raises(expr.VerifyError, match="fresh Var"):
        verifier.verify_prim_function(_pf(nested))

    with pytest.raises(expr.VerifyError, match="fresh Var"):
        verifier.verify_prim_function(_pf(core.Sequential((binding(),)), core.Sequential((binding(),))))


def test_letstmt_rejects_type_mismatch():
    """var.type must equal type_of(value)."""
    t_reg = types.TensorType.from_scalar(expr.DType.f32, storage="rmem")
    t_shared = types.TensorType.from_scalar(expr.DType.f32, storage="smem")
    v = expr.Var(type=t_shared, name="v")
    with pytest.raises(expr.VerifyError, match="!= value.type"):
        verifier.verify_prim_function(_pf(core.LetStmt(v, expr.Constant(0.0, type=t_reg))))


def test_allocate_requires_a_tensor_type():
    """The DSL allocation grammar admits Tensor types only."""
    binding = expr.Var("buffer", type=types.TupleType.Void)
    with pytest.raises(expr.VerifyError, match="must have a TensorType"):
        verifier.verify_prim_function(_pf(core.Allocate(binding)))


def test_verify_rejects_non_ir_node():
    """Lowering recipes must be materialized before entering TIR expression fields."""
    tensor = types.TensorType.from_shape((4,), storage="rmem")
    source = expr.Var(type=tensor, name="source")
    recipe = transforms.View(base=source, starts=(), sizes=(4,), type=tensor)
    function = core.PrimFunction(
        name="recipe",
        params=(source,),
        body=core.Sequential(
            body=(
                core.LetStmt(
                    var=expr.Var(type=tensor, name="leaked"),
                    value=recipe,
                ),
            )
        ),
    )
    with pytest.raises(expr.VerifyError, match="non-IR node View"):
        verifier.verify_prim_function(function)
