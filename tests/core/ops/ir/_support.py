"""Typed-node constructors used only by retained D6/D25 API tests."""

from __future__ import annotations

from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import expr, types


def make_call(op, input_types) -> expr.Call:
    """Build a Call over typed variables, with a placeholder for nullary ops.

    An input that is already an expression, such as a literal, is used as written.
    """
    args = tuple(
        (
            t if isinstance(t, expr.Expr) else expr.Var(type=t, name=f"x{i}")
            for i, t in enumerate(input_types)
        )
    )
    return expr.Call(
        type=args[0].type if args else types.TensorType.from_umat_scalar(), target=op, args=args
    )


def infer_call(op, *input_types):
    """Infer the result of one typed call without a target context."""
    call = make_call(op, input_types)
    return typeinfer.TypeInferVisitor().visit(call, typeinfer.TypeInferContext())
