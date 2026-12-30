"""Effect-ful TIR Op ``tir.memory.Fill``.

Fills ``tensor`` with the rank-0 scalar ``value`` (in-place memory
write). Wrapped by ``Evaluate(Fill, ...)`` in Stmt position.
"""

from __future__ import annotations

from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import expr, pattern, types


@expr.register_op(dialect='T', category='memory')
class Fill(expr.Op):
    """Fills ``tensor`` element-wise with ``value`` (rank-0 scalar)."""

    execution_mesh = pattern.memory_execution_mesh()

    tensor = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.WRITE,
        pattern=pattern.operand_tile(0, execution_mesh=execution_mesh),
    )
    value = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ, pattern=pattern.is_scalar_tensor())


access.register_relation(Fill)(access.identity_relations)


@typeinfer.register(Fill)
def _(call: "Call", ctx: "typeinfer.TypeInferContext") -> types.TupleType:
    t_ty = ctx.type_of(call.args[0])
    value = call.args[1]
    v_ty = ctx.type_of(value)
    dtype = t_ty.dtype
    if v_ty.dtype != dtype:
        ctx.error(call, f"Fill dtype mismatch: {v_ty.dtype} vs {dtype}")
    if isinstance(dtype, expr.IntegerDType) and isinstance(value, expr.Constant):
        number = value.value
        limit = 1 << (dtype.bit_width - int(dtype.signed))
        lower = -limit if dtype.signed else 0
        if not isinstance(number, (int, float)) or not lower <= number < limit or (
            isinstance(number, float) and not number.is_integer()
        ):
            ctx.error(call, f"Fill literal {number!r} cannot be represented exactly as {dtype.name}")
    return types.TupleType.Void


__all__ = ["Fill"]
