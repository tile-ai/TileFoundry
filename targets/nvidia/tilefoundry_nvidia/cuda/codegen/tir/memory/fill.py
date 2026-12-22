"""Codegen for ``tir.memory.Fill`` — the zero-source ``elementwise``."""
from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


def literal(value, dtype) -> str:
    """*value* as a C++ literal for an element of *dtype*: an integer keeps every digit."""
    if isinstance(dtype, expr.IntegerDType):
        return codegen.integer_literal(int(value), "LL" if dtype.bit_width == 64 else "")
    return context.float_literal(value)


@codegen.register(target.Target, codegen.Role.EMIT, memory.Fill)
def emit(stmt, ctx: context.Context) -> None:
    tensor, value = stmt.args[0], stmt.args[1]
    dst_n = ctx.expr(tensor)
    if isinstance(value, expr.Constant):
        capture, body = "", literal(value.value, tensor.type.dtype)
    else:
        capture, body = "&", ctx.scalar(value)
    ctx.emit(f"tilefoundry::ops::elementwise({dst_n}, [{capture}]() {{ return {body}; }});")


__all__: list[str] = []
