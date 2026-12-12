"""Codegen for ``tir.memory.Fill`` — the zero-source ``elementwise``."""
from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

from .tensor_view import coord_ref, tensor_reference


def literal(value, dtype) -> str:
    """*value* as a C++ literal for an element of *dtype*: an integer keeps every digit."""
    if isinstance(dtype, expr.IntegerDType):
        return codegen.integer_literal(int(value), "LL" if dtype.bit_width == 64 else "")
    return context.float_literal(value)


@codegen.register(target.Target, codegen.Role.EMIT, memory.Fill)
def emit(call, ctx: context.Context) -> None:
    tensor, value = call.args[0], call.args[1]
    dst_n = tensor_reference(tensor, ctx)
    if isinstance(value, expr.Constant):
        capture, body = "", literal(value.value, tensor.type.dtype)
    else:
        capture, body = "&", coord_ref(value, ctx)
    ctx.emit(f"tilefoundry::ops::elementwise({dst_n}, [{capture}]() {{ return {body}; }});")


__all__: list[str] = []
