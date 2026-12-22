"""Emitter for the ``Dot`` TIR stmt — one uniform runtime call."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

DOT = "tilefoundry::ops::dot"


@codegen.register(target.Target, tir.dot.Dot)
def emit(stmt, ctx: context.Context) -> None:
    operands = ", ".join(ctx.expr(arg) for arg in stmt.args)
    ctx.emit(f"{DOT}({operands});")


__all__: list[str] = []
