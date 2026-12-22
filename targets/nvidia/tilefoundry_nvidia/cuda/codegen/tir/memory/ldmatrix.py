"""Emit the SM80 warp-cooperative shared-memory matrix load."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context
from tilefoundry_nvidia.cuda.ir.tir import memory


@codegen.register(target.Target, codegen.Role.EMIT, memory.LdMatrix)
def emit(stmt, ctx: context.Context) -> None:
    src = ctx.expr(stmt.args[0])
    dst = ctx.expr(stmt.args[1])
    ctx.emit(f"tilefoundry::ops::ldmatrix({src}, {dst});")


__all__: list[str] = []
