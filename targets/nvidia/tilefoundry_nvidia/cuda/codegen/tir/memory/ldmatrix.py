"""Emit the SM80 warp-cooperative shared-memory matrix load."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context
from tilefoundry_nvidia.cuda.ir.tir import memory


@codegen.register(target.Target, memory.LdMatrix)
def emit(stmt, ctx: context.Context) -> None:
    ctx.emit_call("tilefoundry::ops::ldmatrix", *stmt.args[:2])


__all__: list[str] = []
