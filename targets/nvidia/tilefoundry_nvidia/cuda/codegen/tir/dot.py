"""Emitter for the ``Dot`` TIR stmt — one uniform runtime call."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, tir.dot.Dot)
def emit(stmt, ctx: context.Context) -> None:
    ctx.emit_call("tilefoundry::ops::dot", *stmt.args)


__all__: list[str] = []
