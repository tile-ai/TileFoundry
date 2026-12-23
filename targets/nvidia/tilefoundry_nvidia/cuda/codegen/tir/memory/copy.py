"""Emit the CUDA copy of two typed tensor views."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, memory.Copy)
def emit(stmt, ctx: context.Context) -> None:
    source, destination = stmt.args
    ctx.emit_call("tilefoundry::ops::copy", source, destination)


__all__: list[str] = []
