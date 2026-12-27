"""Codegen for TIR Clamp — the pointwise entry with ``clamp_op`` as its ``fn``."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context


@codegen.register(target.Target, tir.clamp.Clamp)
def emit(stmt, ctx: context.Context) -> None:
    src, dst = stmt.args
    bounds = f"{abi.float_literal(stmt.callable.min_val)}, {abi.float_literal(stmt.callable.max_val)}"
    ctx.emit_call("tilefoundry::ops::elementwise", dst, f"tilefoundry::primitive::clamp_op{{{bounds}}}", src)


__all__: list[str] = []
