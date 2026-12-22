"""Codegen for TIR Clamp — the pointwise entry with ``clamp_op`` as its ``fn``."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, codegen.Role.EMIT, tir.clamp.Clamp)
def emit(stmt, ctx: context.Context) -> None:
    src, dst = stmt.args
    op = stmt.callable
    src_n = ctx.expr(src)
    dst_n = ctx.expr(dst)
    ctx.emit(
        f"tilefoundry::ops::elementwise({dst_n}, tilefoundry::primitive::clamp_op{{"
        f"{float(op.min_val)}f, {float(op.max_val)}f}}, {src_n});"
    )


__all__: list[str] = []
