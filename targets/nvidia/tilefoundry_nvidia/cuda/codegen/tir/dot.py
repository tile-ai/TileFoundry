"""Emitter for the ``Dot`` TIR stmt — one uniform runtime call."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target

DOT = "tilefoundry::ops::dot"


@codegen.register(target.Target, tir.dot.Dot)
def emit(stmt, ctx: "CudaEmitter") -> None:
    if not 3 <= len(stmt.args) <= 4:
        raise ValueError(
            f"tir.tensor.Dot: three operands plus an optional workspace, "
            f"got {len(stmt.args)} arguments"
        )
    operands = ", ".join(ctx.expr(arg) for arg in stmt.args)
    ctx.emit(f"{DOT}({operands});")


__all__: list[str] = []
