"""CUDA selection over the broadcast axes shared by all three register inputs."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

from .arith import broadcast_operands


@codegen.register(target.Target, tir.where.Where)
def emit(stmt, ctx: context.Context) -> None:
    cond, lhs, rhs, dst = stmt.args
    names = broadcast_operands(dst, (("cond", cond), ("lhs", lhs), ("rhs", rhs)), ctx)
    ctx.emit_call("tilefoundry::ops::elementwise", dst, "tilefoundry::primitive::select_op{}", *names)


__all__: list[str] = []
