"""Emitters for the ``cp.async`` TIR ops.

``CopyAsync`` forwards to ``tilefoundry::ops::copy_async``; ``CpAsyncCommit`` /
``CpAsyncWait`` emit the group-fence PTX directly.
"""

from __future__ import annotations

import math

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

from .memory import emit_paired


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CopyAsync)
def emit_copy_async(stmt, ctx: context.Context) -> None:
    if tir.async_copy.is_indexed_copy(stmt.args):
        src = ctx.expr(stmt.args[0])
        dst = ctx.expr(stmt.args[1])
        index = ctx.expr(stmt.args[2])
        width = tir.async_copy.indexed_width(stmt.args[0].type, stmt.args[1].type)
        mesh_type = next(reversed(ctx.mesh_aliases.values()))[0]
        fill = stmt.callable.fill
        suffix = ""
        if fill is not None:
            if math.isinf(fill):
                literal = "__int_as_float(0xff800000)" if fill < 0 else "__int_as_float(0x7f800000)"
            elif math.isnan(fill):
                literal = "__int_as_float(0x7fc00000)"
            else:
                literal = context.float_literal(fill)
            suffix = f", {literal}"
        ctx.emit(
            f"tilefoundry::ops::copy_async<{mesh_type}, {width}>({src}, {dst}, {index}{suffix});"
        )
        return
    emit_paired("tilefoundry::ops::copy_async", stmt.args[:2], ctx)


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CpAsyncCommit)
def emit_commit(stmt, ctx: context.Context) -> None:
    ctx.emit('asm volatile("cp.async.commit_group;\\n" ::: "memory");')


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CpAsyncWait)
def emit_wait(stmt, ctx: context.Context) -> None:
    n = stmt.callable.n
    ctx.emit(f'asm volatile("cp.async.wait_group %0;\\n" :: "n"({n}) : "memory");')


__all__: list[str] = []
