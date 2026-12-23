"""Emitters for the ``cp.async`` TIR ops.

``CopyAsync`` forwards to ``tilefoundry::ops::copy_async``; ``CpAsyncCommit`` /
``CpAsyncWait`` emit the group-fence PTX directly.
"""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context

from . import stmts


@codegen.register(target.Target, tir.async_copy.CopyAsync)
def emit_copy_async(stmt, ctx: context.Context) -> None:
    if not tir.async_copy.is_indexed_copy(stmt.args):
        ctx.emit_call("tilefoundry::ops::copy_async", *stmt.args[:2])
        return
    width = tir.async_copy.indexed_width(stmt.args[0].type, stmt.args[1].type)
    mesh_type = stmts.render_mesh_type(ctx.mesh_scopes[-1].mesh, ctx)
    fill = stmt.callable.fill
    rest = () if fill is None else (abi.float_literal(fill),)
    ctx.emit_call(f"tilefoundry::ops::copy_async<{mesh_type}, {width}>", *stmt.args[:3], *rest)


@codegen.register(target.Target, tir.async_copy.CpAsyncCommit)
def emit_commit(stmt, ctx: context.Context) -> None:
    ctx.emit('asm volatile("cp.async.commit_group;\\n" ::: "memory");')


@codegen.register(target.Target, tir.async_copy.CpAsyncWait)
def emit_wait(stmt, ctx: context.Context) -> None:
    n = stmt.callable.n
    ctx.emit(f'asm volatile("cp.async.wait_group %0;\\n" :: "n"({n}) : "memory");')


__all__: list[str] = []
