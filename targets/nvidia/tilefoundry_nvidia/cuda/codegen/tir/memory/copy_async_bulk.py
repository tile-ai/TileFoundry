"""Emit ``CopyAsyncBulk`` through its one runtime entry."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context
from tilefoundry_nvidia.cuda.codegen.tir import mbarrier
from tilefoundry_nvidia.cuda.ir.tir import memory

from .tensor_view import emit_paired, render_mesh_type


@codegen.register(target.Target, memory.CopyAsyncBulk)
def emit(stmt, ctx: context.Context) -> None:
    bar = f"reinterpret_cast<uint64_t *>({mbarrier.barrier_word(stmt.args[2], ctx)})"
    mesh_type = render_mesh_type(ctx.mesh_scopes[-1].mesh, ctx)
    emit_paired(f"tilefoundry::ops::copy_async_bulk<{mesh_type}>", stmt.args[:2], ctx, (bar,))


__all__: list[str] = []
