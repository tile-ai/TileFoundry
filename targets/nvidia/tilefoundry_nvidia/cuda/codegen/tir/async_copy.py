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

from .memory import emit_paired, render_view_type


def tensor_expr(var, ctx: context.Context) -> str:
    base = ctx.name_for(var)
    return f"{base}_tensor" if ctx.is_kernel_param(var) else base


def source_origin(var, ctx: context.Context) -> context.Origin | None:
    """Where the source *var* of a copy starts in a kernel parameter; None when it reads none."""
    if ctx.is_kernel_param(var):
        return context.Origin(ctx.name_for(var), 0, 0)
    return ctx.origin(var)


def misread(origin: context.Origin, operands: str = "", width: int | None = None) -> str:
    """The launcher's test that a copy reading *origin* starts on the boundary it reads on.

    The boundary is the runtime's answer for the *operands* types, or *width*
    when the copy was handed one. No boundary passes 16 bytes, so only the
    offset and step modulo 16 are kept.
    """
    name = origin.parameter
    args = (f'"{name}"', name, str(origin.offset % 16), str(math.gcd(origin.step, 16)))
    if width is not None:
        args = (*args, str(width))
    return (
        f"if (const char* error = tilefoundry::ops::copy_async_misread{operands}"
        f"({', '.join(args)})) return error;"
    )


def reads_source(fill: float | None) -> bool:
    """Whether an indexed copy with *fill* reads its source even when every index misses it.

    Without a fill, a row the index misses reads row 0. With a fill of 0 it
    reads no byte of the source, and with any other it writes the fill in
    shared memory, so the copy may read nothing at all.
    """
    return fill is None


def same_operands(names: list[str], aliases: tuple[str, str]) -> str:
    """The kernel's assertion that the copy of *names* reads as the launcher's *aliases* do.

    Each operand projects to the view of its alias, and the source's slices
    start on the boundary the launcher tested.
    """
    actual = ", ".join(f"decltype({name})" for name in names)
    views = " && ".join(
        f"std::is_same_v<tilefoundry::local_view_t<decltype({name})>, "
        f"tilefoundry::local_view_t<{alias}>>"
        for name, alias in zip(names, aliases, strict=True)
    )
    start = (
        f"tilefoundry::ops::copy_async_start<{actual}>() == "
        f"tilefoundry::ops::copy_async_start<{', '.join(aliases)}>()"
    )
    return (
        f"static_assert({views} && {start}, "
        '"tilefoundry::ops::copy_async: the launcher checks other operands");'
    )


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CopyAsync)
def emit_copy_async(call, ctx: context.Context) -> None:
    if tir.async_copy.is_indexed_copy(call.args):
        src = tensor_expr(call.args[0], ctx)
        dst = tensor_expr(call.args[1], ctx)
        index = tensor_expr(call.args[2], ctx)
        width = tir.async_copy.indexed_width(call.args[0].type, call.args[1].type)
        mesh_type = next(reversed(ctx.mesh_aliases.values()))[0]
        fill = call.target.fill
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
        origin = source_origin(call.args[0], ctx)
        if origin is not None and ctx.runs_every_launch() and reads_source(fill):
            ctx.check_at_launch(misread(origin, width=width))
        return
    origin = source_origin(call.args[0], ctx)
    src_type, dst_type = (render_view_type(operand.type, ctx) for operand in call.args[:2])
    if origin is None or src_type is None or dst_type is None or not ctx.runs_every_launch():
        emit_paired("tilefoundry::ops::copy_async", call.args[:2], ctx)
        return
    name = ctx.operand_types((src_type, dst_type))
    aliases = (f"{name}_src", f"{name}_dst")
    emit_paired(
        "tilefoundry::ops::copy_async",
        call.args[:2],
        ctx,
        then=lambda names: (same_operands(names, aliases),),
    )
    ctx.check_at_launch(misread(origin, operands=f"<{', '.join(aliases)}>"))


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CpAsyncCommit)
def emit_commit(call, ctx: context.Context) -> None:
    ctx.emit('asm volatile("cp.async.commit_group;\\n" ::: "memory");')


@codegen.register(target.Target, codegen.Role.EMIT, tir.async_copy.CpAsyncWait)
def emit_wait(call, ctx: context.Context) -> None:
    n = call.target.n
    ctx.emit(f'asm volatile("cp.async.wait_group %0;\\n" :: "n"({n}) : "memory");')


__all__: list[str] = []
