"""Emitter for `tir.memory.Copy` — emits ``tilefoundry::ops::copy``.

One entry whatever the operands are: ``ops::copy`` reads width, alignment and
*count* off the two layouts, so a run-time extent is the op's business and not a
form it lacks. What is missing is on this side -- a plain operand is wrapped at
its envelope bound -- so a dynamic pair is handed views over the same data whose
layouts are their own at the run-time extents. That is what the retired
``ops::copy_n(src, dst, N)`` said with a third argument.
"""

from __future__ import annotations

from functools import partial

from tilefoundry import codegen
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context

from .tensor_view import alignment, emit_paired, layout_entry, render_layout_value


def is_shard(var) -> bool:
    layout = abi.materialised_layout(getattr(var.type, "layout", None))
    return isinstance(layout, types.ShardLayout)


def has_dyn_shape(var) -> bool:
    shape = getattr(getattr(var, "type", None), "shape", ())
    return expr.shape_has_dim_var(shape)


def run_time_layout(var, n, ctx: context.Context) -> str:
    """The layout *var* is copied through: its own layout at the run-time extents.

    A strided or swizzled window then copies the elements it names. A value with
    no stated layout is read as *n* contiguous elements.
    """
    layout = abi.materialised_layout(getattr(var.type, "layout", None))
    if layout is None:
        return f"cute::make_layout({n})"
    affine = types.get_nonswizzle_portion(layout)

    if not isinstance(affine, types.Layout) or (affine is not layout and not isinstance(layout.offset, int)):
        raise NotImplementedError(f"dynamic copy: no run-time layout for {layout!r}")

    entry = partial(layout_entry, dynamic_extents=ctx.dynamic_extents)
    return render_layout_value(layout, entry, entry)


@codegen.register(target.Target, memory.Copy)
def emit(stmt, ctx: context.Context) -> None:
    """Emit ``ops::copy`` with the bytes each operand's first element is proved to sit on.

    0 says unproved, and the op then asks the address before a wide move.
    """
    source, destination = stmt.args[0], stmt.args[1]
    op = f"tilefoundry::ops::copy<{alignment(source, ctx)}, {alignment(destination, ctx)}>"
    src_shard = is_shard(source)
    dst_shard = is_shard(destination)
    dyn = has_dyn_shape(source) or has_dyn_shape(destination)
    if dyn and not src_shard and not dst_shard:
        src = ctx.expr(source)
        dst = ctx.expr(destination)
        n = utils.shape_runtime_total(destination.type.shape, ctx.dynamic_extents)
        src_layout = run_time_layout(source, n, ctx)
        dst_layout = run_time_layout(destination, n, ctx)
        ctx.emit("{")
        ctx.indent()
        ctx.emit(f"auto tilefoundry_copy_src = cute::make_tensor({src}.data(), {src_layout});")
        ctx.emit(f"auto tilefoundry_copy_dst = cute::make_tensor({dst}.data(), {dst_layout});")
        ctx.emit(f"{op}(tilefoundry_copy_src, tilefoundry_copy_dst);")
        ctx.dedent()
        ctx.emit("}")
        return
    emit_paired(op, (source, destination), ctx)


__all__: list[str] = []
