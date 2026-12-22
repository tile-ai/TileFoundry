"""Emit the body of one CUDA kernel: its buffers, then its statements.

A kernel is handed pointers and the extents its parameter types leave open, so
the body starts by wrapping each pointer in the cute tensor the ops index. A
specialization prototype has no body of its own: its variants are branches of
the one kernel, chosen on the extent the pattern ranges over, because every
kernel in a translation unit runs at the geometry that unit states once.
"""

from __future__ import annotations

from tilefoundry.ir import core, expr, pattern, types, utils
from tilefoundry_nvidia.cuda.codegen import abi

from .memory import render_shard_layout_value


def wrap_buffer(param: expr.Var, ctx: "CudaEmitter") -> None:
    """Wrap one parameter's pointer in the tensor the body indexes it through.

    The layout is the envelope the whole dispatch range fits in, so one kernel
    covers every shape its type admits; a sharded parameter carries which part
    of that envelope this unit holds.
    """
    name = param.name
    total = utils.shape_numel_upper_bound(param.type.shape)
    layout = f"cute::make_layout(cute::Shape<cute::Int<{total}>>{{}})"
    pointer = f"cute::make_tensor(cute::make_gmem_ptr({name}), {layout})"
    shard = abi.materialised_layout(param.type.layout)
    if not isinstance(shard, types.ShardLayout):
        ctx.emit(f"auto {name}_tensor = {pointer};")
        return
    value = render_shard_layout_value(shard, ctx.dynamic_extents, param.type.storage, ctx)
    ctx.emit(f"auto {name}_tensor = tilefoundry::make_shard_tensor({pointer}, {layout}, {value});")


def emit_range_dispatch(fn, ctx: "CudaEmitter", emit_branch) -> None:
    """Emit the common range selection, delegating each selected variant body."""
    for index, variant in enumerate(fn.variants):
        declared = range_over_one_dimension(fn, variant)
        subject = dispatch_subject(fn, declared, ctx)
        opening = "if" if index == 0 else "} else if"
        ctx.emit(f"{opening} (({declared.lo} <= {subject}) && ({subject} <= {declared.hi})) {{")
        ctx.indent()
        emit_branch(variant)
        ctx.dedent()
    ctx.emit("} else {")
    ctx.indent()
    ctx.emit("__trap();")
    ctx.dedent()
    ctx.emit("}")


def range_over_one_dimension(fn: core.PrimFunction, variant: core.PrimFunction) -> pattern.Range:
    """The pattern selecting *variant*, which a branch can only be a range."""
    declared = variant.specializations[0]
    if not isinstance(declared, pattern.Range):
        raise NotImplementedError(
            f"CUDA dispatch: {fn.name!r} selects {variant.name!r} by "
            f"{type(declared).__name__}; only a range over one dimension is written"
        )
    return declared


def dispatch_subject(fn: core.PrimFunction, declared: pattern.Range, ctx: "CudaEmitter") -> str:
    """Where this kernel reads the dimension *pattern* ranges over."""
    subject = ctx.dynamic_extents.get(declared.dim_var)
    if subject is None:
        raise ValueError(
            f"CUDA dispatch: {fn.name!r} selects on {declared.dim_var!r}, which "
            f"no parameter's type leaves open, so the kernel is never told it"
        )
    return subject


__all__ = [
    "emit_range_dispatch",
    "wrap_buffer",
]
