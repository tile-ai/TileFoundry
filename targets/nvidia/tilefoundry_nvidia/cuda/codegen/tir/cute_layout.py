"""One recursive renderer for a CuTe layout, in its type and value forms.

A layout is an int-tuple shape and an int-tuple stride; sub-tuples nest
``cute::Shape`` / ``cute::make_shape`` with them, recursively. Every emitter
spells a layout through these two functions, so a nested mode -- an operand
tile, a multi-topology mesh -- renders everywhere a flat one does.
"""

from __future__ import annotations

from tilefoundry.ir import expr, types
from tilefoundry_nvidia.cuda.codegen import context


def nest_types(values, tag):
    return ", ".join(
        f"{tag}<{nest_types(value, tag)}>" if isinstance(value, tuple) else static_int(value)
        for value in values
    )


def static_int(value) -> str:
    """``cute::Int`` of a static int; a type cannot state any other entry."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise NotImplementedError(
            f"CUDA layout type: entry {value!r} is not a static int, and a "
            "cute::Layout type states only compile-time numbers"
        )
    return f"cute::Int<{value}>"


def render_layout_type(shape, stride) -> str:
    """The ``cute::Layout`` type of int-tuple *shape* and *stride*."""
    return (
        f"cute::Layout<cute::Shape<{nest_types(shape, 'cute::Shape')}>, "
        f"cute::Stride<{nest_types(stride, 'cute::Stride')}>>"
    )


def nest_values(values, ctx: context.Context, tag: str) -> str:
    return ", ".join(
        f"{tag}({nest_values(value, ctx, tag)})" if isinstance(value, tuple) else entry_value(value, ctx)
        for value in values
    )


def entry_value(value, ctx: context.Context) -> str:
    """One shape or stride entry: a number is part of the C++ type, any other is read at run time.

    ``None`` is a mesh extent the launch provides.
    """
    if value is None:
        return "tilefoundry::topology_size<tilefoundry::TopologyLevel::cta>()"
    static = expr.static_dim_value(value)
    return f"cute::Int<{static}>{{}}" if static is not None else ctx.scalar(value)


def render_layout_value(layout: types.LayoutBase, ctx: context.Context) -> str:
    """The CuTe value of *layout*, as it is stated.

    A swizzle is not expressible as strides, so it stays composed over the layout underneath.
    CuTe states the single rank-0 address as a singleton mode.
    """
    swizzle = types.get_swizzle_portion(layout)
    if swizzle is not None:
        return (
            f"cute::make_composed_layout("
            f"cute::Swizzle<{swizzle.bits}, {swizzle.base}, {swizzle.shift}>{{}}, "
            f"cute::Int<{int(layout.offset)}>{{}}, {render_layout_value(layout.outer, ctx)})"
        )
    if not isinstance(layout, types.Layout):
        raise NotImplementedError(f"no CuTe layout value for {type(layout).__name__}")
    if not layout.shape:
        return "cute::make_layout(cute::Shape<cute::Int<1>>{}, cute::Stride<cute::Int<0>>{})"
    return (
        f"cute::make_layout(cute::make_shape({nest_values(layout.shape, ctx, 'cute::make_shape')}), "
        f"cute::make_stride({nest_values(layout.strides, ctx, 'cute::make_stride')}))"
    )


__all__ = ["render_layout_type", "render_layout_value"]
