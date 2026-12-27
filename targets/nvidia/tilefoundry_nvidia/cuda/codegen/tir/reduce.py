"""Codegen for the Reduce TIR stmt — emits the uniform runtime reduce call."""

from __future__ import annotations

from types import MappingProxyType

from tilefoundry import codegen, services
from tilefoundry.ir import expr, tir, types
from tilefoundry.ir.types import int_tuple
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context

REDUCE_TAG = MappingProxyType({
    expr.ReduceKind.MEAN: "tilefoundry::ops::mean_op",
    expr.ReduceKind.SUM: "tilefoundry::primitive::add_op",
    expr.ReduceKind.ABS_MAX: "tilefoundry::ops::absmax_op",
    expr.ReduceKind.MAX: "tilefoundry::primitive::max_op",
    expr.ReduceKind.MIN: "tilefoundry::primitive::min_op",
})


def mode_extent(mode):
    """Product of one top-level mode's leaves, skipping static ones."""
    if not isinstance(mode, tuple):
        return mode
    result = 1
    for leaf in int_tuple.flatten_to_tuple(mode):
        if expr.static_dim_value(leaf) == 1:
            continue
        left, right = expr.static_dim_value(result), expr.static_dim_value(leaf)
        if left is not None and right is not None:
            result = left * right
        else:
            result = leaf if result == 1 else services.simplify_dim("mul", (result, leaf))
    return result


def source_mode_shape(src_type: types.TensorType) -> tuple:
    """Top-level mode extents of ``local_tensor(src)`` in its unsharded domain."""
    layout = abi.materialised_layout(src_type.layout)
    if layout is None:
        return tuple(src_type.shape)
    if isinstance(layout, types.ShardLayout):
        plain = types.plain_layout(layout.layout)
        full_broadcast = all(
            not isinstance(types.physical_attr(attr), types.Split) for attr in layout.attrs
        )
        if (
            full_broadcast
            and not isinstance(layout.layout, types.ComposedLayout)
            and src_type.storage is not expr.StorageKind.RMEM
        ):
            return int_tuple.flatten_to_tuple(plain.shape)
        shape = plain.shape
    else:
        shape = types.plain_layout(layout).shape
    if not isinstance(shape, tuple):
        return (shape,)
    return tuple(mode_extent(mode) for mode in shape)


def layout_modes(op: tir.reduce.Reduce, src_type: types.TensorType) -> tuple[int, ...]:
    """Map logical reduction axes onto ``local_tensor(src)`` layout modes."""
    logical = frozenset(tir.reduce.reduced_axes(op, len(src_type.shape)))
    if not logical:
        return ()
    profile = int_tuple.compatible_profile(source_mode_shape(src_type), src_type.shape)
    axes = int_tuple.mode_axes(profile)
    return tuple(mode for mode, axis in enumerate(axes) if axis in logical)


def axes_pack_typename(axes: tuple[int, ...]) -> str:
    """Render physical layout mode indices as a ``cute::tuple<cute::Int<i>...>`` type."""
    args = ", ".join(f"cute::Int<{int(a)}>" for a in axes)
    return f"cute::tuple<{args}>"


@codegen.register(target.Target, tir.reduce.Reduce)
def emit(stmt, ctx: context.Context) -> None:
    modes = layout_modes(stmt.callable, stmt.args[0].type)
    template = f"{REDUCE_TAG[stmt.callable.kind]}, {axes_pack_typename(modes)}"
    ctx.emit_call(f"tilefoundry::ops::reduce<{template}>", *stmt.args)


__all__ = ["REDUCE_TAG"]
