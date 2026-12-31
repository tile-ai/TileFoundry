"""TIR view Expr Op: `tir.memory.Remote`.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

from dataclasses import replace
from math import prod

from tilefoundry import target
from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import expr, pattern, types, utils
from tilefoundry.ir.types import int_tuple


@expr.register_op(name="remote", dialect="T", category="memory")
class Remote(expr.Op):
    """The part of a tensor that the units at the named mesh coords hold.

    ``T.remote(source, (u,), axes=("g",))`` names mesh axes that split ``source``, with one
    coord for each.
    The result has no mode for a named axis and stays distributed on the other axes.
    """

    result_rule = "view"

    source = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    coords = expr.ParamDef(kind="input")
    axes = expr.ParamDef(kind="attribute", annotation=tuple)


def selected_mode(call: "expr.Call", axis: str, source: types.TensorType, ctx: "TypeInferContext") -> int:
    """The layout mode that mesh axis *axis* splits, when a pointer can address its other parts."""
    shard = source.layout
    keys = utils.axis_keys(shard.mesh)
    names = [name for _, name in keys]
    if names.count(axis) != 1:
        ctx.error(call, f"{axis!r} is not a mesh axis of the tensor; its mesh axes are {names}")
    at = names.index(axis)
    topology, attr = keys[at][0], shard.attrs[at]
    modes = types.flatten(shard.layout)
    split = [each.axis for each in shard.attrs if isinstance(each, types.Split)]
    if (
        not isinstance(attr, types.Split)
        or split.count(attr.axis) != 1
        or modes.shape[attr.axis] != shard.mesh.shape[at]
    ):
        ctx.error(call, f"mesh axis {axis!r} does not split one whole mode of the tensor {source}")
    owners = ctx.target.storage_owners if ctx.target else target.StorageOwners()
    if owners.private(source.storage, topology):
        if source.storage is not expr.StorageKind.GMEM:
            ctx.error(call, f"{source.storage} is not accessible on mesh axis {axis!r} of topology {topology!r}")
        if modes.strides[attr.axis] == 0 and shard.mesh.shape[at] != 1:
            ctx.error(call, f"the type states no distance between the parts on mesh axis {axis!r}")
    return attr.axis


@typeinfer.register(Remote)
def _(call: "expr.Call", ctx: "TypeInferContext") -> types.TensorType:
    source, coords = map(ctx.type_of, call.args)
    if not isinstance(source.layout, types.ShardLayout) or not isinstance(source.layout.layout, types.Layout):
        ctx.error(call, f"remote takes a tensor with a strided shard layout, got {source}")
    axes = call.target.axes
    fields = coords.fields if isinstance(coords, types.TupleType) else ()
    if not isinstance(axes, tuple) or not axes or not len(fields) == len(axes) == len(set(axes)):
        ctx.error(call, f"remote takes one coord for each mesh axis that it names, got {len(fields)} for axes={axes!r}")
    for axis, coord in zip(axes, fields, strict=True):
        if not isinstance(coord, types.TensorType) or coord.shape != () or not isinstance(coord.dtype, expr.IntegerDType):
            ctx.error(call, f"the coord on mesh axis {axis!r} must be an integer, got {coord}")
    selected = [selected_mode(call, axis, source, ctx) for axis in axes]
    shard, modes = source.layout, types.flatten(source.layout.layout)
    kept = [mode for mode in range(len(modes.shape)) if mode not in selected]
    tensor_axes = int_tuple.mode_axes(int_tuple.compatible_profile(modes.shape, source.shape))
    shape = tuple(
        int_tuple.shape_div(size, prod(modes.shape[mode] for mode in selected if tensor_axes[mode] == axis))
        for axis, size in enumerate(source.shape)
        if any(tensor_axes[mode] == axis for mode in kept)
    )
    layout = types.Layout(tuple(modes.shape[mode] for mode in kept), tuple(modes.strides[mode] for mode in kept))
    attrs = tuple(
        attr
        if not isinstance(attr, types.Split)
        else types.Broadcast()
        if attr.axis in selected
        else types.Split(kept.index(attr.axis))
        for attr in shard.attrs
    )
    return replace(source, shape=shape, layout=types.ShardLayout(layout, attrs, shard.mesh))


__all__ = ["Remote"]
