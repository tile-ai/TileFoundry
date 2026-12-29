"""Render a tensor view and its shard layout from a typed pointer."""

from __future__ import annotations

from dataclasses import replace

from tilefoundry import codegen
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context
from tilefoundry_nvidia.cuda.codegen.tir import cute_layout, stmts
from tilefoundry_nvidia.cuda.codegen.tir import reduce as tir_reduce


def partial_reduction_tag(reduction: str) -> str:
    """The C++ reduce tag a ``Partial``'s reduction names.

    See [shard §6](docs/spec/shard.md#6-shardattr).
    """
    try:
        kind = expr.ReduceKind(reduction)
    except ValueError as error:
        raise NotImplementedError(
            f"tensor_view: Partial reduction {reduction!r} names no ReduceKind, "
            f"so there is no C++ reduce tag for it; expected one of "
            f"{sorted(k.value for k in expr.ReduceKind)}"
        ) from error
    return tir_reduce.REDUCE_TAG[kind]


def render_attr(a) -> str:
    """Single ShardAttr to C++ type string."""
    a = types.physical_attr(a)
    if isinstance(a, types.Split):
        return f"tilefoundry::shard::S<{a.axis}>"
    if isinstance(a, types.Broadcast):
        return "tilefoundry::shard::B"
    if isinstance(a, types.Partial):
        return f"tilefoundry::shard::P<{partial_reduction_tag(a.reduction)}>"
    return f"/* unknown attr {type(a).__name__} */"


def composed_mesh_layout(layout: str, base: int) -> str:
    """A mesh layout value expression, its slice origin folded in.

    [runtime §2.3.2](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#232-layoutmeshcuh).
    """
    if not base:
        return layout
    return f"cute::make_composed_layout(cute::identity{{}}, cute::Int<{base}>{{}}, {layout})"


def shard_engine_layout(shard: types.ShardLayout, storage: expr.StorageKind) -> types.Layout:
    """Read the physical layout of the storage this shard tensor wraps.

    Global memory keeps its full extents. CTA-owned storage (shared and tensor
    memory) divides only by splits at CTA or coarser topologies and retains
    thread-split extents. Registers use each unit's local extents and strides.
    """
    physical = types.flatten(types.plain_layout(shard.layout))
    if storage is expr.StorageKind.RMEM:
        return types.Layout(types.shard_layout_local_shape(shard), utils.register_strides(shard))
    if storage is expr.StorageKind.GMEM:
        return physical
    stmts.program_topologies(shard.mesh)
    attrs = shard.attrs
    if storage in (expr.StorageKind.SMEM, expr.StorageKind.TMEM):
        if types.plain_layout(shard.mesh.layout) is None:
            stmts.first_unit(shard.mesh)
        attrs = tuple(
            types.Broadcast() if topology == "thread" else attr
            for attr, (topology, _) in zip(shard.attrs, utils.axis_keys(shard.mesh), strict=True)
        )
    if not any(isinstance(attr, types.Split) for attr in attrs):
        return physical
    local = types.shard_layout_local_shape(
        replace(shard, layout=physical, attrs=attrs),
        require_static=False,
    )
    return replace(physical, shape=local)


def render_shard_layout_value(sl: types.ShardLayout, storage: expr.StorageKind, ctx: context.Context) -> str:
    """Render the layout and its mesh as one CuTe shard layout value.

    Register operands use their per-unit steps. An enclosing mesh object
    supplies the mesh when available.
    """
    sll = sl.layout
    if storage is expr.StorageKind.RMEM:
        if types.get_swizzle_portion(sll) is not None:
            raise NotImplementedError(
                "render_shard_layout_value: a Swizzle states how a shared-memory "
                "bank pattern is arranged; a register engine has no such addresses, "
                "and rebuilding this layout from register strides would drop it"
            )
        sll = types.Layout(shape=sll.shape, strides=utils.register_strides(sl))
    ml_base = stmts.first_unit(sl.mesh)
    stated = sl.mesh.layout
    if isinstance(stated, types.ComposedLayout):
        stated = stated.outer
    topos = stmts.program_topologies(sl.mesh)
    mesh_axes = types.flatten(types.plain_layout(stated))
    topo = topos[0]

    n_dynamic = sum(1 for d in mesh_axes.shape if d is None)
    if n_dynamic > 1:
        raise NotImplementedError(
            "render_shard_layout_value: at most one dynamic (launch-provided) "
            "CTA mesh axis is supported"
        )
    if n_dynamic == 1 and topo.name != "cta":
        raise NotImplementedError(
            f"render_shard_layout_value: a dynamic (None) mesh extent is only "
            f"valid on a 'cta' topology, got {topo.name!r}"
        )
    if n_dynamic == 1 and not ctx.dynamic_extents:
        raise NotImplementedError(
            "render_shard_layout_value: a dynamic CTA mesh extent requires a runtime shape mapping"
        )

    attrs = ", ".join(render_attr(a) for a in sl.attrs)
    sl_layout = cute_layout.render_layout_value(sll, ctx)
    mesh = stmts.mesh_name(sl.mesh, ctx)
    if mesh is None:
        if len(topos) == 1:
            mesh_shape, mesh_strides = mesh_axes.shape, mesh_axes.strides
        else:
            mesh_shape, mesh_strides = stmts.raw_groups(sl.mesh)
        scope = ", ".join(abi.topology_enumerator(t.name) for t in topos)
        raw_layout = cute_layout.render_layout_value(types.Layout(mesh_shape, mesh_strides), ctx)
        layout = composed_mesh_layout(raw_layout, ml_base)
        mesh = f"tilefoundry::make_mesh_from_layout<{scope}>({layout})"
    return f"tilefoundry::make_shard_layout({sl_layout}, {mesh}, cute::tuple<{attrs}>{{}})"


def window_starts(window) -> tuple:
    """Where a ``Slice`` *window* starts on each axis of its base."""
    origin = window.args[1]
    return origin.elements if isinstance(origin, expr.Tuple) else (origin,)


def register_start(window) -> int | None:
    """The register *window* starts in, when its base is a register ``ShardLayout``; else None.

    A register is named at compile time, so the starts MUST be static.
    """
    base = window.args[0]
    held = abi.materialised_layout(base.type.layout)
    if not isinstance(held, types.ShardLayout) or base.type.storage is not expr.StorageKind.RMEM:
        return None
    starts = tuple(expr.static_dim_value(start) for start in window_starts(window))
    if None in starts:
        raise NotImplementedError("CUDA reads a window of registers only at static starts")
    if not isinstance(held.layout, types.Layout):
        raise NotImplementedError("CUDA numbers registers only through a strided layout")
    flat = types.flatten(held.layout)
    engine = types.Layout(flat.shape, utils.register_strides(held))
    profile = types.int_tuple.compatible_profile(flat.shape, base.type.shape)
    return types.unflatten(engine, profile)(starts)


@codegen.register(target.Target, memory.TensorView)
def emit(node: expr.Call, ctx: context.Context) -> str:
    pointer = node.args[0]
    if isinstance(pointer.type, types.TensorType):
        written = f"cute::make_gmem_ptr(reinterpret_cast<{abi.dtype_to_cpp(node.type.dtype.name)} *>({address(pointer, ctx)}))"
    else:
        written = ctx.expr(pointer)
    return tensor_value(written, node.type, node.target.layout, ctx)


def address(value: expr.Expr, ctx: context.Context) -> str:
    """The integer *value*; an element ``starts[u]`` is read through its pointer."""
    if not isinstance(value, expr.Call) or not isinstance(value.target, tensor.Reshape):
        return ctx.scalar(value)
    window = value.args[0]
    held = types.PointerType(window.type.dtype, window.type.storage)
    return f"*{ctx.expr(expr.Call(memory.PtrOf(), (window,), type=held))}"


def tensor_value(pointer: str, type_: types.TensorType, layout, ctx: context.Context) -> str:
    """Render a tensor over *pointer* using its stated layout and storage."""
    layout = abi.materialised_layout(layout)
    if layout is None:
        layout = types.Layout(type_.shape)
    if not isinstance(layout, types.ShardLayout):
        return f"tilefoundry::ops::tensor_view({pointer}, {cute_layout.render_layout_value(layout, ctx)})"
    engine = cute_layout.render_layout_value(shard_engine_layout(layout, type_.storage), ctx)
    total = utils.shape_numel_upper_bound(type_.shape)
    return (
        f"tilefoundry::make_shard_tensor(tilefoundry::ops::tensor_view({pointer}, {engine}), "
        f"cute::make_layout(cute::Shape<cute::Int<{total}>>{{}}), "
        f"{render_shard_layout_value(layout, type_.storage, ctx)})"
    )


__all__ = [
    "register_start",
    "render_attr",
    "render_shard_layout_value",
    "shard_engine_layout",
    "tensor_value",
    "window_starts",
]
