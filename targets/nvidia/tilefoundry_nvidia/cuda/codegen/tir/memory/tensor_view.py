"""Emitter for ``tir.memory.TensorView``.

Emitter for ``tir.memory.TensorView`` — emits ``cute::make_tensor`` (plain)
or ``tilefoundry::make_shard_tensor`` (shard) depending on ``layout`` type.
"""

from __future__ import annotations

from dataclasses import replace

from tilefoundry import codegen
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context
from tilefoundry_nvidia.cuda.codegen.tir import cute_layout, stmts
from tilefoundry_nvidia.cuda.codegen.tir import reduce as tir_reduce


def swizzle_args(swizzle) -> str:
    """``B, M, S`` as the ``cute::Swizzle`` template arguments."""
    return f"{swizzle.bits}, {swizzle.base}, {swizzle.shift}"


def render_layout_type(layout: types.LayoutBase) -> str:
    """Render a CuTe layout type.

    A swizzled composed layout keeps its shape: CuTe states it as a
    ``ComposedLayout`` of the swizzle, a static offset and the layout
    underneath. The XOR mapping is not expressible as strides, so there is no
    affine form to fall back to. CuTe encodes the single rank-0 address as a
    singleton mode.
    """
    swizzle = types.get_swizzle_portion(layout)
    if swizzle is not None:
        return (
            f"cute::ComposedLayout<cute::Swizzle<{swizzle_args(swizzle)}>, "
            f"cute::Int<{int(layout.offset)}>, {render_layout_type(layout.outer)}>"
        )
    if isinstance(layout, types.Layout):
        if not layout.shape:
            return "cute::Layout<cute::Shape<cute::Int<1>>, cute::Stride<cute::Int<0>>>"
        return cute_layout.render_layout_type(layout.shape, layout.strides)
    raise NotImplementedError(f"tensor_view: no CuTe layout type for {type(layout).__name__}")


def render_layout_value(layout: types.LayoutBase, dim_value, stride) -> str:
    """Render a CuTe layout value, the mirror of :func:`render_layout_type`.

    *dim* and *stride* render one shape entry and one stride entry, which is
    where a runtime-provided extent reaches the emitted layout. CuTe encodes
    the single rank-0 address as a singleton mode.
    """
    swizzle = types.get_swizzle_portion(layout)
    if swizzle is not None:
        return (
            f"cute::make_composed_layout("
            f"cute::Swizzle<{swizzle_args(swizzle)}>{{}}, "
            f"cute::Int<{int(layout.offset)}>{{}}, "
            f"{render_layout_value(layout.outer, dim_value, stride)})"
        )
    if isinstance(layout, types.Layout):
        if not layout.shape:
            return "cute::make_layout(cute::Shape<cute::Int<1>>{}, cute::Stride<cute::Int<0>>{})"
        return cute_layout.render_layout_value(layout.shape, layout.strides, dim_value, stride)
    raise NotImplementedError(f"tensor_view: no CuTe layout value for {type(layout).__name__}")


def layout_entry(value, dynamic_extents, *, operand=False) -> str:
    """Render a static CuTe integer, a mapped extent, or dimension arithmetic."""
    if isinstance(value, int) and not isinstance(value, bool):
        return codegen.integer_literal(value) if operand else f"cute::Int<{value}>{{}}"
    if isinstance(value, expr.Constant) and isinstance(value.value, int):
        return codegen.integer_literal(value.value)
    if isinstance(value, expr.DimVar) and dynamic_extents is not None:
        extent = dynamic_extents.get(value.name)
        if extent is not None:
            return extent
    if isinstance(value, expr.Call):
        text = codegen.render_dim_call(value, lambda arg: layout_entry(arg, dynamic_extents, operand=True))
        if text is not None:
            return text
    raise NotImplementedError(f"cannot render layout entry {value!r}")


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


def shard_engine_layout(shard: types.ShardLayout, storage: expr.StorageKind) -> types.LayoutBase:
    """Read the physical layout of the storage this shard tensor wraps.

    Global memory and CTA-shared storage retain their declared address steps.
    Registers use the same local extents and numbering as the emitted shard.
    """
    physical = types.flatten(types.plain_layout(shard.layout))
    if storage is expr.StorageKind.RMEM:
        return types.Layout(types.shard_layout_local_shape(shard), utils.register_strides(shard))
    if storage is expr.StorageKind.GMEM or (
        storage is expr.StorageKind.SMEM and stmts.program_topologies(shard.mesh)[0].name == "thread"
    ):
        return physical
    local = types.shard_layout_local_shape(shard)
    if isinstance(physical, types.Layout):
        return replace(physical, shape=local)
    return replace(physical, outer=replace(physical.outer, shape=local))


def static_dim(value, what):
    if not isinstance(value, int):
        raise NotImplementedError(
            f"render_shard_layout_value: dynamic {what} ({value!r}) is not supported"
        )
    return f"cute::Int<{value}>{{}}"


def mesh_dim(d):
    if d is None:
        return "tilefoundry::topology_size<tilefoundry::TopologyLevel::cta>()"
    return static_dim(d, "mesh layout dim")


def mesh_stride(s):
    return static_dim(s, "mesh layout stride")


def render_shard_layout_value(
    sl: types.ShardLayout, dynamic_extents=None, storage=None, ctx: context.Context | None = None,
) -> str:
    """Render a shard layout as one C++ value expression.

    Static values retain the type produced by the type renderer. Runtime
    dimension mappings supply dynamic globals and ``topology_size<cta>()``
    supplies a launch-provided mesh extent. Missing or unmapped dynamic values
    raise instead of falling back to an envelope bound. A sliced mesh reaches
    the value the same way it reaches the type: through the mesh layout directly.
    *storage* is the engine's storage class: ``rmem`` takes
    ``register_strides``, anything else the layout's own.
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
    if n_dynamic == 1 and not dynamic_extents:
        raise NotImplementedError(
            "render_shard_layout_value: a dynamic CTA mesh extent requires a runtime shape mapping"
        )

    attrs = ", ".join(render_attr(a) for a in sl.attrs)
    sl_layout = render_layout_value(
        sll, lambda d: layout_entry(d, dynamic_extents), lambda s: static_dim(s, "shard layout stride")
    )
    mesh = stmts.mesh_name(sl.mesh, ctx)
    if mesh is None:
        if len(topos) == 1:
            mesh_shape, mesh_strides = mesh_axes.shape, mesh_axes.strides
        else:
            mesh_shape, mesh_strides = stmts.raw_groups(sl.mesh)
        scope = ", ".join(abi.topology_enumerator(t.name) for t in topos)
        raw_layout = cute_layout.render_layout_value(mesh_shape, mesh_strides, mesh_dim, mesh_stride)
        layout = composed_mesh_layout(raw_layout, ml_base)
        mesh = f"tilefoundry::make_mesh_from_layout<{scope}>({layout})"
    return f"tilefoundry::make_shard_layout({sl_layout}, {mesh}, cute::tuple<{attrs}>{{}})"


def emit_paired(
    op: str,
    operands,
    ctx: context.Context,
    rest: tuple[str, ...] = (),
) -> None:
    """Emit ``op(operands, *rest)`` for an op whose operands share one shape.

    A kernel parameter is wrapped as one flat mode, so its CuTe index is a
    memory offset while another operand counts by coordinate. Each parameter
    with a static shape and a plain layout enters through that layout instead.
    """
    names, views = [], []
    for index, var in enumerate(operands):
        layout = abi.materialised_layout(getattr(var.type, "layout", None))
        reference = ctx.expr(var)
        if (
            id(var) not in ctx.parameters
            or not isinstance(layout, types.Layout)
            or expr.shape_has_dim_var(var.type.shape)
        ):
            names.append(reference)
            continue
        name = f"tilefoundry_operand_{index}"
        names.append(name)
        view = f"cute::make_tensor({reference}.data(), {plain_layout_value(layout)})"
        views.append(f"auto {name} = {view};")
    call = f"{op}({', '.join((*names, *rest))});"
    if not views:
        ctx.emit(call)
        return
    with ctx.cpp_scope():
        for line in (*views, call):
            ctx.emit(line)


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


def envelope_dim(value) -> str:
    """A shape entry at its static envelope bound, as a CuTe value."""
    return f"cute::Int<{int(utils.upper_bound(value))}>{{}}"


def static_value(value) -> str:
    """A static stride entry as a CuTe value."""
    return f"cute::Int<{int(value)}>{{}}"


def plain_layout_value(layout: types.LayoutBase) -> str:
    return render_layout_value(layout, envelope_dim, static_value)


@codegen.register(target.Target, memory.TensorView)
def emit(node: expr.Call, ctx: context.Context) -> str:
    return render_tensor_view(node.args[0], node.type, node.target.layout, ctx)


def render_tensor_view(pointer: expr.Expr, type_: types.TensorType, layout, ctx: context.Context) -> str:
    """Render a tensor view from its pointer and stated layout."""
    layout = abi.materialised_layout(layout)
    pointer_ref = ctx.expr(pointer)
    if isinstance(layout, types.ShardLayout):
        target_total = utils.shape_numel_upper_bound(type_.shape)
        target_global = f"cute::make_layout(cute::Shape<cute::Int<{target_total}>>{{}})"
        engine_layout = plain_layout_value(shard_engine_layout(layout, type_.storage))
        shard_value = render_shard_layout_value(layout, ctx.dynamic_extents, type_.storage, ctx)
        return (
            f"tilefoundry::make_shard_tensor(tilefoundry::ops::tensor_view({pointer_ref}, "
            f"{engine_layout}), {target_global}, {shard_value})"
        )
    return f"tilefoundry::ops::tensor_view({pointer_ref}, {plain_layout_value(layout)})"


__all__ = [
    "emit_paired",
    "layout_entry",
    "plain_layout_value",
    "register_start",
    "render_attr",
    "render_layout_value",
    "render_shard_layout_value",
    "render_tensor_view",
    "shard_engine_layout",
    "window_starts",
]
