"""Emitter for ``tir.memory.TensorView``.

Emitter for ``tir.memory.TensorView`` — emits ``cute::make_tensor`` (plain)
or ``tilefoundry::make_shard_tensor`` (shard) depending on ``layout`` type.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace

from tilefoundry import codegen
from tilefoundry.ir import core, dim, expr, tir, types, utils
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context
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


def scope_mesh_value(mesh, ctx) -> "str | None":
    """The name of the enclosing scope's mesh object, when it is this mesh."""
    if ctx is None or not hasattr(ctx, "mesh_aliases"):
        return None
    entry = ctx.mesh_aliases.get(id(mesh))
    if entry is None:
        inline = stmts.mesh_type(mesh)
        entry = next((e for e in ctx.mesh_aliases.values() if e[1] == inline), None)
    if entry is None:
        return None
    alias = entry[0]
    return alias[: -len("_mesh_t")] + "_mesh" if alias.endswith("_mesh_t") else None


@codegen.register(target.Target, codegen.Role.EMIT, dim.MeshCoord)
def mesh_coord_value(call: expr.Call, ctx) -> str:
    """This unit's coordinate along one static mesh axis of its enclosing mesh."""
    mesh_axis = expr.static_dim_value(call.args[0])
    if mesh_axis is None:
        raise NotImplementedError("CUDA MeshCoord requires a static mesh axis")
    mesh = scope_mesh_value(call.target.mesh, ctx)
    if mesh is None:
        raise ValueError("CUDA MeshCoord requires its enclosing mesh binding")
    return f"cute::get<{mesh_axis}>(cute::flatten(tilefoundry::mesh_coords({mesh}, tilefoundry::unit_ids())))"


def render_mesh_type(mesh, ctx=None) -> str:
    """tilefoundry::Mesh<...> — uses scope alias if registered in ctx."""
    inline = stmts.mesh_type(mesh)
    if ctx and hasattr(ctx, "mesh_aliases"):
        entry = ctx.mesh_aliases.get(id(mesh))
        if entry:
            return entry[0]
        for alias_name, type_str in ctx.mesh_aliases.values():
            if type_str == inline:
                return alias_name
    return inline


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


def render_shard_layout_value(var_name: str, sl: types.ShardLayout, dynamic_extents=None, storage=None, ctx=None):
    """Render a shard layout as runtime C++ preamble and value expression.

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
    mesh_base = 0
    if isinstance(sl.mesh.layout, types.ComposedLayout):
        if sl.mesh.layout.outer is None:
            raise NotImplementedError(
                "render_shard_layout_value: a sliced mesh needs its box of units "
                "as a strided Layout; this states an identity box, with no sub-box"
            )
        mesh_base = sl.mesh.layout.offset
        tir.sync.sync_scope(sl.mesh)
    stated = sl.mesh.layout
    if isinstance(stated, types.ComposedLayout):
        stated = stated.outer
    topos = stmts.program_topologies(sl.mesh)
    if len(topos) > 1 and mesh_base:
        raise NotImplementedError(
            "render_shard_layout_value: a mesh naming several topologies cannot also "
            "be sliced; the slice and the topology boundary would both be deciding "
            "which units these are"
        )
    ml_base = int(mesh_base)
    mesh_axes = types.flatten(types.plain_layout(stated))
    topo = topos[0]

    def global_dim(d):
        if isinstance(d, int):
            return f"cute::Int<{d}>{{}}"
        if isinstance(d, expr.DimVar):
            if not dynamic_extents:
                raise NotImplementedError(
                    f"render_shard_layout_value: dynamic layout dim {d.name!r} "
                    f"requires a runtime shape mapping"
                )
            scalar = dynamic_extents.get(d.name)
            if scalar is None:
                raise ValueError(
                    f"render_shard_layout_value: dynamic layout dim {d.name!r} "
                    f"has no runtime shape scalar"
                )
            return scalar
        raise NotImplementedError(f"render_shard_layout_value: unsupported layout dim {d!r}")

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

    sl_var = f"{var_name}__sl_layout"
    ml_var = f"{var_name}__mesh_layout"
    mesh_var = f"{var_name}__mesh"

    if len(topos) == 1:
        mesh_shape, mesh_strides = mesh_axes.shape, mesh_axes.strides
    else:
        mesh_shape, mesh_strides = stmts.raw_groups(sl.mesh)
    scope = ", ".join(context.topology_enumerator(t.name) for t in topos)
    raw_mesh_layout = cute_layout.render_layout_value(mesh_shape, mesh_strides, mesh_dim, mesh_stride)
    mesh_layout = composed_mesh_layout(raw_mesh_layout, ml_base)

    attrs = ", ".join(render_attr(a) for a in sl.attrs)
    sl_layout = render_layout_value(
        sll, global_dim, lambda s: static_dim(s, "shard layout stride")
    )
    preamble = [f"auto {sl_var} = {sl_layout};"]
    scope_mesh = scope_mesh_value(sl.mesh, ctx)
    if scope_mesh is not None:
        mesh_var = scope_mesh
    else:
        preamble += [
            f"auto {ml_var} = {mesh_layout};",
            f"tilefoundry::Mesh<decltype({ml_var}), {scope}> {mesh_var}{{{ml_var}}};",
        ]
    value_expr = (
        f"tilefoundry::ShardLayout<decltype({sl_var}), cute::tuple<{attrs}>, "
        f"decltype({mesh_var})>{{{sl_var}, {mesh_var}}}"
    )
    return preamble, value_expr


class CoordinateVisitor(core.ExprVisitor[str]):
    def visit_Constant(self, node: expr.Constant, ctx: context.Context) -> str:
        return str(int(node.value))

    def visit_Call(self, node: expr.Call, ctx: context.Context) -> str:
        rendered = codegen.render_dim_call(node, lambda arg: self.visit(arg, ctx))
        if rendered is not None:
            return rendered
        if isinstance(node.target, dim.MeshCoord):
            return mesh_coord_value(node, ctx)
        raise NotImplementedError(
            f"pointer slice coordinate: Call target {type(node.target).__name__!r} is not supported"
        )

    def leaf(self, node, ctx: context.Context) -> str:
        shape = getattr(getattr(node, "type", None), "shape", ()) or ()
        dims = tuple(getattr(d, "value", d) for d in shape)
        storage = getattr(getattr(node, "type", None), "storage", None)
        stored = storage in (expr.StorageKind.GMEM, expr.StorageKind.SMEM, expr.StorageKind.RMEM)
        if dims == () and not stored:
            return ctx.name_for(node)
        if dims in ((), (1,)):
            return context.scalar_read(node, ctx)
        raise NotImplementedError(
            f"pointer slice coordinate from a rank-{len(dims)} offset {dims} is not supported"
        )

    def default_visit(self, node, ctx: context.Context) -> str:
        return self.leaf(node, ctx)


def coord_ref(index_var, ctx: context.Context) -> str:
    """Render a compile-time, scalar, or one-element absolute coordinate.

    Integer literals become static coordinates; rank-zero scalars use their
    native names; one-element offset tensors and rank-zero tensors held in
    memory read element zero. Dim arithmetic renders as the arithmetic
    itself: a multiplication preserves grid output address after an ordinal
    is converted to an element start, and an addition moves a window's base
    by a compile-time offset. A mesh coordinate reads this unit's coord along
    its mesh axis. Other forms fail closed.
    """
    return CoordinateVisitor().visit(index_var, ctx)


def tensor_reference(var, ctx: context.Context) -> str:
    name = ctx.name_for(var)
    return f"{name}_tensor" if ctx.is_kernel_param(var) else name


def emit_paired(
    op: str,
    operands,
    ctx: context.Context,
    rest: tuple[str, ...] = (),
    then: Callable[[list[str]], Iterable[str]] | None = None,
) -> None:
    """Emit ``op(operands, *rest)`` for an op whose operands share one shape.

    A kernel parameter is wrapped as one flat mode, so its CuTe index is a
    memory offset while another operand counts by coordinate. Each parameter
    with a static shape and a plain layout enters through that layout instead.
    *then*, given the names the operands are passed by, writes what follows
    the call in its scope.
    """
    names, views = [], []
    for index, var in enumerate(operands):
        layout = context.materialised_layout(getattr(var.type, "layout", None))
        reference = tensor_reference(var, ctx)
        if (
            not ctx.is_kernel_param(var)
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
    after = () if then is None else tuple(then(names))
    if not views:
        ctx.emit(call)
        for line in after:
            ctx.emit(line)
        return
    ctx.emit("{")
    ctx.indent()
    for line in (*views, call, *after):
        ctx.emit(line)
    ctx.dedent()
    ctx.emit("}")


def window_starts(window) -> tuple:
    """Where a ``Slice`` *window* starts on each axis of its base."""
    origin = window.args[1]
    return origin.elements if isinstance(origin, expr.Tuple) else (origin,)


def register_engine(shard: types.ShardLayout, shape) -> types.Layout:
    """The register a unit holds each coordinate of a register tensor of *shape* in.

    Steps come from ``register_strides``, so a Split mode steps 0. Modes are
    grouped by the axis they index.
    """
    if not isinstance(shard.layout, types.Layout):
        raise NotImplementedError("CUDA numbers registers only through a strided layout")
    flat = types.flatten(shard.layout)
    engine = types.Layout(flat.shape, utils.register_strides(shard))
    return types.unflatten(engine, types.int_tuple.compatible_profile(flat.shape, tuple(shape)))


def register_start(window) -> int | None:
    """The register *window* starts in, when its base is a register ``ShardLayout``; else None.

    A register is named at compile time, so the starts MUST be static.
    """
    base = window.args[0]
    held = context.materialised_layout(base.type.layout)
    if not isinstance(held, types.ShardLayout) or base.type.storage is not expr.StorageKind.RMEM:
        return None
    starts = tuple(expr.static_dim_value(start) for start in window_starts(window))
    if None in starts:
        raise NotImplementedError("CUDA reads a window of registers only at static starts")
    return register_engine(held, base.type.shape)(starts)


def register_windows(pointer, ctx: context.Context) -> tuple:
    """The windows of registers a view over *pointer* starts at.

    A view over another view, inline or bound, starts where that view does. A bound value gives
    the windows recorded when it was written, so no chain is walked twice.
    """
    points_at = isinstance(pointer, expr.Call) and isinstance(pointer.target, memory.PtrOf)
    source = pointer.args[0] if points_at else pointer
    if isinstance(source, expr.Var):
        return ctx.written_over(source)
    if not points_at or not isinstance(source, expr.Call):
        return ()
    if isinstance(source.target, memory.TensorView):
        return register_windows(source.args[0], ctx)
    if isinstance(source.target, tensor.Slice) and register_start(source) is not None:
        return (source,)
    return ()


def require_register_window(pointer, views, ctx: context.Context) -> None:
    """Refuse each of *views*, a layout and a shape, that would read other registers from *pointer*.

    Each view is checked at each window it starts at. Each window and view inline in *pointer* is
    checked as if bound, a window's base as the view its own type states. A bound value was
    checked when it was written, so only the windows it recorded are checked again.
    """
    points_at = isinstance(pointer, expr.Call) and isinstance(pointer.target, memory.PtrOf)
    inline = pointer.args[0] if points_at else None
    if isinstance(inline, expr.Call) and isinstance(inline.target, memory.TensorView):
        layout = context.materialised_layout(inline.target.layout)
        require_register_window(inline.args[0], ((layout, inline.type.shape), *views), ctx)
        return
    if isinstance(inline, expr.Call) and isinstance(inline.target, tensor.Slice):
        base = inline.args[0]
        below = expr.Call(memory.PtrOf(), (base,), type=pointer.type)
        held = context.materialised_layout(base.type.layout)
        require_register_window(below, ((held, base.type.shape),), ctx)
    for window in register_windows(pointer, ctx):
        require_views(window, views)


def require_views(window, views) -> None:
    """Refuse each of *views*, a layout and a shape, that would read other registers from *window*.

    Only the window's starts name a register; a view reads its own shape from there, as over
    memory. The window MUST step 1 on each axis, and the view MUST lie within the base from the
    starts, at the base's rank, and find each element in the register the base holds it in.
    Lanes are not compared.
    """
    base = window.args[0]
    held = context.materialised_layout(base.type.layout)
    first = register_start(window)
    starts = tuple(expr.static_dim_value(start) for start in window_starts(window))
    steps = tuple(expr.static_dim_value(step) for step in window.target.strides)
    if any(step != 1 for step in steps):
        raise NotImplementedError(
            f"a window of the registers at {starts} steps {steps}. CUDA views registers "
            "only through a window that steps 1 on each axis."
        )
    bounds = tuple(expr.static_dim_value(extent) for extent in base.type.shape)
    outer = register_engine(held, base.type.shape)
    for view, shape in views:
        extents = tuple(expr.static_dim_value(extent) for extent in shape)
        if (
            None in extents + bounds
            or len(extents) != len(bounds)
            or any(start < 0 for start in starts)
            or any(start + extent > bound for start, extent, bound in zip(starts, extents, bounds))
        ):
            raise NotImplementedError(
                f"a view of shape {extents} over the registers at {starts} does not lie within "
                f"its base of shape {bounds}."
            )
        inner = register_engine(view, shape) if isinstance(view, types.ShardLayout) else None
        coords = itertools.product(*map(range, extents))
        if inner is None or any(
            outer(tuple(map(sum, zip(starts, coord)))) != first + inner(coord) for coord in coords
        ):
            raise NotImplementedError(
                f"a view of the registers at {starts} numbers them apart from its base and would "
                "read other registers. A view reads one run of registers from the window's "
                "first, in its own order, so the base MUST hold the window as such a run."
            )


def pointer_reference(pointer, ctx: context.Context) -> str:
    """Render a TensorView pointer."""
    if isinstance(pointer, expr.Call) and isinstance(pointer.target, memory.PtrOf):
        source = pointer.args[0]
        if isinstance(source, expr.Call) and isinstance(source.target, tensor.Slice):
            base = source.args[0]
            offset = register_start(source)
            if offset is None:
                layout = context.materialised_layout(base.type.layout)
                if not isinstance(layout, types.Layout):
                    raise NotImplementedError(
                        "CUDA pointer slices require a plain source layout or a register shard"
                    )
                coords = ", ".join(coord_ref(start, ctx) for start in window_starts(source))
                offset = f"{plain_layout_value(layout)}(cute::make_coord({coords}))"
            pointer = pointer_reference(expr.Call(memory.PtrOf(), (base,), type=pointer.type), ctx)
            return f"({pointer} + {offset})"
        if isinstance(source, expr.Call) and isinstance(source.target, memory.TensorView):
            return pointer_reference(source.args[0], ctx)
        if isinstance(source, expr.Constant):
            return pointer_reference(source, ctx)
        return f"{tensor_reference(source, ctx)}.data()"
    if isinstance(pointer, expr.Constant):
        cpp_type = ctx.dtype_to_cpp(pointer.type.dtype.name)
        base = ctx.smem_base()
        return f"cute::make_smem_ptr(reinterpret_cast<{cpp_type} *>({base} + {pointer.value}))"
    return ctx.name_for(pointer)


def multiple(value) -> int:
    """The largest integer known to divide the coordinate *value*; 0 when it is zero."""
    if isinstance(value, expr.Constant):
        value = value.value
    if isinstance(value, int) and not isinstance(value, bool):
        return abs(value)
    if isinstance(value, expr.Call) and isinstance(value.target, expr.DimMul):
        return math.prod(multiple(arg) for arg in value.args)
    if isinstance(value, expr.Call) and isinstance(value.target, (expr.DimAdd, expr.DimSub)):
        return math.gcd(*(multiple(arg) for arg in value.args))
    return 1


def offset_multiple(layout: types.Layout, starts) -> int:
    """What divides the element offset *layout* gives *starts*; 0 when it is zero.

    A nested mode decodes its start into several strides, so it keeps only
    what those strides share.
    """
    total = 0
    for start, stride in zip(starts, layout.strides, strict=True):
        if multiple(start) == 0:
            continue
        if isinstance(stride, tuple):
            total = math.gcd(total, *(multiple(entry) for entry in types.flatten_to_tuple(stride)))
        else:
            total = math.gcd(total, multiple(start) * multiple(stride))
    return total


def pointer_placement(pointer, ctx: context.Context) -> int:
    """The bytes a TensorView *pointer* is proved to sit on a multiple of; 0 when unproved.

    Read the way ``pointer_reference`` writes it: a byte offset into dynamic
    shared memory keeps what it shares with ``context.ALLOCATION_BYTES``, a slice keeps
    what its base and its offset share, and a bound tensor keeps what its own
    emitter recorded. An unproved base stays unproved whatever the offset.
    """
    if isinstance(pointer, expr.Call) and isinstance(pointer.target, memory.PtrOf):
        source = pointer.args[0]
        if isinstance(source, expr.Call) and isinstance(source.target, tensor.Slice):
            base = source.args[0]
            placed = pointer_placement(expr.Call(memory.PtrOf(), (base,), type=pointer.type), ctx)
            size = -(-base.type.dtype.bit_width // 8)
            offset = register_start(source)
            if offset is None:
                layout = context.materialised_layout(base.type.layout)
                offset = offset_multiple(layout, window_starts(source))
            return placed and math.gcd(placed, size * offset)
        if isinstance(source, expr.Call) and isinstance(source.target, memory.TensorView):
            return pointer_placement(source.args[0], ctx)
        if isinstance(source, expr.Constant):
            return pointer_placement(source, ctx)
        return ctx.placement(source)
    if isinstance(pointer, expr.Constant):
        return math.gcd(context.ALLOCATION_BYTES, pointer.value)
    return ctx.placement(pointer)


def start_terms(value, loops: Mapping[int, tuple[int, int]]) -> tuple[int, int]:
    """The coordinate *value* as a constant plus a multiple of a step, 0 when nothing is left.

    *loops* holds each loop index the same way; any other value is a multiple
    of what ``multiple`` proves.
    """
    if isinstance(value, expr.Constant):
        value = value.value
    if isinstance(value, int) and not isinstance(value, bool):
        return value, 0
    if isinstance(value, expr.Var) and id(value) in loops:
        return loops[id(value)]
    if isinstance(value, expr.Call) and isinstance(value.target, (expr.DimAdd, expr.DimSub)):
        (first, step), *rest = (start_terms(arg, loops) for arg in value.args)
        sign = 1 if isinstance(value.target, expr.DimAdd) else -1
        return first + sign * sum(term for term, _ in rest), math.gcd(step, *(s for _, s in rest))
    if isinstance(value, expr.Call) and isinstance(value.target, expr.DimMul):
        product, step = 1, 0
        for term, rest in (start_terms(arg, loops) for arg in value.args):
            product, step = product * term, math.gcd(product * rest, term * step, step * rest)
        return product, step
    return 0, multiple(value)


class LoopIndices(core.StmtVisitor[None]):
    """Each loop index of a body as a constant plus a multiple of a step, keyed by ``id``."""

    def __init__(self) -> None:
        self.terms: dict[int, tuple[int, int]] = {}

    def visit_For(self, stmt: core.For, ctx=None) -> None:
        start, rest = start_terms(stmt.start, self.terms)
        step, more = start_terms(stmt.step, self.terms)
        self.terms[id(stmt.induction_var)] = (start, math.gcd(rest, step, more))
        self.visit(stmt.body, ctx)


def loop_indices(*bodies) -> dict[int, tuple[int, int]]:
    """Each loop index of *bodies*, as ``start_terms`` reads it."""
    indices = LoopIndices()
    for body in bodies:
        indices.visit(body)
    return indices.terms


def offset_terms(layout: types.Layout, starts, loops) -> tuple[int, int]:
    """The element offset *layout* gives *starts*, as a constant plus a multiple of a step.

    A nested mode decodes its start into several strides, so all it keeps is
    the step those strides share.
    """
    offset, step = 0, 0
    for start, stride in zip(starts, layout.strides, strict=True):
        term, rest = start_terms(start, loops)
        if not term and not rest:
            continue
        if isinstance(stride, int):
            offset, step = offset + term * stride, math.gcd(step, rest * stride)
        elif isinstance(stride, tuple):
            step = math.gcd(step, *(multiple(entry) for entry in types.flatten_to_tuple(stride)))
        else:
            step = math.gcd(step, multiple(start) * multiple(stride))
    return offset, step


def pointer_origin(pointer, ctx: context.Context) -> context.Origin | None:
    """Where a TensorView *pointer* starts in a kernel parameter; None when it reads none.

    Read the way ``pointer_reference`` writes it: a slice moves its base by the
    offset its layout gives the start, a bound tensor keeps what its own
    emitter recorded, and a parameter starts at its own pointer.
    """
    if not (isinstance(pointer, expr.Call) and isinstance(pointer.target, memory.PtrOf)):
        return None if isinstance(pointer, expr.Constant) else ctx.origin(pointer)
    source = pointer.args[0]
    if isinstance(source, expr.Call) and isinstance(source.target, tensor.Slice):
        base = source.args[0]
        within = pointer_origin(expr.Call(memory.PtrOf(), (base,), type=pointer.type), ctx)
        layout = context.materialised_layout(base.type.layout)
        if within is None or not isinstance(layout, types.Layout):
            return None
        origin = source.args[1]
        starts = origin.elements if isinstance(origin, expr.Tuple) else (origin,)
        offset, step = offset_terms(layout, starts, ctx.loop_terms)
        size = -(-base.type.dtype.bit_width // 8)
        return replace(
            within, offset=within.offset + size * offset, step=math.gcd(within.step, size * step)
        )
    if isinstance(source, expr.Call) and isinstance(source.target, memory.TensorView):
        return pointer_origin(source.args[0], ctx)
    if isinstance(source, expr.Constant):
        return None
    if ctx.is_kernel_param(source):
        return context.Origin(ctx.name_for(source), 0, 0)
    return ctx.origin(source)


def static_layout(layout) -> bool:
    """Whether every extent and stride of *layout* is a number known here."""
    if isinstance(layout, types.ComposedLayout) or types.get_swizzle_portion(layout) is not None:
        return False
    entries = (*types.flatten_to_tuple(layout.shape), *types.flatten_to_tuple(layout.strides))
    return all(isinstance(entry, int) for entry in entries)


def render_view_type(tensor_type, ctx: context.Context) -> str | None:
    """The C++ type a TensorView binds for *tensor_type* in global or shared memory.

    None unless every layout in it is static and plain: a swizzle keeps its
    offset inside the layout, so no pointer arithmetic states where it starts.
    """
    storage = getattr(tensor_type, "storage", None)
    layout = context.materialised_layout(getattr(tensor_type, "layout", None))
    if storage not in (expr.StorageKind.GMEM, expr.StorageKind.SMEM) or layout is None:
        return None
    space = "gmem" if storage is expr.StorageKind.GMEM else "smem"
    element = ctx.dtype_to_cpp(tensor_type.dtype.name)
    pointer = f"cute::make_{space}_ptr(static_cast<{element} *>(nullptr))"
    if not isinstance(layout, types.ShardLayout):
        if not isinstance(layout, types.Layout) or not static_layout(layout):
            return None
        return f"decltype(tilefoundry::ops::tensor_view({pointer}, {plain_layout_value(layout)}))"
    engine = shard_engine_layout(layout, storage)
    mesh = types.flatten(types.plain_layout(layout.mesh.layout))
    if (
        not static_layout(layout.layout)
        or not static_layout(engine)
        or not all(isinstance(entry, int) for entry in types.flatten_to_tuple(mesh.shape))
    ):
        return None
    total = utils.shape_numel_upper_bound(tensor_type.shape)
    attrs = ", ".join(render_attr(attr) for attr in layout.attrs)
    shard = (
        f"tilefoundry::ShardLayout<{render_layout_type(layout.layout)}, "
        f"cute::tuple<{attrs}>, {stmts.mesh_type(layout.mesh)}>"
    )
    return (
        f"decltype(tilefoundry::make_shard_tensor("
        f"tilefoundry::ops::tensor_view({pointer}, {plain_layout_value(engine)}), "
        f"cute::make_layout(cute::Shape<cute::Int<{total}>>{{}}), std::declval<{shard}>()))"
    )


def envelope_dim(value) -> str:
    """A shape entry at its static envelope bound, as a CuTe value."""
    return f"cute::Int<{int(utils.upper_bound(value))}>{{}}"


def static_value(value) -> str:
    """A static stride entry as a CuTe value."""
    return f"cute::Int<{int(value)}>{{}}"


def plain_layout_value(layout: types.LayoutBase) -> str:
    return render_layout_value(layout, envelope_dim, static_value)


@codegen.register(target.Target, codegen.Role.EMIT, memory.TensorView)
def emit(let: core.LetStmt, ctx: context.Context) -> None:
    call = let.value
    pointer = call.args[0]
    pointer_ref = pointer_reference(pointer, ctx)
    ctx.place(let.var, pointer_placement(pointer, ctx))
    ctx.trace(let.var, pointer_origin(pointer, ctx))
    var_name = ctx.name_for(let.var)
    layout = context.materialised_layout(call.target.layout)
    require_register_window(pointer, ((layout, let.var.type.shape),), ctx)
    ctx.write_over(let.var, register_windows(pointer, ctx))

    if isinstance(layout, types.ShardLayout):
        target_total = utils.shape_numel_upper_bound(let.var.type.shape)
        target_global = f"cute::make_layout(cute::Shape<cute::Int<{target_total}>>{{}})"
        engine_layout = plain_layout_value(shard_engine_layout(layout, let.var.type.storage))
        ctx.emit(
            f"auto {var_name}_tensor = "
            f"tilefoundry::ops::tensor_view({pointer_ref}, {engine_layout});"
        )
        preamble, shard_value = render_shard_layout_value(
            var_name,
            layout,
            ctx.dynamic_extents,
            getattr(let.var.type, "storage", None),
            ctx,
        )
        for line in preamble:
            ctx.emit(line)
        ctx.emit(
            f"auto {var_name} = tilefoundry::make_shard_tensor("
            f"{var_name}_tensor, {target_global}, {shard_value});"
        )
        return

    ctx.emit(
        f"auto {var_name} = tilefoundry::ops::tensor_view("
        f"{pointer_ref}, {plain_layout_value(layout)});"
    )


__all__ = [
    "coord_ref",
    "emit_paired",
    "register_start",
    "render_attr",
    "render_layout_value",
    "render_mesh_type",
    "loop_indices",
    "render_shard_layout_value",
    "render_view_type",
    "shard_engine_layout",
    "tensor_reference",
]
