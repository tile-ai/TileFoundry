"""Codegen for the generic Binary and Unary TIR effect-form Ops."""

from __future__ import annotations

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr, hir, tir, types, utils
from tilefoundry.ir.types import int_tuple
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context

from .cute_layout import render_layout_value

BINARY_TAG = MappingProxyType({
    expr.BinaryKind.MUL: "tilefoundry::primitive::mul_op",
    expr.BinaryKind.ADD: "tilefoundry::primitive::add_op",
    expr.BinaryKind.SUB: "tilefoundry::primitive::sub_op",
    expr.BinaryKind.DIV: "tilefoundry::primitive::div_op",
})

UNARY_TAG = MappingProxyType({
    expr.UnaryKind.RSQRT: "tilefoundry::primitive::rsqrt_op",
    expr.UnaryKind.NEG: "tilefoundry::primitive::neg_op",
    expr.UnaryKind.RELU: "tilefoundry::primitive::relu_op",
    expr.UnaryKind.SQUARE: "tilefoundry::primitive::square_op",
    expr.UnaryKind.CAST: "tilefoundry::primitive::identity_op",
})


def local_axes(ty) -> tuple:
    """Each logical axis's local extent and register splits."""
    layout = abi.materialised_layout(ty.layout)
    if not isinstance(layout, types.ShardLayout):
        return tuple((dim, ()) for dim in ty.shape)
    profile = int_tuple.compatible_profile(layout.layout.shape, ty.shape)
    local = int_tuple.unflatten(types.shard_layout_local_shape(layout), profile)
    cuts = [[] for _ in ty.shape]
    axes = int_tuple.mode_axes(profile)
    steps = types.flatten_to_tuple(tuple(types.compact_row_major(mode) for mode in profile))
    mesh = layout.mesh
    for i, (attr, extent) in enumerate(zip(layout.attrs, mesh.shape, strict=True)):
        if isinstance(attr, types.Split) and extent != 1:
            cuts[axes[attr.axis]].append((mesh.topologies, mesh.layout, i, steps[attr.axis]))
    return tuple(zip(int_tuple.product_each(local), map(tuple, cuts), strict=True))


def broadcast_modes(dst, src, role) -> tuple | None:
    """Project a right-aligned operand into the destination's local axes."""
    dst_axes, src_axes = local_axes(dst), local_axes(src)
    dst_shape = tuple(dim for dim, _ in dst_axes)
    pad = len(dst.shape) - len(src.shape)
    strides = [0] * pad
    src_strides = types.compact_col_major(tuple(dim for dim, _ in src_axes))
    for axis, (size, local, stride) in enumerate(zip(src.shape, src_axes, src_strides, strict=True), pad):
        if size != 1 and local != dst_axes[axis]:
            raise ValueError(f"CUDA Binary {role} axis {axis} has a different local extent or split from dst")
        strides.append(0 if size == 1 else stride)
    if pad == 0 and src_axes == dst_axes:
        return None
    return dst_shape, tuple(strides)


def held_shape(ty):
    layout = abi.materialised_layout(ty.layout)
    return types.shard_layout_local_shape(layout) if isinstance(layout, types.ShardLayout) else ty.shape


def dynamic_broadcast_modes(dst, src, ctx) -> tuple | None:
    """Retain the existing envelope projection for dynamic Binary operands."""
    dst_shape, src_shape = held_shape(dst), held_shape(src)
    dst_bound, src_bound = utils.shape_upper_bound(dst_shape), utils.shape_upper_bound(src_shape)
    n_dst, n_src = utils.shape_numel_upper_bound(dst_bound), utils.shape_numel_upper_bound(src_bound)
    if n_src >= n_dst:
        return None
    if n_src == 1:
        return (utils.shape_runtime_total(dst_shape, ctx.dynamic_extents),), (0,)
    if len(dst_bound) == 2 and len(src_bound) == 2 and src_bound[-1] == 1 and dst_bound[0] == src_bound[0]:
        return dst_bound, (1, 0)
    if len(dst_bound) == 2 and len(src_bound) == 1 and dst_bound[-1] == src_bound[0]:
        return dst_bound, (0, 1)
    if n_dst % n_src == 0:
        return (n_src, n_dst // n_src), (1, 0)
    return None


def layout_entry(value) -> str:
    return f"cute::Int<{value}>{{}}" if isinstance(value, int) else str(value)


def broadcast_view(rhs_n: str, modes, ctx: context.Context) -> str:
    """Bind *rhs_n* read through a stride-0 layout, and name the binding."""
    shape, stride = modes
    name = f"bcast_{ctx.next_id()}"
    ctx.emit(
        f"auto {name} = tilefoundry::local_tensor({rhs_n}).compose("
        f"{render_layout_value(shape, stride, layout_entry, layout_entry)});"
    )
    return name


def dyn_clip(dst, operands, ctx: context.Context) -> str | None:
    """The run-time count a plain dynamic operand set has to be clipped to."""
    held = (getattr(v.type, "layout", None) for v in (dst, *operands))
    if any(isinstance(abi.materialised_layout(layout), types.ShardLayout) for layout in held):
        return None
    if not expr.shape_has_dim_var(dst.type.shape):
        return None
    return str(utils.shape_runtime_total(dst.type.shape, ctx.dynamic_extents))


def binary_fn(tag: str, dst_t: str, in_ts: tuple[str, ...]) -> str:
    """The ``fn`` a binary kind calls with: the op tag, or a lambda."""
    if len({dst_t, *in_ts}) <= 1:
        return f"{tag}{{}}"
    return (
        f"[](auto a, auto b) {{ return {tag}{{}}({dst_t}(a), {dst_t}(b)); }}"
    )


def cpp_dtype(ty) -> str:
    return abi.dtype_to_cpp(ty.dtype.name)


@codegen.register(target.Target, hir.tensor.Cast)
def emit_scalar_cast(call, ctx: context.Context) -> str:
    if call.type.shape != ():
        raise ValueError("CUDA Cast expressions require a scalar")
    return f"static_cast<{cpp_dtype(call.type)}>({ctx.scalar(call.args[0])})"


@codegen.register(target.Target, tir.arith.Binary)
def emit_binary(stmt, ctx: context.Context) -> None:
    lhs, rhs, dst = stmt.args
    lhs_n = ctx.expr(lhs)
    rhs_n = ctx.expr(rhs)
    dst_n = ctx.expr(dst)

    dynamic = not expr.is_literal_shape(dst.type.shape)
    names = []
    for role, value, name in (("lhs", lhs, lhs_n), ("rhs", rhs, rhs_n)):
        modes = (
            dynamic_broadcast_modes(dst.type, value.type, ctx)
            if dynamic else broadcast_modes(dst.type, value.type, role)
        )
        names.append(name if modes is None else broadcast_view(name, modes, ctx))
    lhs_n, rhs_n = names

    fn = binary_fn(
        BINARY_TAG[stmt.callable.kind],
        cpp_dtype(dst.type),
        (cpp_dtype(lhs.type), cpp_dtype(rhs.type)),
    )
    n = dyn_clip(dst, (lhs, rhs), ctx)
    if n is None:
        ctx.emit(f"tilefoundry::ops::elementwise({dst_n}, {fn}, {lhs_n}, {rhs_n});")
        return
    ctx.emit("{")
    ctx.indent()
    ctx.emit(f"auto tilefoundry_elementwise_n = cute::make_layout({n});")
    for view, base in (("tilefoundry_elementwise_dst", dst_n), ("tilefoundry_elementwise_a", lhs_n), ("tilefoundry_elementwise_b", rhs_n)):
        ctx.emit(f"auto {view} = cute::make_tensor({base}.data(), tilefoundry_elementwise_n);")
    ctx.emit(f"tilefoundry::ops::elementwise(tilefoundry_elementwise_dst, {fn}, tilefoundry_elementwise_a, tilefoundry_elementwise_b);")
    ctx.dedent()
    ctx.emit("}")


@codegen.register(target.Target, tir.arith.Unary)
@codegen.register(target.Target, tir.cast.Cast)
def emit_unary(stmt, ctx: context.Context) -> None:
    """One source, always the bare tag -- a unary needs no lambda.

    An effect-form ``Cast`` is ``UnaryKind.CAST``: the store into the
    destination converts, so its functor is the identity.
    """
    src, dst = stmt.args
    src_n = ctx.expr(src)
    dst_n = ctx.expr(dst)
    kind = expr.UnaryKind.CAST if isinstance(stmt.callable, tir.cast.Cast) else stmt.callable.kind
    tag = UNARY_TAG[kind]
    n = dyn_clip(dst, (src,), ctx)
    if n is None:
        ctx.emit(f"tilefoundry::ops::elementwise({dst_n}, {tag}{{}}, {src_n});")
        return
    ctx.emit("{")
    ctx.indent()
    ctx.emit(f"auto tilefoundry_elementwise_n = cute::make_layout({n});")
    ctx.emit(f"auto tilefoundry_elementwise_dst = cute::make_tensor({dst_n}.data(), tilefoundry_elementwise_n);")
    ctx.emit(f"auto tilefoundry_elementwise_src = cute::make_tensor({src_n}.data(), tilefoundry_elementwise_n);")
    ctx.emit(f"tilefoundry::ops::elementwise(tilefoundry_elementwise_dst, {tag}{{}}, tilefoundry_elementwise_src);")
    ctx.dedent()
    ctx.emit("}")


__all__: list[str] = []
