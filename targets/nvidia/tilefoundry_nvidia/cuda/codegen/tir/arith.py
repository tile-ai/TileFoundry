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
    expr.BinaryKind.EQ: "tilefoundry::primitive::eq_op",
    expr.BinaryKind.NE: "tilefoundry::primitive::ne_op",
    expr.BinaryKind.LT: "tilefoundry::primitive::lt_op",
    expr.BinaryKind.LE: "tilefoundry::primitive::le_op",
    expr.BinaryKind.GT: "tilefoundry::primitive::gt_op",
    expr.BinaryKind.GE: "tilefoundry::primitive::ge_op",
})

COMPARE_KINDS = frozenset((
    expr.BinaryKind.EQ, expr.BinaryKind.NE, expr.BinaryKind.LT,
    expr.BinaryKind.LE, expr.BinaryKind.GT, expr.BinaryKind.GE,
))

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
    layout = utils.filter_topologies(layout)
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
            raise ValueError(f"CUDA pointwise {role} axis {axis} has a different local extent or split from dst")
        strides.append(0 if size == 1 else stride)
    if pad == 0 and src_axes == dst_axes:
        return None
    return dst_shape, tuple(strides)


def broadcast_view(rhs_n: str, modes, ctx: context.Context) -> str:
    """Bind *rhs_n* read through a stride-0 layout, and name the binding."""
    shape, stride = modes
    name = f"bcast_{ctx.next_id()}"
    ctx.emit(
        f"auto {name} = tilefoundry::local_tensor({rhs_n}).compose("
        f"{render_layout_value(types.Layout(shape, stride), ctx)});"
    )
    return name


def broadcast_operands(dst, operands, ctx: context.Context) -> tuple[str, ...]:
    """Read each named operand through the destination's local broadcast axes."""
    names = []
    for role, value in operands:
        name, modes = ctx.expr(value), broadcast_modes(dst.type, value.type, role)
        names.append(name if modes is None else broadcast_view(name, modes, ctx))
    return tuple(names)


def binary_fn(kind: expr.BinaryKind, dst_t: str, in_ts: tuple[str, ...]) -> str:
    """The ``fn`` a binary kind calls with: the op tag, or a lambda."""
    tag = BINARY_TAG[kind]
    if kind in COMPARE_KINDS:
        if len(set(in_ts)) == 1:
            return f"{tag}{{}}"
        common_ts = tuple("float" if t in ("half", "__nv_bfloat16", "__nv_fp8_e4m3") else t for t in in_ts)
        cast_t = f"std::common_type_t<{', '.join(common_ts)}>"
    elif len({dst_t, *in_ts}) <= 1:
        return f"{tag}{{}}"
    else:
        cast_t = dst_t
    return (
        f"[](auto a, auto b) {{ return {tag}{{}}({cast_t}(a), {cast_t}(b)); }}"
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
    names = broadcast_operands(dst, (("lhs", lhs), ("rhs", rhs)), ctx)
    fn = binary_fn(
        stmt.callable.kind,
        cpp_dtype(dst.type),
        (cpp_dtype(lhs.type), cpp_dtype(rhs.type)),
    )
    ctx.emit_call("tilefoundry::ops::elementwise", dst, fn, *names)


@codegen.register(target.Target, tir.arith.Unary)
@codegen.register(target.Target, tir.cast.Cast)
def emit_unary(stmt, ctx: context.Context) -> None:
    """One source, always the bare tag -- a unary needs no lambda.

    An effect-form ``Cast`` is ``UnaryKind.CAST``: the store into the
    destination converts, so its functor is the identity.
    """
    src, dst = stmt.args
    kind = expr.UnaryKind.CAST if isinstance(stmt.callable, tir.cast.Cast) else stmt.callable.kind
    ctx.emit_call("tilefoundry::ops::elementwise", dst, f"{UNARY_TAG[kind]}{{}}", src)


__all__ = ["broadcast_operands"]
