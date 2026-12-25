"""SM90 tensor-map asynchronous copy declaration and operand patterns."""

from __future__ import annotations

from enum import Enum

from tilefoundry.interfaces import access, typeinfer, verify
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir.pattern import predicates
from tilefoundry.ir.tir import memory
from tilefoundry.ir.types import int_tuple

TMA_RANK = 5
BOX_EXTENT = 256
TMA_UNIT_BITS = 16 * 8
SWIZZLE_PLACE = "swizzle"
TMA_STORAGES = (expr.StorageKind.GMEM, expr.StorageKind.SMEM)


class TmaSwizzle(Enum):
    """The shared-memory swizzle selected when the tensor map is encoded."""

    NONE = 0
    SW32 = 32
    SW64 = 64
    SW128 = 128

def dim_wildcard(name: str) -> pattern.Wildcard:
    return pattern.Wildcard(name)


def dim_formulas(name: str, dtype: str, *, span: int | None = None) -> tuple:
    dim = pattern.Wildcard(name)
    parts = [*dim_range(name), pattern.Bits(dtype) * dim % TMA_UNIT_BITS == 0]
    if span is not None:
        parts.append(pattern.Bits(dtype) * dim <= span * 8)
    return tuple(parts)


def dim_range(name: str) -> tuple:
    dim = pattern.Wildcard(name)
    return dim >= 1, dim <= BOX_EXTENT


def tma_box_pattern(dtype: str, *, allow_partial=False) -> pattern.Switch:
    rest = tuple(dim_wildcard(f"dim{index}") for index in range(1, TMA_RANK))
    rest_formulas = tuple(
        formula for index in range(1, TMA_RANK) for formula in dim_range(f"dim{index}")
    )
    plain_dims = (dim_wildcard("dim0"), *rest)
    boxes = {
        TmaSwizzle.NONE: pattern.Layout(
            predicates=(
                pattern.Strided(allow_partial=allow_partial),
                pattern.BoxDims(plain_dims, dtype, BOX_EXTENT, allow_partial=allow_partial),
                *dim_formulas("dim0", dtype),
                *rest_formulas,
            )
        )
    }
    for index, mode in enumerate(
        (mode for mode in TmaSwizzle if mode is not TmaSwizzle.NONE),
        TMA_RANK,
    ):
        leading = f"dim{index}"
        base = pattern.Wildcard("swizzle_base")
        dims = (dim_wildcard(leading), *rest)
        offset = pattern.Wildcard("offset")
        boxes[mode] = pattern.ComposedLayout(
            pattern.Swizzle(mode.value.bit_length() - 5, base, 3),
            offset,
            pattern.Layout(
                predicates=(
                    pattern.Strided(allow_partial=allow_partial),
                    pattern.BoxDims(
                        dims,
                        dtype,
                        BOX_EXTENT,
                        span=mode.value,
                        allow_partial=allow_partial,
                    ),
                    *dim_formulas(leading, dtype, span=mode.value),
                    *rest_formulas,
                )
            ),
            predicates=(
                pattern.Bits(dtype) * pattern.Table((1, 2, 4, 8, 16))[base] == 128,
            ),
        )
    return pattern.Switch(
        SWIZZLE_PLACE, boxes,
        predicates=(
            pattern.In(pattern.Wildcard(SWIZZLE_PLACE), (TmaSwizzle.NONE,))
            | (pattern.Wildcard("offset") * (pattern.Bits(dtype) // 8) % 128 == 0),
        ),
    )


def tensor_map_box(type_):
    """The shared box's physical runs and swizzle, in element units."""
    layout = type_.layout.layout if isinstance(type_.layout, types.ShardLayout) else type_.layout
    plain = types.plain_layout(layout)
    swizzle = types.get_swizzle_portion(layout)
    span = None if swizzle is None or not swizzle.bits else 16 << swizzle.bits
    profile = int_tuple.compatible_profile(plain.shape, type_.shape)
    box = types.unflatten(types.flatten(plain), profile)
    return predicates.box_runs(box, type_.dtype.bit_width, span, BOX_EXTENT), swizzle


def tma_global_pattern(dtype: str) -> pattern.Layout:
    steps = tuple(pattern.Wildcard(f"step{index}") for index in range(1, TMA_RANK))
    return pattern.Layout(
        predicates=(
            pattern.Strided(),
            pattern.TensorMap(steps, dtype),
            *(pattern.Bits(dtype) * step % TMA_UNIT_BITS == 0 for step in steps),
        )
    )


def tma_operand_pattern(storage: str, dtype: str) -> pattern.Switch:
    return pattern.Switch(
        storage,
        {
            expr.StorageKind.GMEM: tma_global_pattern(dtype),
            expr.StorageKind.SMEM: tma_box_pattern(dtype),
        },
    )


def warp_scope() -> pattern.Mesh:
    layout = pattern.Layout(
        ((pattern.Star(pattern.Or(1)), 32),),
        ((pattern.Star(pattern.Wildcard()), 1),),
    )
    sliced = pattern.ComposedLayout(
        inner=None,
        offset=pattern.Wildcard("p0"),
        outer=layout,
        predicates=(pattern.Wildcard("p0") % 32 == 0, pattern.Forward(), pattern.Injective()),
    )
    return pattern.Mesh(("thread",), sliced)


@expr.register_op(dialect="T", category="async", name="copy_async_tensor")
class CopyAsyncTensor(expr.Op):
    """Move one tensor-map box between global and shared memory."""

    capability = expr.OpCapability("cp.async.bulk.tensor")
    resource = "tma_engine"

    src = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.READ,
        pattern=pattern.operand_tile(
            0,
            TMA_STORAGES,
            tma_operand_pattern(pattern.storage_place(0), pattern.dtype_place(0)),
        ),
    )
    dst = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.WRITE,
        pattern=pattern.operand_tile(
            1,
            TMA_STORAGES,
            tma_operand_pattern(pattern.storage_place(1), pattern.dtype_place(1)),
        ),
    )
    between = (
        pattern.SameConstraint("shape", "src", "dst"),
        pattern.SameConstraint("dtype", "src", "dst"),
        pattern.DistinctConstraint("storage", "src", "dst"),
        pattern.SameModesConstraint("src", "dst"),
    )
    execution_mesh = expr.ParamDef(
        kind="attribute",
        annotation=types.Mesh,
        pattern=warp_scope(),
        optional=True,
        default=None,
    )


memory.register_copy_semantics(CopyAsyncTensor, verify=False)


@expr.register_op(dialect="T", category="async", namespace="cuda", name="tensor_map")
class TensorMap(expr.Op):
    """Encode an opaque CUDA tensor map on the host, in element units."""

    tensor = expr.ParamDef(kind="input")
    layout = expr.ParamDef(kind="attribute", annotation=types.Layout)
    box = expr.ParamDef(kind="attribute", annotation=tuple)
    swizzle = expr.ParamDef(kind="attribute", default=None)


@expr.register_op(dialect="T", category="async", namespace="cuda", name="copy_async_tensor_tx")
class CopyAsyncTensorTx(expr.Op):
    """Load a box from an explicit tensor map and complete on a warp's barrier."""

    execution_mesh = expr.ParamDef(kind="attribute", annotation=types.Mesh, pattern=warp_scope(), optional=True, default=None)
    map = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ)
    start = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ)
    dst = expr.ParamDef(kind="input", effect=expr.MemoryEffect.WRITE)
    barrier = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ | expr.MemoryEffect.WRITE)


@expr.register_op(dialect="T", category="async", namespace="cuda", name="copy_async_tensor_store")
class CopyAsyncTensorStore(expr.Op):
    """Store a shared box through an explicit tensor map, completing before return."""

    execution_mesh = expr.ParamDef(kind="attribute", annotation=types.Mesh, pattern=warp_scope(), optional=True, default=None)
    map = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ)
    start = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ)
    src = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ)


@verify.register(CopyAsyncTensorTx)
@verify.register(CopyAsyncTensorStore)
def admit_tensor_map_transfer(call, ctx):
    """Admit the TMA legality established only by lowering (D4).

    See [TMA](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/tir.md#tensor-map-copy-ops).
    """
    return None


@access.register_relation(CopyAsyncTensorTx)
@access.register_relation(CopyAsyncTensorStore)
def tensor_tx_access(call, ctx):
    shared = ctx.type_of(call.args[2])
    rank = len(shared.shape)
    boundaries = (access.unread(rank, 0), access.unread(rank, 0), access.identity(rank))
    if isinstance(call.target, CopyAsyncTensorTx):
        boundaries = (*boundaries, access.state(ctx.type_of(call.args[3]), rank))
    return access.iterating(shared.shape, (*boundaries, access.unread(rank, 0)))


@typeinfer.register(TensorMap)
def _(call, ctx):
    return types.ObjectType("cuda.tensor_map")


@typeinfer.register(CopyAsyncTensorTx)
@typeinfer.register(CopyAsyncTensorStore)
def _(call, ctx):
    return types.TupleType.Void


__all__ = [
    "admit_tensor_map_transfer", "tensor_tx_access", "tensor_map_box",
    "BOX_EXTENT", "CopyAsyncTensor", "CopyAsyncTensorTx", "CopyAsyncTensorStore", "TensorMap",
    "SWIZZLE_PLACE", "TMA_RANK", "TMA_STORAGES", "TMA_UNIT_BITS", "tma_box_pattern",
    "tma_global_pattern", "tma_operand_pattern", "TmaSwizzle", "warp_scope",
]
