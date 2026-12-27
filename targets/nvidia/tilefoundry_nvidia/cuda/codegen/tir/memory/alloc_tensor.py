"""Emit plain or sharded CUDA tensor storage for an Allocate statement."""

from __future__ import annotations

from types import MappingProxyType

from tilefoundry import services
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia.cuda.codegen import abi, context
from tilefoundry_nvidia.cuda.target import facts

from .tensor_view import shard_engine_layout, tensor_value

ARRAY = MappingProxyType({
    expr.StorageKind.SMEM: ("__shared__ ", "cute::make_smem_ptr"),
    expr.StorageKind.RMEM: ("", "cute::make_rmem_ptr"),
})


def emit_allocate(stmt: core.Allocate, ctx: context.Context) -> None:
    """Materialize plain or sharded storage for one allocation.

    Shard layout shapes are global and backing storage uses their derived local
    shape, except for shared memory split across the block's *threads*: shared
    memory belongs to the CTA, ``local()`` offsets into it by the unit's
    own base, and a buffer sized to one unit's share is read past by every
    unit but the first. The local shape stays right for rmem -- a thread's
    registers are its own -- and for a cta-scoped mesh, where each CTA owns its
    slice. See [shard §7.1.1](docs/spec/shard.md#711-layoutshape).
    """
    var, type_ = stmt.var, stmt.var.type
    if type_.storage not in ARRAY:
        raise NotImplementedError(f"CUDA allocates shared memory or registers, not {type_.storage}")
    space, pointer = ARRAY[type_.storage]
    layout = abi.materialised_layout(type_.layout)
    held = shard_engine_layout(layout, type_.storage) if isinstance(layout, types.ShardLayout) else layout
    bounds = services.dim_range(types.cosize(held))
    if bounds is None:
        raise NotImplementedError(f"CUDA allocation needs an upper bound for {var.name!r}")
    total = bounds[1] - 1
    name = f"{ctx.name_for(var)}_buf"
    alignment = facts.shared_alignment(type_, 128) if type_.storage is expr.StorageKind.SMEM else max(16, -(-type_.dtype.bit_width // 8))
    ctx.emit(f"{space}__align__({alignment}) {abi.dtype_to_cpp(type_.dtype.name)} {name}[{total}];")
    ctx.emit_declaration(var, tensor_value(f"{pointer}({name})", type_, type_.layout, ctx))


__all__ = ["emit_allocate"]
