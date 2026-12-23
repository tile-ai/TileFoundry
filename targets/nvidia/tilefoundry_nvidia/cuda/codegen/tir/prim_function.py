"""Wrap a kernel's pointers in the cute tensors its ops index."""

from __future__ import annotations

from tilefoundry.ir import expr, types, utils
from tilefoundry_nvidia.cuda.codegen import abi, context

from .memory import render_shard_layout_value


def wrap_buffer(param: expr.Var, ctx: context.Context) -> None:
    """Wrap one parameter's pointer in the tensor the body indexes it through.

    The layout is the envelope the whole dispatch range fits in, so one kernel
    covers every shape its type admits; a sharded parameter carries which part
    of that envelope this unit holds.
    """
    name = param.name
    total = utils.shape_numel_upper_bound(param.type.shape)
    layout = f"cute::make_layout(cute::Shape<cute::Int<{total}>>{{}})"
    pointer = f"cute::make_tensor(cute::make_gmem_ptr({name}), {layout})"
    shard = abi.materialised_layout(param.type.layout)
    if isinstance(shard, types.ShardLayout):
        value = render_shard_layout_value(shard, ctx.dynamic_extents, param.type.storage, ctx)
        pointer = f"tilefoundry::make_shard_tensor({pointer}, {layout}, {value})"
    ctx.declare_parameter(param, pointer)


__all__ = ["wrap_buffer"]
