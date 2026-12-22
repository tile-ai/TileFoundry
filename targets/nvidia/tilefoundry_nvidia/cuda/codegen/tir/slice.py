"""CUDA value emission for a window of registers."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.hir import tensor
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

from .memory import tensor_view


@codegen.register(target.Target, codegen.Role.EMIT, tensor.Slice)
def emit(window: expr.Call, ctx: context.Context) -> str:
    """Write a window of registers as the view its own type states over its first register.

    Lowering issues a window as it is when it has the type the instruction takes
    ([schedule §3](docs/spec/schedule.md#3-repeat-and-order)).
    """
    if tensor_view.register_start(window) is None:
        raise NotImplementedError("CUDA writes a Slice value only over a register shard")
    type_ = window.type
    return tensor_view.render_tensor_view(tensor_view.view_pointer(window), type_, type_.layout, ctx)


__all__: list[str] = []
