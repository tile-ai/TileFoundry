"""CUDA value emission for a window of registers."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context

from .memory import tensor_view


@codegen.register(target.Target, codegen.Role.EMIT, tensor.Slice)
def emit(let: core.LetStmt, ctx: context.Context) -> None:
    """Write a window of registers as the view its own type states over its first register.

    Lowering issues a window as it is when it has the type the instruction takes
    ([schedule §3](docs/spec/schedule.md#3-repeat-and-order)).
    """
    window = let.value
    if tensor_view.register_start(window) is None:
        raise NotImplementedError("CUDA writes a Slice value only over a register shard")
    type_ = window.type
    pointer_type = types.PointerType(type_.dtype, type_.storage)
    pointer = expr.Call(memory.PtrOf(), (window,), type=pointer_type)
    view = memory.TensorView(layout=type_.layout, shape=tuple(type_.shape))
    bound = core.LetStmt(let.var, expr.Call(view, (pointer,), type=type_))
    ctx.handler_for(memory.TensorView)(bound, ctx)


__all__: list[str] = []
