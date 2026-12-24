"""Codegen for TIR ``PtrOf`` — emits a pointer to the source tensor.

``PtrOf(src)`` returns the device pointer of *src*.  For a ShardTensor
source the pointer is read through ``.data()`` on the engine (the
backing cute tensor / gmem pointer).
"""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi, context
from tilefoundry_nvidia.cuda.codegen.tir import cute_layout

from . import tensor_view


@codegen.register(target.Target, memory.PtrOf)
def emit(node: expr.Call, ctx: context.Context) -> str:
    source = node.args[0]
    if isinstance(source, expr.Call) and isinstance(source.target, tensor.Slice):
        base = source.args[0]
        pointer = ctx.expr(expr.Call(memory.PtrOf(), (base,), type=node.type))
        offset = tensor_view.register_start(source)
        if offset is None:
            layout = abi.materialised_layout(base.type.layout)
            if isinstance(layout, types.ComposedLayout):
                return pointer
            if not isinstance(layout, types.Layout):
                raise NotImplementedError(
                    "CUDA pointer slices require a plain source layout or a register shard"
                )
            coords = ", ".join(ctx.scalar(start) for start in tensor_view.window_starts(source))
            offset = f"{cute_layout.render_layout_value(layout, ctx)}(cute::make_coord({coords}))"
        return f"({pointer} + {offset})"
    if isinstance(source, expr.Call) and isinstance(source.target, memory.TensorView):
        return ctx.expr(source.args[0])
    return f"{ctx.expr(source)}.data()"


__all__: list[str] = []
