"""CUDA value emission for tuple indexing."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.hir import tensor
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, tensor.TupleGetItem)
def emit(node: expr.Call, ctx: context.Context) -> str:
    """Render a constant or runtime tuple selection."""
    tuple_var, index = node.args
    held = ctx.expr(tuple_var)
    if isinstance(index, expr.Constant):
        return f"cute::get<{index.value}>({held})"
    return f"{held}[{ctx.scalar(index)}]"


__all__: list[str] = []
