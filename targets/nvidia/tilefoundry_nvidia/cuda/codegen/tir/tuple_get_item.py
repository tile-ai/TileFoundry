"""CUDA value emission for tuple indexing."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.hir import tensor
from tilefoundry_nvidia.cuda import target


def constant_index(index: expr.Constant) -> int:
    """The element a constant TupleGetItem index selects."""
    selected = index.value
    if not isinstance(selected, int) or isinstance(selected, bool):
        raise ValueError("CUDA TupleGetItem constant index must be an integer")
    return selected


@codegen.register(target.Target, tensor.TupleGetItem)
def emit(node: expr.Call, ctx: "CudaEmitter") -> str:
    """Render a constant or runtime tuple selection."""
    tuple_var, index = node.args
    held = ctx.expr(tuple_var)
    if isinstance(index, expr.Constant):
        return f"cute::get<{constant_index(index)}>({held})"
    return f"{held}[{ctx.scalar(index)}]"


__all__: list[str] = []
