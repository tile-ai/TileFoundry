"""CUDA value emission for tuple indexing."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.ir.hir import tensor
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


def constant_index(index: expr.Constant) -> int:
    """The element a constant TupleGetItem index selects."""
    selected = index.value
    if not isinstance(selected, int) or isinstance(selected, bool):
        raise ValueError("CUDA TupleGetItem constant index must be an integer")
    return selected


@codegen.register(target.Target, codegen.Role.EMIT, expr.Tuple)
def tuple_value(node: expr.Tuple, ctx: context.Context) -> str:
    """Render a homogeneous array or a heterogeneous tuple value."""
    elements = node.elements
    rendered = tuple(ctx.expr(element) for element in elements)
    values = ", ".join(rendered)
    if elements and all(element.type == elements[0].type for element in elements[1:]):
        return f"cute::array<decltype({rendered[0]}), {len(elements)}>{{{values}}}"
    return f"cute::make_tuple({values})"


@codegen.register(target.Target, codegen.Role.EMIT, tensor.TupleGetItem)
def emit(node: expr.Call, ctx: context.Context) -> str:
    """Render a constant or runtime tuple selection."""
    tuple_var, index = node.args
    held = ctx.expr(tuple_var)
    if isinstance(index, expr.Constant):
        return f"cute::get<{constant_index(index)}>({held})"
    return f"{held}[{ctx.scalar(index)}]"


__all__: list[str] = []
