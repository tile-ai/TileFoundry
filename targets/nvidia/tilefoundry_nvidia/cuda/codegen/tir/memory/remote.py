"""Render the part of a tensor that other units hold."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr, utils
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, memory.Remote)
def emit(node: expr.Call, ctx: context.Context) -> str:
    source, coords = node.args
    names = [name for _, name in utils.axis_keys(source.type.layout.mesh)]
    axes = ", ".join(f"cute::Int<{names.index(axis)}>{{}}" for axis in node.target.axes)
    units = ", ".join(ctx.scalar(coord) for coord in coords.elements)
    return (
        f"{ctx.expr(source)}.remote(cute::make_tuple("
        f"cute::make_tuple({axes}), cute::make_tuple({units})))"
    )


__all__: list[str] = []
