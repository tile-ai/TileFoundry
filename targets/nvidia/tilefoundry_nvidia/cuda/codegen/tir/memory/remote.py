"""Render the part of a tensor that other units hold."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, memory.Remote)
def emit(node: expr.Call, ctx: context.Context) -> str:
    source, coords = node.args
    shard = source.type.layout
    entries = ["cute::_"] * types.rank(types.flatten(shard.layout))
    names = [name for _, name in utils.axis_keys(shard.mesh)]
    for axis, coord in zip(node.target.axes, coords.elements, strict=True):
        entries[shard.attrs[names.index(axis)].axis] = ctx.scalar(coord)
    return f"{ctx.expr(source)}.remote(cute::make_coord({', '.join(entries)}))"


__all__: list[str] = []
