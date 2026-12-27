"""Emitter for ``tir.nn.ReLU`` (stmt-form pointwise ReLU).

Emits the one pointwise runtime entry with the ``relu_op`` tag as its ``fn``:
``tilefoundry::ops::elementwise(dst, relu_op{}, src)``. The element count is
the destination layout's, and the loop lives in the runtime header. The
destination tensor must already have been materialised by an ``Allocate``.
"""
from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir.tir import nn
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, nn.ReLU)
def emit(stmt, ctx: context.Context) -> None:
    src, dst = stmt.args[:2]
    ctx.emit_call("tilefoundry::ops::elementwise", dst, "tilefoundry::primitive::relu_op{}", src)


__all__: list[str] = []
