"""Refuse stmatrix emission until runtime support exists."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.ir.tir import memory


@codegen.register(target.Target, memory.StMatrix)
def emit(stmt, ctx: "CudaEmitter") -> None:
    raise RuntimeError("tir.cuda.memory.StMatrix: no emitter without stmatrix runtime support")


__all__: list[str] = []
