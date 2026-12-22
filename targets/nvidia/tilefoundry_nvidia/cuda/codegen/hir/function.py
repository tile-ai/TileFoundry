"""Editable CUDA device bodies for HIR skeletons."""

from tilefoundry.ir import core
from tilefoundry_nvidia.cuda.codegen import context


def device_function(fn: core.Function, ctx: context.Context) -> None:
    """One editable device function receiving the kernel's cute parameter views."""
    resolved = ctx.program.symbols.by_function[id(fn)]
    params = ", ".join(f"auto {param.name}_tensor" for param in resolved.params)
    ctx.emit(f"__device__ void {resolved.symbol}({params}) {{")
    ctx.indent()
    ctx.emit(f"// TODO: {fn.name}")
    ctx.dedent()
    ctx.emit("}")


__all__ = ["device_function"]
