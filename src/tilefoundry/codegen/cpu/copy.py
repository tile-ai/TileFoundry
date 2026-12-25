"""Emit a whole-tensor host Copy through the device target's registered emitter."""

from tilefoundry.codegen import registry
from tilefoundry.ir.tir import memory
from tilefoundry.target import cpu

from .context import Context


@registry.register(cpu.Target, memory.Copy)
def emit_copy(node, ctx: Context) -> None:
    targets = {
        written.function.target
        for written in ctx.written.values()
        if not isinstance(written.function.target, cpu.Target)
    }
    if len(targets) != 1:
        raise NotImplementedError("host Copy requires exactly one device target")
    registry.registry.require((type(targets.pop()), memory.Copy))(node, ctx)


__all__ = []
