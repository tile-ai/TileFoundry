"""Turn a Module and the functions it holds into their linkable forms, for every target."""

from __future__ import annotations

from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, tir
from tilefoundry.target import cpu

from .linkable_function import LinkableFunction
from .linkable_module import LinkableModule
from .signature import export_name, mangle


def build_function(
    root: core.Module, ref: core.FunctionRef, ctx: valuation.Context, written: dict[int, LinkableFunction]
) -> LinkableFunction:
    """Write one function through the class its target binds.

    *ctx* carries the Module that holds the function and its topologies. *written* holds the
    functions built so far, by identity, so a call finds its callee there.
    """
    fn = ctx.function
    return fn.target.resolve(LinkableFunction, ctx, export_name(root, ref, fn), mangle(root, (*ref.path, ref.name)), written)


def build_module(root: core.Module) -> tuple[LinkableModule, ...]:
    """Build the functions of the program: one linkable per Module of kernels, then the host's.

    Device functions are built first, so a host entry finds every kernel it launches.
    A device function with a ``source_file`` that no Launch names is not a kernel: its callers
    include it.
    ``Module.entry`` comes first in its group so the loader binds it as the first export.
    """
    device, host = {}, []
    entry = core.FunctionRef((), root.entry)
    collected = valuation.collect_functions(root)
    launched = {
        id(core.resolve(ctx.module, launch.args[0])[1])
        for ctx in collected.values()
        for launch in tir.launch.launches(ctx.function)
    }
    for ref, ctx in sorted(collected.items(), key=lambda item: item[0] != entry):
        if not isinstance(ctx.function, core.PrimFunction):
            raise ValueError(f"codegen: lower HIR function {root.name}.{ref.qualified_name} to TIR first")
        on_host = isinstance(ctx.function.target, cpu.Target)
        if ctx.function.source_file is not None:
            if on_host:
                raise NotImplementedError(f"{root.name}.{ref.qualified_name}: a CPU function cannot have a source_file")
            if ref != entry and id(ctx.function) not in launched:
                continue
        (host if on_host else device.setdefault(id(ctx.module), [])).append((ref, ctx))
    targets = {ctx.function.target for held in device.values() for _, ctx in held}
    if len(targets) != 1:
        raise ValueError(f"codegen: expected one device Target, found {len(targets)}")
    written, modules = {}, []
    for held in filter(None, (*device.values(), host)):
        for ref, ctx in held:
            written[id(ctx.function)] = build_function(root, ref, ctx, written)
        functions = tuple(written[id(ctx.function)] for _, ctx in held)
        modules.append(functions[0].function.target.resolve(LinkableModule, root, functions))
    return tuple(modules)


__all__ = ["build_function", "build_module"]
