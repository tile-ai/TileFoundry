"""The CPU host entries of a program and the one source file that holds them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tilefoundry import target as tilefoundry_target
from tilefoundry.codegen import emitter, linkable_function, linkable_module, signature, template
from tilefoundry.ir import utils
from tilefoundry.target import cpu

from .emitter import HostEmitter

TEMPLATES = Path(__file__).parent / "templates"


@tilefoundry_target.bind(cpu.Target, linkable_function.LinkableFunction)
@dataclass(frozen=True, kw_only=True)
class HostLinkableFunction(linkable_function.LinkableFunction):
    """A host entry, and the declarations of the launchers it calls."""

    launchers: tuple[str, ...]
    includes: tuple[str, ...] = ()

    @classmethod
    def create(cls, target, ctx, name, symbol, written) -> HostLinkableFunction:
        fn = ctx.function
        emitted = HostEmitter(target).write(fn, symbol=symbol, module=ctx.module, written=written)
        declared = []
        for param in fn.params:
            declared.append(f"tvm::ffi::Tensor {param.name}")
            declared.extend(f"int64_t {emitter.stride_name(param, mode)}" for mode in utils.dynamic_strides(param.type))
        params = ", ".join(declared)
        definition = template.render(
            TEMPLATES,
            "cpu_entry.cpp.j2",
            host_symbol=symbol,
            params=params,
            body_lines=emitted.source().splitlines(),
            entry_name=name,
        )
        return cls(
            name=name,
            declaration=f"void {symbol}({params});",
            definition=definition,
            function=fn,
            signature=signature.callable_signature(symbol, fn),
            exported=True,
            includes=tuple(sorted(emitted.includes)),
            launchers=tuple(launcher.declaration.rstrip("\n") for launcher in emitted.launchers),
        )


@tilefoundry_target.bind(cpu.Target, linkable_module.LinkableModule)
class HostLinkableModule(linkable_module.LinkableModule):
    """The host source uses the scaffold's fixed filename."""

    @classmethod
    def create(cls, target, root, functions) -> HostLinkableModule:
        launchers = dict.fromkeys(launcher for function in functions for launcher in function.launchers)
        includes = sorted({header for function in functions for header in function.includes})
        preamble = "".join(f"#include <{header}>\n" for header in includes)
        preamble += template.render(TEMPLATES, "cpu_preamble.cpp.j2", launcher_decls=launchers)
        return cls("cpu", "cpp", preamble, functions)

    def link(self, project) -> None:
        """Add the source and one function that calls the load functions of the device sources."""
        load = template.render(TEMPLATES, "load_unit_ids.cpp.j2", functions=project.load_unit_ids)
        project.add_source("host.cpp", self.source + load)


__all__ = ["HostLinkableFunction", "HostLinkableModule"]
