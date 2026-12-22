"""Function-local state for writing a CPU entry."""

from dataclasses import dataclass, field

from tilefoundry.codegen import context, launcher
from tilefoundry.ir import core


@dataclass
class Context(context.EmitContext):
    """Write a host entry and collect the launcher declarations it uses."""

    launches: dict[int, core.ModuleFunction] = field(default_factory=dict)
    declarations: dict[str, None] = field(default_factory=dict)

    def declare_launcher(self, fn: core.ModuleFunction) -> str:
        writer = launcher.LauncherEmitter(self.program.targets[id(fn)], self.program)
        declaration = writer.context()
        writer.visit(fn, declaration)
        self.declarations[declaration.source().rstrip("\n")] = None
        return writer.symbol(fn)


__all__ = ["Context"]
