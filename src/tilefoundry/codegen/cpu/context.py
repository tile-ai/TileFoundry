"""Function-local state for writing a CPU entry."""

from dataclasses import dataclass, field

from tilefoundry.codegen import context, linkable_function
from tilefoundry.ir import core


@dataclass
class Context(context.EmitContext):
    """Write a host entry and collect the launchers it calls."""

    written: dict[int, linkable_function.LinkableFunction] = field(default_factory=dict)
    launchers: list[linkable_function.LinkableFunction] = field(default_factory=list)

    def launcher(self, callee: core.PrimFunction) -> linkable_function.LinkableFunction:
        """The launcher written for *callee*, whose leading unit ids this entry then takes too."""
        launcher = self.written[id(callee)]
        self.launchers.append(launcher)
        self.unit_ids = tuple(dict.fromkeys((*self.unit_ids, *launcher.signature.leading)))
        return launcher


__all__ = ["Context"]
