"""Function-local state for writing a CPU entry."""

from dataclasses import dataclass, field

from tilefoundry.codegen import context, linkable_function
from tilefoundry.ir import core, types


@dataclass
class Context(context.EmitContext):
    """Write a host entry and collect the launchers it calls."""

    includes: set[str] = field(default_factory=set)
    object_types: dict[str, str] = field(default_factory=dict)

    written: dict[int, linkable_function.LinkableFunction] = field(default_factory=dict)
    launchers: list[linkable_function.LinkableFunction] = field(default_factory=list)

    def declare_object_type(self, kind: str, declaration: str, header: str) -> None:
        """Record the representation and header supplied by a target's host emitter."""
        self.object_types[kind] = declaration
        self.includes.add(header)

    def emit_declaration(self, var, text: str) -> None:
        if isinstance(var.type, types.ObjectType):
            self.emit(f"{self.object_types[var.type.kind]} {self.name_for(var)} = {text};")
        else:
            super().emit_declaration(var, text)

    def launcher(self, callee: core.PrimFunction) -> linkable_function.LinkableFunction:
        """The launcher written for *callee*, whose unit ids and strides this entry takes too."""
        launcher = self.written[id(callee)]
        self.launchers.append(launcher)
        self.unit_ids = tuple(dict.fromkeys((*self.unit_ids, *launcher.signature.leading)))
        self.strides = tuple(dict.fromkeys((*self.strides, *launcher.signature.strides)))
        return launcher


__all__ = ["Context"]
