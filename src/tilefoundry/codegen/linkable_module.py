"""C++ source ready to add to a link project."""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core

from .linkable_function import LinkableFunction


@dataclass(frozen=True)
class LinkableModule:
    """One translation unit's target, source extension, preamble, and functions."""

    target: str
    language: str
    preamble: str
    functions: tuple[LinkableFunction, ...] = ()

    @classmethod
    def create(
        cls, target, root: core.Module, functions: tuple[LinkableFunction, ...]
    ) -> LinkableModule:
        """Assemble the source that holds *functions* of the program *root*."""
        raise tilefoundry_target.UnsupportedCapabilityError(
            f"{tilefoundry_target.summary(target)}: no code generator"
        )

    @property
    def source(self) -> str:
        """The translation unit: preamble, every declaration, then every definition."""
        parts = (
            self.preamble,
            *(fn.declaration for fn in self.functions),
            *(fn.definition for fn in self.functions),
        )
        return "\n\n".join(part.strip("\n") for part in parts if part.strip()) + "\n"

    def link(self, project: "CMakeProject") -> None:
        """Add this translation unit to the shared CMake project."""
        prefix = f"{self.target}_"
        index = sum(name.startswith(prefix) for name in project.sources)
        name = f"{prefix}{index}.{self.language}"
        project.add_source(name, self.source)


__all__ = ["LinkableModule"]
