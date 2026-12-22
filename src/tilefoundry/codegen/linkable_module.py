"""C++ source ready to add to a link project."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LinkableModule:
    """One translation unit's target, source extension, and complete source."""

    target: str
    language: str
    source: str

    def link(self, project: "CMakeProject") -> None:
        """Add this translation unit to the shared CMake project."""
        prefix = f"{self.target}_"
        index = sum(name.startswith(prefix) for name in project.sources)
        name = f"{prefix}{index}.{self.language}"
        project.add_source(name, self.source)


__all__ = ["LinkableModule"]
