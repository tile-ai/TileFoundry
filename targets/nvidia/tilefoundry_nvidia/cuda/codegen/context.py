"""Function-local state for writing CUDA source."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Self

from tilefoundry import codegen
from tilefoundry.ir import expr


@dataclass
class Context(codegen.EmitContext):
    """Write one CUDA function with frame-local mesh aliases."""

    dynamic_extents: dict[str, str] = field(default_factory=dict)
    barrier_ids: Iterator[int] = field(default_factory=lambda: iter(range(1, 16)))
    grid_barrier_requests: list[None] = field(default_factory=list)
    mesh_aliases: dict[int, tuple[str, str]] = field(default_factory=dict)

    def frame(self, *, mesh_aliases: dict[int, tuple[str, str]] | None = None) -> Self:
        aliases = self.mesh_aliases.copy()
        if mesh_aliases is not None:
            aliases.update(mesh_aliases)
        return replace(self, memo={}, mesh_aliases=aliases)

    def bind_extents(self, params: Iterable[expr.Var]) -> None:
        """Say where the kernel reads the extent of every dimension its types leave open.

        The type is the only record of an open dimension, so the extent beside
        the pointer is where a body reads it; the first parameter naming a
        dimension is the one it is read from.
        """
        for param in params:
            for axis in codegen.dynamic_axes(param):
                dim = param.type.shape[axis]
                self.dynamic_extents.setdefault(dim.name, codegen.extent_name(param, axis))

    def require_grid_barrier_state(self) -> None:
        """Say the module must declare the state a grid barrier waits on."""
        self.grid_barrier_requests.append(None)

    def alloc_barrier_id(self) -> int:
        """Allocate the next named-barrier id for a sub-CTA sync in this kernel.

        Hardware exposes ids 0..15; id 0 is reserved for the whole-CTA barrier,
        so 1..15 are available. Each emitted ``bar.sync`` draws a fresh id; a
        sync op node emits once, so a loop body reuses its id. Raises when a
        single kernel needs more distinct named barriers than the hardware has:
        wrapping would hand two live runs one id, and ``bar.sync`` counts
        arrivals per id, so the first to fill its own count would release the
        other's threads early.
        """
        bid = next(self.barrier_ids, None)
        if bid is None:
            raise ValueError(
                "T.sync: too many distinct named barriers in one kernel "
                "(hardware supports ids 1..15 for sub-CTA sync)"
            )
        return bid


__all__ = ["Context"]
