"""State of the CUDA kernel being written."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from tilefoundry import codegen
from tilefoundry.ir import core, expr, types

NAMED_BARRIERS = 15


@dataclass
class Context(codegen.EmitContext):
    """Write one CUDA kernel.

    ``mesh_scopes`` holds open mesh scopes that emit a C++ object, innermost last.
    Dynamic meshes emit no object and are omitted. ``barriers`` counts the named
    barriers taken, and ``grid_barrier`` records whether the kernel uses a grid barrier.
    ``includes`` holds the C++ files whose functions the kernel calls.
    """

    dynamic_extents: dict[str, str] = field(default_factory=dict)
    mesh_scopes: list[core.MeshScope] = field(default_factory=list)
    barriers: int = 0
    grid_barrier: bool = False
    includes: set[str] = field(default_factory=set)

    def bind_extents(self, params: Iterable[expr.Var]) -> None:
        """Say where the kernel reads every dimension its types leave open.

        The type is the only record of an open dimension, so the extent or the stride
        beside the pointer is where a body reads it; the first parameter naming a
        dimension is the one it is read from.
        """
        for param in params:
            for axis in codegen.dynamic_axes(param):
                dim = param.type.shape[axis]
                self.dynamic_extents.setdefault(dim.name, codegen.extent_name(param, axis))
        for param in params:
            for axis, stride in codegen.dynamic_strides(param, self.unit_ids).items():
                self.dynamic_extents.setdefault(stride.name, codegen.stride_name(param, axis))

    def name_parameter(self, param: expr.Var) -> None:
        """Name the tensor the body reads through the pointer parameter."""
        self.names[id(param)] = param.name if isinstance(param.type, types.ObjectType) else f"{param.name}_tensor"

    def call_source(self, fn: core.PrimFunction, args: Iterable[expr.Expr]) -> None:
        """Call the C++ function that is the body of *fn* and include its file."""
        self.includes.add(fn.source_file)
        self.emit_call(f"::{fn.name}", *args)

    def require_grid_barrier(self) -> None:
        self.grid_barrier = True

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
        self.barriers += 1
        if self.barriers > NAMED_BARRIERS:
            raise ValueError(
                "T.sync: too many distinct named barriers in one kernel "
                "(hardware supports ids 1..15 for sub-CTA sync)"
            )
        return self.barriers


__all__ = ["Context"]
