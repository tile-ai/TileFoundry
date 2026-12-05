"""What the shared codegen context does not know: CUDA's types and counters.

Everything a compile carries regardless of target lives in
:class:`tilefoundry.codegen.context.CodegenContext`; what is added here is
CUDA's alone -- the dtype spelling, the named-barrier ids the hardware counts,
and the device state a kernel asks for while it is being written. Handler
registration lives in ``tilefoundry.visitor_registry``, keyed by this target.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import expr, types, utils
from tilefoundry_nvidia.cuda import target as cuda_target

Geometry = tuple[tuple[object, object, object], tuple[object, object, object]]

ALLOCATION_BYTES = 16
"""The boundary every shared and register allocation starts on.

The memory family places offsets on it ([analysis §1.2.2](docs/spec/analysis.md#122-memory)),
and the dynamic shared-memory base and every declared buffer are aligned to it.
"""

@dataclass(frozen=True)
class Origin:
    """Where a tensor's first element sits in a kernel parameter.

    It is ``offset`` bytes past the parameter's pointer, plus a multiple of
    ``step`` that only the device knows; ``step`` is 0 when nothing is left.
    """

    parameter: str
    offset: int
    step: int


CUDA_CPP: Mapping[str, str] = MappingProxyType({
    "f32": "float",
    "bf16": "__nv_bfloat16",
    "f16": "half",
    "fp8e4m3": "__nv_fp8_e4m3",
    "i32": "int",
    "i64": "long long",
})


def topology_enumerator(name: str) -> str:
    """Map a topology name to its C++ ``tilefoundry::TopologyLevel`` enumerator.

    Loud on an unknown topology rather than silently defaulting.
    """
    enumerators = {
        "gpu": "tilefoundry::TopologyLevel::gpu",
        "cta": "tilefoundry::TopologyLevel::cta",
        "thread": "tilefoundry::TopologyLevel::thread",
    }
    try:
        return enumerators[name]
    except KeyError:
        raise ValueError(
            f"unknown topology {name!r}; expected one of {sorted(enumerators)}"
        ) from None


def float_literal(value) -> str:
    """A C++ float literal spelling of a Python number."""
    return repr(float(value)) + "f"


def materialised_layout(layout):
    """The layout a value is written in: the physical projection of a shard layout.

    Every emitter that wraps a value or asks how it was wrapped reads this. A tile
    that varies only per CTA is then plain to the threads of that CTA. See
    [shard §6.1](docs/spec/shard.md#61-shard-attr-semantics).
    """
    return utils.physical_layout(layout) if isinstance(layout, types.ShardLayout) else layout


def scalar_read(var, ctx: "Context") -> str:
    """Read element zero of a one-element tensor variable, as a scalar."""
    name = ctx.name_for(var)
    return f"{name}_tensor(0)" if ctx.is_kernel_param(var) else f"{name}(0)"


@tilefoundry_target.bind(cuda_target.Target, codegen.EmitContext)
class Context(codegen.EmitContext):
    """A compile writing CUDA: the shared context plus what only CUDA states."""

    target_kind = cuda_target.Target

    @classmethod
    def create(cls, target, view):
        """Create target-owned emission state from a group view."""
        return cls(
            symbols=view.symbols, target=target, launches=view.launches,
            codegen_context=view.codegen,
        )

    def __init__(
        self,
        *,
        symbols: Mapping[int, codegen.CallableSignature] | None = None,
        target: tilefoundry_target.Target | None = None,
        launches: Mapping[int, Geometry] | None = None,
        codegen_context: object | None = None,
    ) -> None:
        super().__init__(
            codegen.registry,
            symbols=symbols,
            target=target,
            codegen_context=codegen_context,
        )
        self.mesh_aliases: dict[int, tuple[str, str]] = {}
        self.launches: Mapping[int, Geometry] = {} if launches is None else launches
        """The geometry each device function is launched at, keyed by ``id(fn)``."""
        self.dynamic_extents: dict[str, str] = {}
        """Where the kernel being written reads each open dimension's extent."""
        self.next_barrier_id = 1
        self.needs_grid_barrier_state = False
        """Set while emitting a grid barrier, which the module declares state for."""
        self.names_smem_base = False
        self.alignments: dict[int, int] = {}
        """The bytes each bound tensor's first element is known to be aligned to."""
        self.origins: dict[int, Origin] = {}
        """Where each bound tensor read from a kernel parameter starts in it."""
        self.launch_kernel = ""
        """The kernel whose launch checks are being gathered."""
        self.loop_terms: Mapping[int, tuple[int, int]] = {}
        """Each loop index of that kernel as a constant plus a multiple of a step."""
        self.entered: list[bool] = []
        """Whether each block open around the line being written is entered on every launch."""
        self.kernel_blocks = 0
        """How many of those blocks were open before that kernel's own."""
        self.may_leave = False
        """Whether a statement written earlier in that kernel can leave it."""
        self.launch_operands: dict[tuple[str, str], str] = {}
        """The name declared ahead of the kernel for each pair of operand types a check reads."""
        self.launch_checks: list[str] = []
        """What the launcher of the kernel being written tests before it launches."""
        self.sources: dict[int, tuple] = {}
        """What each bound view, pointer or tuple was written over; see ``write_over``."""

    def declare_smem_base(self, write: Callable[[Context], None]) -> None:
        """Run *write*, declaring the dynamic shared-memory base ahead of it if it names the base.

        The base addresses the kernel's whole dynamic shared memory, so it is
        declared once before the first statement, where every later scope can
        reach it.
        """
        self.names_smem_base = False
        body = self.capture(write)
        if self.names_smem_base:
            self.emit(f"extern __shared__ __align__({ALLOCATION_BYTES}) unsigned char smem_base[];")
        if body:
            self.lines.extend(body.split("\n"))

    def smem_base(self) -> str:
        """Name the byte-addressed dynamic shared-memory base."""
        self.names_smem_base = True
        return "smem_base"

    def place(self, var, nbytes: int) -> None:
        """Record that *var*'s first element sits on a boundary of *nbytes*; 0 says unknown."""
        self.alignments[id(var)] = nbytes

    def placement(self, var) -> int:
        """The boundary *var*'s first element is known to sit on, in bytes; 0 when unknown."""
        return self.alignments.get(id(var), 0)

    def trace(self, var, origin: Origin | None) -> None:
        """Record where *var* starts in a kernel parameter; None says it reads none."""
        if origin is not None:
            self.origins[id(var)] = origin

    def origin(self, var) -> Origin | None:
        """Where *var* starts in a kernel parameter; None when it reads none it can name."""
        return self.origins.get(id(var))

    def start_launch_checks(self, kernel: str, loops: Mapping[int, tuple[int, int]]) -> None:
        """Begin the launch checks of *kernel*, keeping none from the kernel written before it.

        *loops* holds each loop index of the kernel as a constant plus a multiple of a step.
        """
        self.launch_kernel = kernel
        self.loop_terms = loops
        self.kernel_blocks = len(self.entered)
        self.may_leave = False
        self.launch_operands = {}
        self.launch_checks = []

    def indent(self, always: bool = False) -> None:
        """Open a block, which *always* says every launch reaching its head enters.

        A block is one a launch may skip unless its writer says otherwise, so a
        guard whose writer says nothing costs a copy its launch check, never a
        launch the copy would not have faulted on. Only a block opened here is
        seen: a writer MUST open the body of each condition or loop it writes
        here, and say each statement that can leave the kernel by ``leaves``.
        """
        super().indent(always)
        self.entered.append(always)

    def dedent(self) -> None:
        super().dedent()
        self.entered.pop()

    def leaves(self) -> None:
        self.may_leave = True

    def runs_every_launch(self) -> bool:
        """Whether the line being written runs on every launch of the kernel.

        It does when every launch enters each block of the kernel around the
        line and nothing written before the line can leave the kernel.
        """
        return not self.may_leave and all(self.entered[self.kernel_blocks :])

    def operand_types(self, pair: tuple[str, str]) -> str:
        """The name of the source and destination types *pair*, declared ahead of the kernel.

        ``<name>_src`` and ``<name>_dst`` are the two types; one pair is declared once.
        """
        if pair not in self.launch_operands:
            self.launch_operands[pair] = f"{self.launch_kernel}_copy_{len(self.launch_operands)}"
        return self.launch_operands[pair]

    def check_at_launch(self, check: str) -> None:
        """Have the launcher test *check* before it launches, once however often it is asked."""
        if check not in self.launch_checks:
            self.launch_checks.append(check)

    def write_over(self, var, sources: tuple) -> None:
        """Record what *var* was written over, so a view over it is checked where it starts.

        A view or a pointer gives each window of registers it may start at, a tuple each
        tuple of elements it may hold.
        """
        self.sources[id(var)] = sources

    def written_over(self, var) -> tuple:
        """What *var* was written over; empty when it was written over no other value."""
        return self.sources.get(id(var), ())

    def bind_extents(self, params: Iterable[codegen.TensorSignature]) -> None:
        """Say where the kernel reads the extent of every dimension its types leave open.

        The type is the only record of an open dimension, so the extent beside
        the pointer is where a body reads it; the first parameter naming a
        dimension is the one it is read from.
        """
        for signature in params:
            for axis, dim in enumerate(signature.type.shape):
                if isinstance(dim, expr.DimVar):
                    self.dynamic_extents.setdefault(dim.name, self.local_extent(signature, axis))

    def require_grid_barrier_state(self) -> None:
        """Say the module must declare the state a grid barrier waits on."""
        self.needs_grid_barrier_state = True

    @contextmanager
    def nested_mesh_aliases(self):
        """Mesh aliases bound inside the ``with`` end with it."""
        outer = self.mesh_aliases
        self.mesh_aliases = dict(outer)
        try:
            yield
        finally:
            self.mesh_aliases = outer

    def alias_mesh(self, mesh, alias: str, mesh_type: str) -> None:
        """Name *mesh* by *alias*, an alias of its C++ type, for the scope being written."""
        self.mesh_aliases[id(mesh)] = (alias, mesh_type)

    def reset_barrier_ids(self) -> None:
        """Reset the named-barrier id counter at the start of a kernel body."""
        self.next_barrier_id = 1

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
        bid = self.next_barrier_id
        if bid > 15:
            raise ValueError(
                "T.sync: too many distinct named barriers in one kernel "
                "(hardware supports ids 1..15 for sub-CTA sync)"
            )
        self.next_barrier_id = bid + 1
        return bid

    def dtype_to_cpp(self, dtype_name: str) -> str:
        t = CUDA_CPP.get(dtype_name)
        if t is None:
            raise ValueError(f"unsupported dtype for CUDA codegen: {dtype_name!r}")
        return t


__all__ = [
    "ALLOCATION_BYTES",
    "Context",
    "Origin",
    "float_literal",
    "materialised_layout",
    "scalar_read",
    "topology_enumerator",
]
