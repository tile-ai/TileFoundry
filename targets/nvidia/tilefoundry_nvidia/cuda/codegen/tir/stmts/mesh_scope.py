"""CUDA MeshScope lowering and its layout helpers."""

from __future__ import annotations

from tilefoundry import codegen, target
from tilefoundry.ir import core, tir, types, utils
from tilefoundry_nvidia.cuda import target as cuda_target
from tilefoundry_nvidia.cuda.codegen import context
from tilefoundry_nvidia.cuda.codegen.tir import cute_layout


def resolved(topology: types.Topology | str) -> types.Topology:
    """*topology* as a ``Topology``, never a bare topology name."""
    if isinstance(topology, str):
        raise RuntimeError(
            f"CUDA mesh emission: mesh topology {topology!r} is still a bare name; "
            f"lowering resolves each topology to a Topology stating its extent"
        )
    return topology


def program_topologies(mesh: types.Mesh) -> tuple[types.Topology, ...]:
    return tuple(resolved(t) for t in mesh.topologies)


def validate_topology(mesh: types.Mesh, tgt) -> None:
    """Validate that the target supports every program topology.

    Each program topology a mesh binds must be one this target
    supports; finer groupings (e.g. warp) belong in the mesh layout, not as a
    program topology. Defense-in-depth alongside the declared-topology
    check at lowering entry.
    """
    validate_cuda_topology_levels(tgt, (resolved(t).name for t in mesh.topologies))


def raw_groups(mesh: types.Mesh) -> tuple[tuple, tuple]:
    """Each topology's mesh axes as flat (shape, strides), strides in the index over all topologies.

    A topology stating no mesh axes reads as one mode of one.
    """
    stated = types.plain_layout(mesh.layout)
    shapes, strides = [], []
    for index in range(len(stated.shape)):
        group = types.get(stated, index)
        shape, steps = types.flatten_to_tuple(group.shape), types.flatten_to_tuple(group.strides)
        if not shape:
            shape, steps = (1,), (0,)
        shapes.append(shape)
        strides.append(steps)
    return tuple(shapes), tuple(strides)


def grouped_layout(mesh: types.Mesh) -> str:
    """One nest per topology, strides in the index over all topologies."""
    return cute_layout.render_layout_type(*raw_groups(mesh))


def first_unit(mesh: types.Mesh) -> int:
    """The index over all topologies of the first unit of *mesh*, ``layout(0)``.

    Every emission of a mesh starts it here and steps by its box alone. The runtime reads
    each topology's id apart, counted up from this unit's. Three kinds of mesh it reads at
    another unit than ``layout(c)`` are refused by name: an axis that steps back, an inner
    transform that moves a unit off that step, and a topology whose ids run outside its
    units, as any step over a topology of one unit does. A slice needs its box as a strided
    Layout, and one run of threads as ``T.sync`` reads it. Interleaved strides are not checked.
    """
    stated = mesh.layout
    if isinstance(stated, types.ComposedLayout) and not isinstance(stated.outer, types.Layout):
        raise NotImplementedError(
            "CUDA mesh emission: a sliced mesh needs its box of units "
            "as a strided Layout; this states an identity box, with no sub-box"
        )
    box = types.plain_layout(stated)
    for extent, stride in zip(
        types.flatten_to_tuple(box.shape), types.flatten_to_tuple(box.strides), strict=True
    ):
        if extent != 1 and isinstance(stride, int) and stride < 0:
            raise NotImplementedError(
                f"CUDA mesh emission: a mesh axis steps back by {-stride}; the runtime "
                "counts each topology's id up from the first unit and reads none below it"
            )
    base = 0
    if isinstance(stated, types.ComposedLayout):
        tir.sync.sync_scope(mesh)
        base = int(stated(0))
        for coord in range(types.size(box) if stated.inner is not None else 0):
            if stated(coord) != base + box(coord):
                raise NotImplementedError(
                    f"CUDA mesh emission: the inner transform takes unit {coord} of this mesh "
                    f"to {stated(coord)}; the mesh emitted steps from its first unit {base} by "
                    f"its box alone, which reads {base + box(coord)}"
                )
    topologies = program_topologies(mesh)
    units = types.compact_row_major(types.topology_sizes(topologies))
    modes = (box,) if len(topologies) == 1 else tuple(types.get(box, t) for t in range(len(units)))
    for topology, first, unit, mode in zip(
        topologies, utils.first_unit_ids(mesh), units, modes, strict=True
    ):
        count = types.size(mode)
        reach = mode(count - 1) if isinstance(count, int) else None
        if all(isinstance(value, int) for value in (topology.size, first, reach, unit)):
            last = first + (reach // unit if unit else min(reach, 1))
            if first < 0 or last >= topology.size:
                raise NotImplementedError(
                    f"CUDA mesh emission: the {topology.name} ids of this mesh run from "
                    f"{first} to {last}, outside its units 0 to {topology.size - 1}; the "
                    "runtime reads each topology's id apart and carries none into the next"
                )
    return base


def mesh_type(mesh: types.Mesh) -> str:
    """The C++ ``tilefoundry::Mesh`` type for *mesh*, offset included."""
    topos = program_topologies(mesh)
    base = first_unit(mesh)
    if len(topos) == 1:
        flat = types.flatten(types.plain_layout(mesh.layout))
        shape, strides = flat.shape or (1,), flat.strides or (0,)
        layout = cute_layout.render_layout_type(shape, strides)
    else:
        layout = grouped_layout(mesh)
    if base:
        layout = f"cute::ComposedLayout<cute::identity, cute::Int<{base}>, {layout}>"
    return f"tilefoundry::Mesh<{layout}, {', '.join(context.topology_enumerator(t.name) for t in topos)}>"


def is_dynamic_mesh(mesh: types.Mesh) -> bool:
    """A launch-provided (dynamic) CTA mesh.

    A launch-provided (dynamic) CTA mesh: its topology size or a mesh axis
    extent is ``None`` and only known at launch time.
    """
    if any(t.size is None for t in program_topologies(mesh)):
        return True
    return any(s is None for s in mesh.shape)


def holds_first_unit(mesh: types.Mesh) -> bool:
    """Whether the slice *mesh* holds unit 0 of its topologies, which every launch runs.

    A slice holds the unit its base names, so it holds unit 0 -- CTA 0, or
    thread 0 of each CTA -- when the base is 0. A launcher is handed its grid
    and block and holds neither against the mesh, so no unit past 0 is known
    to be launched.
    """
    return not is_dynamic_mesh(mesh) and first_unit(mesh) == 0


def validate_cuda_topology_levels(tgt: target.Target, names) -> None:
    """Validate names at the CUDA lowering boundary.

    See docs/spec/target.md § Topology levels.
    """
    supported = tuple(
        topology.name for topology in tgt.get_facts(target.TopologyFacts).topologies
    )
    for name in names:
        if name not in supported:
            raise ValueError(
                f"cuda target supports {{{', '.join(supported)}}} "
                f"topologies; got {name!r}"
            )


@codegen.register(cuda_target.Target, codegen.Role.EMIT, core.MeshScope)
def emit_mesh_scope(node: core.MeshScope, emitter) -> None:
    ctx = emitter.context
    if ctx.target is None:
        raise RuntimeError("CUDA MeshScope emission requires its Target")
    validate_topology(node.mesh, ctx.target)
    name = ctx.name_for(node.binding)
    ctx.emit(f"// mesh scope: {program_topologies(node.mesh)[0].name}")

    is_slice = isinstance(node.mesh.layout, types.ComposedLayout)
    ctx.emit("{")
    ctx.indent(always=True)
    with ctx.nested_mesh_aliases():
        if not is_dynamic_mesh(node.mesh):
            alias = f"{name}_mesh_t"
            mesh_type_str = mesh_type(node.mesh)
            ctx.alias_mesh(node.mesh, alias, mesh_type_str)
            ctx.emit(f"using {alias} = {mesh_type_str};")
            ctx.emit(f"constexpr {alias} {name}_mesh{{}};")
        if is_slice:
            ctx.emit(f"if (tilefoundry::contains({name}_mesh, tilefoundry::unit_ids())) {{")
            ctx.indent(always=holds_first_unit(node.mesh))
        emitter.visit(node.body)
        if is_slice:
            ctx.dedent()
            ctx.emit("}")
    ctx.dedent()
    ctx.emit("}")


__all__ = [
    "emit_mesh_scope",
    "first_unit",
    "mesh_type",
    "program_topologies",
    "raw_groups",
    "validate_cuda_topology_levels",
]
