"""Which threads and CTAs execute each action, and whether they do all of its work.

A region whose mesh replaces the whole scope renames the units; only a slice
keeps a unit out, through codegen's ``contains``. The units that reach a scope
are those every slice around it holds, from the launch or from each call site.
An action's executing units reach where lowering emits it and are held by every
slice lowering opens for it. The ``sync`` family refuses an action whose
executing units leave part of its work undone. See
[analysis §1](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/analysis.md#1-sync).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from operator import mul

from tilefoundry import analysis
from tilefoundry.ir import core, expr, tir, types, utils

from .ctas import topology_numbering
from .emission import required_execution_mesh

EVERY = None
"""Every unit of the topology, which no slice keeps out."""

UNIT_LIMIT = 1 << 20


class UnprovenError(Exception):
    """The units a check needs cannot be stated statically."""


def sliced(mesh: types.Mesh | None, topology: str) -> bool:
    """Whether *mesh* is a slice naming *topology*, the only kind of mesh lowering guards."""
    return (
        mesh is not None
        and isinstance(mesh.layout, types.ComposedLayout)
        and topology in utils.topology_names(mesh)
    )


def numbering(mesh: types.Mesh, topology: str):
    """The first unit id and the extent and stride of each mesh axis of *topology* in *mesh*.

    Raises ``UnprovenError`` when they are not static, when a mesh axis does not read
    one mode of the topology's unit layout, or when one of several units has a
    stride that is not positive.
    """
    found = topology_numbering(mesh, topology)
    axes = sum(1 for name, _ in utils.axis_keys(mesh) if name == topology)
    if found is None or len(found[1]) != axes:
        raise UnprovenError(f"the {topology}s of mesh {mesh} are not static")
    if any(extent > 1 and stride <= 0 for extent, stride in zip(found[1], found[2], strict=True)):
        raise UnprovenError(f"mesh {mesh} has a {topology} stride that is not positive")
    return found


def coordinates(numbered, unit: int) -> tuple:
    """The coordinates *unit* reads on the mesh axes ``numbering`` gave *numbered* for.

    Each is ``((unit - first_unit_id) // stride) % extent``, as the runtime's
    ``mesh_coords`` reads it.
    """
    first_unit_id, extents, strides = numbered
    return tuple(
        0 if extent == 1 else (unit - first_unit_id) // stride % extent
        for extent, stride in zip(extents, strides, strict=True)
    )


def consecutive(extents, strides) -> bool:
    """Whether mesh axes of these extents and strides number one run of consecutive units.

    They do when, taken by stride, each stride is the product of the extents before it.
    """
    step = 1
    axes = sorted((stride, extent) for extent, stride in zip(extents, strides, strict=True) if extent > 1)
    for stride, extent in axes:
        if stride != step:
            return False
        step *= extent
    return True


def held(mesh: types.Mesh, topology: str):
    """The units of *topology* that *mesh* holds, those codegen's ``contains`` admits.

    A run of consecutive units is a ``range``, never listed. ``contains`` keeps
    a unit whose coordinates map back to its id, so a layout that is not compact
    holds only part of its image, listed as a frozenset.
    """
    numbered = numbering(mesh, topology)
    first_unit_id, extents, strides = numbered
    if consecutive(extents, strides):
        return range(first_unit_id, first_unit_id + prod(extents))
    span = 1 + sum((extent - 1) * stride for extent, stride in zip(extents, strides, strict=True))
    if span > UNIT_LIMIT:
        raise UnprovenError(f"mesh {mesh} spans too many {topology}s to list")
    return frozenset(
        unit
        for unit in range(first_unit_id, first_unit_id + span)
        if first_unit_id + sum(map(mul, coordinates(numbered, unit), strides)) == unit
    )


def meet(units, others):
    """The units both *units* and *others* hold; ``EVERY`` holds all, two ranges meet in one."""
    if units is EVERY or others is EVERY:
        return others if units is EVERY else units
    if isinstance(units, range) and isinstance(others, range):
        start = max(units.start, others.start)
        return range(start, max(start, min(units.stop, others.stop)))
    fewer, more = sorted((units, others), key=len)
    return frozenset(unit for unit in fewer if unit in more)


def within(guards, topology: str, outer=EVERY):
    """The units of *outer* that every mesh of *guards* holds; ``EVERY`` when none guards."""
    units = outer
    for mesh in guards:
        if sliced(mesh, topology):
            units = meet(units, held(mesh, topology))
    return units


def reads(mesh: types.Mesh, topology: str, units) -> set:
    """The coordinates the *units* that read *mesh* read on its axes of *topology*.

    A slice is read only by the units it holds; any other mesh repeats over the
    topology, every unit reading its ``coordinates``.
    """
    numbered = numbering(mesh, topology)
    if sliced(mesh, topology):
        units = meet(held(mesh, topology), units)
    if len(units) > UNIT_LIMIT:
        raise UnprovenError(f"too many {topology}s read mesh {mesh} to list")
    return {coordinates(numbered, unit) for unit in units}


@dataclass(frozen=True)
class Need:
    """Work that some executing unit must do: each coordinate of *mesh* on mesh axes *axes*.

    *axes* are ordinals among *mesh*'s mesh axes of the topology; with none, any one
    unit that reads *mesh* does it. *what* names the work in a refusal.
    """

    mesh: types.Mesh | None
    axes: tuple[int, ...]
    what: str


def missing(need: Need, topology: str, units) -> int:
    """How many of *need*'s shares *units* leave undone; 0 when they do them all.

    A slice is read by the units it holds, any other mesh by every unit, so one share
    is done when some unit reads the mesh. On a mesh of consecutive units, each unit
    of a slice reads its own coordinates, and a run of units reads as many coordinates
    of a mesh that repeats as it has units, up to the mesh's size: these needs count
    units without listing them. Any other need lists the coordinates read.
    """
    if need.mesh is None or topology not in utils.topology_names(need.mesh):
        return 0 if units is EVERY or units else 1
    _, extents, strides = numbering(need.mesh, topology)
    wanted = prod(extents[axis] for axis in need.axes)
    if units is EVERY:
        return 0
    is_slice = sliced(need.mesh, topology)
    acting = meet(held(need.mesh, topology), units) if is_slice else units
    if wanted == 1:
        return 0 if acting else 1
    if consecutive(extents, strides) and (is_slice or isinstance(units, range)):
        size = prod(extents)
        if len(acting) >= size:
            return 0
        if all(extent == 1 or axis in need.axes for axis, extent in enumerate(extents)):
            return wanted - len(acting)
    done = {tuple(coords[axis] for axis in need.axes) for coords in reads(need.mesh, topology, units)}
    return wanted - len(done)


def operand_needs(type_list, topology: str, owners) -> list[Need]:
    """The shares of each operand some executing unit must handle, by its value states.

    Split and Partial mesh axes hold different coordinates or contributions, and a
    Varying one each unit holding its own copy may hold different values: every
    coordinate of those needs a unit. A Broadcast mesh axis holds the same value
    everywhere, so any one unit does. See
    [shard §6.1](docs/spec/shard.md#61-shard-attr-semantics).
    """
    needs = []
    for index, type_ in enumerate(type_list):
        if not isinstance(type_, types.TensorType):
            continue
        shard = types.shard_layout_of(type_.layout)
        if shard is None or topology not in utils.topology_names(shard.mesh):
            needs.append(Need(None, (), f"operand {index}"))
            continue
        states = utils.attrs_by_axis(type_, shard.mesh, owners)
        axes = tuple(
            ordinal
            for (name, ordinal), attr in states.items()
            if name == topology and isinstance(attr, (types.Split, types.Partial, types.Varying))
        )
        unknown = [
            attr
            for (name, _), attr in states.items()
            if name == topology
            and not isinstance(attr, (types.Split, types.Partial, types.Varying, types.Broadcast))
        ]
        if unknown:
            raise UnprovenError(f"operand {index} has a {topology} state {unknown[0]} with no rule")
        needs.append(Need(shard.mesh, axes, f"operand {index}"))
    return needs


def call_chains(context: analysis.AnalyzeContext, function: core.Function) -> list[tuple]:
    """The meshes around each path of calls from the entry to *function*, with its call names.

    The entry is reached once with no meshes around it. A callee lowers once for
    every call site, so each path counts separately, but only the units that reach
    a function decide what its actions do: of the paths that reach one with the
    same units, the first in call order is followed and the rest add nothing.
    """
    entry = context.entry
    if entry is None or function is entry:
        return [((), ())]
    root = context.definitions.get(id(entry))
    if root is None:
        raise UnprovenError(f"the call sites of {function.name!r} are not known")
    found, seen = [], set()
    pending = [calls_in(root, entry, (), ())]
    while pending:
        step = next(pending[-1], None)
        if step is None:
            pending.pop()
            continue
        callee, here, path = step
        reached = (id(callee.owner), *(within(here, topology) for topology in ("cta", "thread")))
        if reached in seen:
            continue
        seen.add(reached)
        if callee.owner is function:
            found.append((here, path))
        else:
            pending.append(calls_in(callee, callee.owner, here, path))
    return found


def calls_in(definition, owner, around, path):
    """Each call in *owner*'s body: its callee, the meshes around it, and its call names."""
    locations = definition.snapshot.definition.locations
    for node in core.collect_exprs(owner.body):
        if not isinstance(node, expr.Call):
            continue
        scope = locations.get(id(node))
        callee = None if scope is None else scope.attachment(node)
        if callee is not None:
            yield callee, around + regions_around(scope), (*path, getattr(callee.owner, "name", "?"))


def regions_around(scope) -> tuple:
    """The meshes of the regions around *scope*, innermost first, itself included."""
    return tuple(
        node.owner.mesh for node in scope.ancestors() if isinstance(node.owner, core.MeshRegion)
    )


def template_around(planner, action) -> tuple:
    """The meshes of the regions a copy issued ahead takes along from the loop body.

    Lowering replays the copy's whole ``MeshRegion`` of the loop body, and every
    region inside it, wherever the planner places the copy.
    """
    if not (action.tag == "ahead" or (isinstance(action.tag, tuple) and action.tag[0] == "prologue")):
        return ()
    found = []
    for node in planner.locations[id(action.owner)].ancestors():
        if isinstance(node.owner, core.LoopRegion):
            break
        if isinstance(node.owner, core.MeshRegion):
            found.append(node.owner.mesh)
    return tuple(found)


def executing(planner, action, topology: str, chain=()):
    """The units of *topology* that execute *action*, with *chain*'s meshes around its Function."""
    around = (*chain, *regions_around(planner.placed[action.position]))
    return within((*around, *template_around(planner, action), *action.layers), topology)


def reaching(scope, topology: str, chain=()):
    """The units of *topology* that reach *scope*."""
    return within((*chain, *regions_around(scope)), topology)


def action_needs(planner, action, topology: str) -> list[Need]:
    """The work *action* does that its executing units must cover; none for a retained call."""
    if not action.types:
        return []
    needs = operand_needs(action.types, topology, planner.context.target.storage_owners)
    if action.op is not None and required_execution_mesh(action.op) is not None and action.layers:
        mesh = action.layers[-1]
        if topology in utils.topology_names(mesh):
            axes = tuple(range(sum(1 for name, _ in utils.axis_keys(mesh) if name == topology)))
            needs.append(Need(mesh, axes, "its execution mesh"))
    return needs


def warp_of(thread: int) -> int:
    """The warp *thread* is in."""
    return thread // tir.sync.WARP_SIZE


def participants(mesh: types.Mesh | None, everyone: frozenset, reached: frozenset) -> tuple[frozenset, ...]:
    """The groups of threads that one barrier over *mesh* orders, when *reached* reach it.

    *everyone* are the threads of the CTA. ``__syncthreads`` counts all of them, so
    it orders only when all reach it. ``bar.sync`` counts the threads of its mesh,
    which must all reach it. ``__syncwarp`` is a separate barrier in each warp that
    reaches it, over its mask, so the reaching lanes of every such warp must be
    exactly the mask's. A barrier is valid where it orders the threads at both
    ends of the dependency it is placed for.
    """
    try:
        kind = None if mesh is None else tir.sync.classify(mesh)
        units = None if kind is None else frozenset(held(mesh, "thread"))
    except (expr.VerifyError, UnprovenError):
        return ()
    if kind is tir.sync.SyncBarrier.SYNCTHREADS:
        return (reached,) if reached == everyone else ()
    if kind is tir.sync.SyncBarrier.BAR_SYNC:
        return (units,) if units <= reached else ()
    if kind is tir.sync.SyncBarrier.SYNCWARP:
        lanes = {thread % tir.sync.WARP_SIZE for thread in units}
        warps = sorted({warp_of(thread) for thread in reached})
        groups = tuple(frozenset(thread for thread in reached if warp_of(thread) == warp) for warp in warps)
        whole = all({thread % tir.sync.WARP_SIZE for thread in group} == lanes for group in groups)
        return groups if whole else ()
    return ()


def orders(groups: tuple[frozenset, ...], threads: frozenset) -> bool:
    """Whether one of a barrier's *groups* holds all *threads*, so it orders them."""
    return any(threads <= group for group in groups)


def aligned(threads: frozenset, size: int) -> bool:
    """Whether *threads* are whole groups of *size*, each starting at a multiple of it."""
    return bool(threads) and all(
        frozenset(range(thread - thread % size, thread - thread % size + size)) <= threads for thread in threads
    )


def refuse_unreached(planner) -> None:
    """Refuse the planner's Function when an action's executing units leave part of its work undone.

    For each topology the launch names, each action and each path of calls to
    the Function, the units that execute the action must read every coordinate
    of its work (``action_needs``). Units that cannot be stated statically are
    refused as unproven.
    """
    named = {topology.name for topology in planner.context.topologies or ()}
    for topology in ("cta", "thread"):
        if topology not in named:
            continue
        for action in planner.actions.values():
            for chain, path in planner.routes():
                through = f" through {' -> '.join(path)}" if path else ""
                try:
                    units = executing(planner, action, topology, chain)
                    for need in action_needs(planner, action, topology):
                        left = missing(need, topology, units)
                        if left:
                            raise analysis.Error(
                                f"sync: {action.name} leaves {left} share(s) of {need.what} to no "
                                f"{topology}: the {topology}s that execute it{through} do not reach them"
                            )
                except UnprovenError as error:
                    raise analysis.Error(
                        f"sync: cannot prove that the {topology}s that execute {action.name}{through} "
                        f"do all of its work: {error}"
                    ) from None


__all__ = [
    "EVERY",
    "Need",
    "UnprovenError",
    "action_needs",
    "aligned",
    "call_chains",
    "calls_in",
    "consecutive",
    "coordinates",
    "executing",
    "held",
    "meet",
    "missing",
    "operand_needs",
    "orders",
    "participants",
    "reaching",
    "reads",
    "refuse_unreached",
    "regions_around",
    "sliced",
    "template_around",
    "within",
]
