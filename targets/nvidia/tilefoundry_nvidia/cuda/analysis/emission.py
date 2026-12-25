"""What CUDA lowering emits for a Call, which the ``sync`` family reads too.

The operands an instruction reads and fills, the mesh it is issued on, and the
copies lowering adds where memory accepted no alias. See
[analysis §1](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/analysis.md#1-sync).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tilefoundry import analysis
from tilefoundry.ir import core, expr, hir, types, utils
from tilefoundry_nvidia.cuda.ir.tir import memory

type AliasesOf = Callable[[core.SSAValue], Sequence[analysis.BufferAlias]]


def operand_roles(
    call: expr.Call, params: Sequence[expr.ParamDef]
) -> tuple[tuple[expr.ParamDef, ...], tuple[expr.ParamDef, ...]]:
    """The parameters *call*'s arguments supply, in order, and those its result fills.

    A scheduled call supplies every parameter and fills only its tied result
    parameter; other state writes remain operands. An automatically selected
    call supplies the parameters it reads.
    """
    reads = tuple(param for param in params if param.effect & expr.MemoryEffect.READ)
    writes = tuple(param for param in params if param.effect & expr.MemoryEffect.WRITE)
    if isinstance(call.target, hir.schedule.ScheduleOp):
        return tuple(params), (result_param(params),)
    return reads, tuple(param for param in writes if not param.effect & expr.MemoryEffect.READ)


def result_param(params: Sequence[expr.ParamDef]) -> expr.ParamDef:
    """The first WRITE parameter, tied to the scheduled call's result storage."""
    return next(param for param in params if param.effect & expr.MemoryEffect.WRITE)


def required_execution_mesh(op: expr.Op):
    """The execution mesh *op* declares, or None when lowering issues it once.

    With a declared mesh, lowering issues *op* once at every serial tile
    ``IssuePlan.points`` enumerates; a point is that tile's operand windows, not
    a unit of the execution mesh. Without one, once in its owner region.
    """
    declaration = getattr(op, "atom", op)
    if isinstance(declaration, type):
        return declaration.execution_mesh
    return getattr(declaration, "required_execution_mesh", None)


def execution_mesh_of(
    op: expr.Op, owner: types.Mesh | None, mesh_scope: types.Mesh | None
) -> types.Mesh | None:
    """The mesh lowering issues *op* on, None for the enclosing mesh scope.

    An instruction without an execution mesh is issued on its owner; one with
    an execution mesh on ``issue_mesh`` of the owner, or of *mesh_scope* when
    nothing owns it.
    """
    required = required_execution_mesh(op)
    if required is None:
        return owner
    return issue_mesh(owner or mesh_scope, required)


def issue_mesh(mesh: types.Mesh, required: types.Mesh) -> types.Mesh:
    """The units of *mesh* that issue an instruction whose execution mesh is *required*.

    ``find_execution_mesh`` gives the lanes of the first group of *mesh*'s units,
    a slice at its first unit. When *mesh* holds several groups, every group
    issues on its own lanes: the instruction is issued on all the units of that
    topology in *mesh*.
    """
    lanes, _ = utils.find_execution_mesh(mesh, required)
    units = utils.topology_mesh(mesh, types.topology_name(lanes.topologies[0]))
    return units if types.size(units.layout) > types.size(lanes.layout) else lanes


def over_groups(layout, mesh: types.Mesh):
    """*layout*, held on the lanes of the first group of *mesh*, as each group holds its own.

    Those lanes are the last mesh axes of *mesh*, from its first unit, and the
    mesh axes before them number the groups. A layout Split or Partial over the
    lanes is Varying along them: each group holds its own. One every lane holds
    whole is Broadcast along them, as on the lanes' mesh repeated over the groups,
    where a group's own part is in its address. Any other layout is returned as it is.
    """
    if not isinstance(layout, types.ShardLayout) or layout.mesh.topologies != mesh.topologies:
        return layout
    lanes = types.flatten(types.plain_layout(layout.mesh.layout))
    units = types.flatten(types.plain_layout(mesh.layout))
    groups = len(units.shape) - len(lanes.shape)
    if (
        groups <= 0
        or (units.shape[groups:], units.strides[groups:]) != (lanes.shape, lanes.strides)
        or utils.first_unit_ids(layout.mesh) != utils.first_unit_ids(mesh)
    ):
        return layout
    split = any(isinstance(attr, (types.Split, types.Partial)) for attr in layout.attrs)
    group = types.Varying() if split else types.Broadcast()
    return types.ShardLayout(layout.layout, (group,) * groups + tuple(layout.attrs), mesh)


def tied(aliases: Sequence[analysis.BufferAlias], kind: analysis.AliasKind, target: core.SSAValue) -> bool:
    return any(alias.kind is kind and alias.target == target for alias in aliases)


def copies_carry_entry(loop: core.LoopRegion, slot: int, aliases_of: AliasesOf) -> bool:
    """Whether a carried slot's initial value is copied into separate phi storage."""
    return not tied(
        aliases_of(core.SSAValue(loop.params[slot])), analysis.AliasKind.CARRY_INIT, core.SSAValue(loop.args[slot])
    )


def copies_carry_backedge(loop: core.LoopRegion, slot: int, aliases_of: AliasesOf) -> bool:
    """Whether a carried slot's yielded value is copied into its phi storage."""
    return not tied(
        aliases_of(core.SSAValue(loop.yield_values[slot])),
        analysis.AliasKind.CARRY_YIELD,
        core.SSAValue(loop.params[slot]),
    )


def copies_insert_slice_base(call: expr.Call, aliases_of: AliasesOf) -> bool:
    """Whether an InsertSlice copies its destination into the result first."""
    return not tied(aliases_of(core.SSAValue(call)), analysis.AliasKind.INSERT_SLICE, core.SSAValue(call.args[0]))


def copies_insert_slice_update(call: expr.Call, aliases_of: AliasesOf) -> bool:
    """Whether an InsertSlice copies its update into the result window."""
    return not tied(aliases_of(core.SSAValue(call.args[1])), analysis.AliasKind.WINDOW, core.SSAValue(call))


def tensor_map_load(op: expr.Op, operand_types: Sequence[types.TensorType]) -> bool:
    """Whether *op*, issued with *operand_types*, loads a tensor-map box into shared memory.

    Lowering issues such a load on the mbarrier words the ``sync`` plan places.
    """
    return (
        isinstance(op, memory.CopyAsyncTensor)
        and operand_types[1].storage is expr.StorageKind.SMEM
    )


__all__ = [
    "AliasesOf",
    "copies_carry_backedge",
    "copies_carry_entry",
    "copies_insert_slice_base",
    "copies_insert_slice_update",
    "execution_mesh_of",
    "issue_mesh",
    "operand_roles",
    "over_groups",
    "required_execution_mesh",
    "result_param",
    "tensor_map_load",
]
