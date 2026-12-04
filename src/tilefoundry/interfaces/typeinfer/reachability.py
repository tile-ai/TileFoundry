"""Whether a scoped Op's inputs are laid out so the scope it runs in can reach them."""

from __future__ import annotations

from tilefoundry.ir import core, expr, types, utils

__all__ = ["check_boundary_ownership", "check_input_reachability"]


def check_input_reachability(op, operand_types, mesh, ctx=None):
    """Raise when a scoped Op's input is laid out more finely or more coarsely than *mesh*.

    A topology that holds only Broadcast or Varying limits no reader when *mesh*
    does not name it ([shard §6.1](docs/spec/shard.md#61-shard-attr-semantics):
    "An explicit execution mesh may omit outside topologies that contain neither
    Split nor Partial"). The physical projection says where the addresses are;
    which units hold a copy is wider: with *ctx*'s target, the innermost topology of
    *mesh* holds the value when the value is Varying there, each of its units keeps
    its own copy of the storage, and every executing unit is one that holds a copy.
    """
    owners = None if ctx is None or ctx.target is None else ctx.target.storage_owners
    if mesh is None:
        return
    scope = set(utils.topology_names(mesh))
    names = getattr(op, "scope_inputs", None)
    params = getattr(expr.schema_of(type(op)), "signature", ())
    inputs = tuple(p.name for p in params if p.kind == "input")
    for index, type_ in enumerate(operand_types):
        if names is not None and (index >= len(inputs) or inputs[index] not in names):
            continue
        layout = types.shard_layout_of(getattr(type_, "layout", None))
        if layout is None:
            continue
        inner = mesh.topologies[-1].name
        holds = any(
            owners is not None
            and attr == types.Varying()
            and topology == inner
            and owners.private(type_.storage, topology)
            for attr, (topology, _) in zip(layout.attrs, utils.axis_keys(layout.mesh))
        ) and utils.units_within(utils.topology_mesh(mesh, inner), utils.topology_mesh(layout.mesh, inner))
        layout = types.shard_layout_of(utils.physical_layout(layout))
        if layout is None:
            continue
        kept = tuple(
            name
            for name, attrs in utils.attrs_by_topology(layout.mesh, layout.attrs).items()
            if any(isinstance(attr, (types.Split, types.Partial)) for attr in attrs) or name in scope
        )
        if not kept:
            continue
        layout = utils.filter_topologies(layout, kept)
        projected = utils.filter_topologies(layout)
        held = utils.topology_names(projected.mesh)
        replicated = (
            all(isinstance(attr, types.Broadcast) for attr in layout.attrs)
            and set(held) <= set(utils.topology_names(mesh))
            and utils.within_mesh_scope(mesh, projected.mesh, held)
        )
        if not replicated and not utils.equals_mesh_scope(projected.mesh, mesh):
            raise ValueError(
                f"input {index} is laid out more finely than the scope it runs in; write it inside that scope, or reshard it back first"
            )
        if not holds and not utils.storage_reaches(type_.storage, projected.mesh, mesh):
            raise ValueError(
                f"input {index} is laid out more coarsely and kept in {type_.storage.name.lower()}, which does not reach the units this runs on; reshard it to smem or gmem first"
            )


def distributed_unit_ids(mesh: types.Mesh, topology: str) -> tuple[int, ...] | None:
    """Sorted static unit ids of *mesh* on *topology*, or ``None`` when symbolic/absent."""
    if topology not in utils.topology_names(mesh):
        return None
    try:
        run = utils.runs(mesh, (topology,)).get(topology)
        ids = None if run is None else utils.unit_ids(run)
    except (TypeError, ValueError):
        return None
    return None if ids is None else tuple(sorted(ids))


def is_distributed_collective(src_type: types.Type, dst_type: types.Type, topology: str) -> bool:
    """Whether a Reshard from *src_type* to *dst_type* communicates across *topology*."""
    if not isinstance(src_type, types.TensorType) or not isinstance(dst_type, types.TensorType):
        return False
    src_shard = types.shard_layout_of(src_type.layout)
    dst_shard = types.shard_layout_of(dst_type.layout)
    src_units = None if src_shard is None else distributed_unit_ids(src_shard.mesh, topology)
    dst_units = None if dst_shard is None else distributed_unit_ids(dst_shard.mesh, topology)
    if src_units is not None and dst_units is not None and src_units != dst_units:
        return True
    ref_mesh = None
    for shard in (dst_shard, src_shard):
        if shard is not None and topology in utils.topology_names(shard.mesh):
            ref_mesh = utils.topology_mesh(shard.mesh, topology)
            break
    if ref_mesh is None:
        return False
    src_states = utils.attrs_by_axis(src_type, ref_mesh)
    dst_states = utils.attrs_by_axis(dst_type, ref_mesh)
    src_logical = (
        types.split_target_axes(src_shard, src_type.shape)
        if src_shard is not None and topology in utils.topology_names(src_shard.mesh)
        else ()
    )
    dst_logical = (
        types.split_target_axes(dst_shard, dst_type.shape)
        if dst_shard is not None and topology in utils.topology_names(dst_shard.mesh)
        else ()
    )
    for ordinal, extent in enumerate(ref_mesh.shape):
        if extent == 1:
            continue
        old_attr = src_states[topology, ordinal]
        new_attr = dst_states[topology, ordinal]
        if isinstance(old_attr, types.Split) and ordinal < len(src_logical) and src_logical[ordinal] is not None:
            old_attr = types.Split(src_logical[ordinal])
        if isinstance(new_attr, types.Split) and ordinal < len(dst_logical) and dst_logical[ordinal] is not None:
            new_attr = types.Split(dst_logical[ordinal])
        if old_attr == new_attr:
            continue
        if isinstance(old_attr, types.Broadcast) and isinstance(new_attr, (types.Split, types.Varying)):
            continue
        return True
    return False


def check_boundary_ownership(
    function: core.Function,
    operand_types: tuple[types.Type, ...],
    result_type: types.Type,
    mesh: types.Mesh | None,
    ctx=None,
    *,
    module_name: str | None = None,
) -> None:
    """Enforce distributed rank ownership and forbid hidden collectives on pass boundaries."""
    label = f"{module_name}.{function.name}" if module_name else function.name
    owners = None if ctx is None or ctx.target is None else ctx.target.storage_owners
    dist_topo = (
        owners.owner.get(expr.StorageKind.GMEM, "gpu")
        if owners is not None and owners.order
        else "gpu"
    )
    input_leaves = tuple(
        leaf
        for item in operand_types
        for leaf in utils.leaves_of(item)
        if isinstance(leaf, types.TensorType)
    )
    output_leaves = tuple(
        leaf for leaf in utils.leaves_of(result_type) if isinstance(leaf, types.TensorType)
    )

    if mesh is not None:
        scope = set(utils.topology_names(mesh))
        for index, out_leaf in enumerate(output_leaves):
            shard = types.shard_layout_of(out_leaf.layout)
            if shard is None:
                continue
            physical = types.shard_layout_of(utils.physical_layout(shard))
            if physical is None:
                continue
            kept = tuple(
                name
                for name, attrs in utils.attrs_by_topology(physical.mesh, physical.attrs).items()
                if any(isinstance(attr, (types.Split, types.Partial)) for attr in attrs)
                or name in scope
            )
            if not kept:
                continue
            filtered = utils.filter_topologies(physical, kept)
            projected = utils.filter_topologies(filtered)
            held = utils.topology_names(projected.mesh)
            replicated = (
                all(isinstance(attr, types.Broadcast) for attr in filtered.attrs)
                and set(held) <= scope
                and utils.within_mesh_scope(mesh, projected.mesh, held)
            )
            if not replicated and not utils.equals_mesh_scope(projected.mesh, mesh):
                raise ValueError(
                    f"boundary function {label!r} output {index} is laid out outside the scope it runs in; "
                    "author an explicit Reshard outside the pass boundary"
                )

    exec_sets: list[tuple[int, ...]] = []
    bcast_in_sets: list[tuple[int, ...]] = []
    out_sets: list[tuple[int, ...]] = []
    if mesh is not None:
        scope_units = distributed_unit_ids(mesh, dist_topo)
        if scope_units is not None:
            exec_sets.append(scope_units)
    for in_leaf in input_leaves:
        shard = types.shard_layout_of(in_leaf.layout)
        if shard is None:
            continue
        units = distributed_unit_ids(shard.mesh, dist_topo)
        if units is None:
            continue
        topo_attrs = utils.attrs_by_topology(shard.mesh, shard.attrs).get(dist_topo, ())
        if all(isinstance(attr, types.Broadcast) for attr in topo_attrs):
            bcast_in_sets.append(units)
        else:
            exec_sets.append(units)
    for out_leaf in output_leaves:
        shard = types.shard_layout_of(out_leaf.layout)
        if shard is None:
            continue
        units = distributed_unit_ids(shard.mesh, dist_topo)
        if units is not None:
            out_sets.append(units)
            exec_sets.append(units)

    if len(set(exec_sets)) > 1:
        raise ValueError(
            f"boundary function {label!r} crosses disjoint or mismatched {dist_topo!r} unit sets "
            "without an explicit Reshard"
        )
    if exec_sets:
        target_units = set(exec_sets[0])
        for in_units in bcast_in_sets:
            if not target_units <= set(in_units):
                raise ValueError(
                    f"boundary function {label!r} Broadcast input does not cover executing {dist_topo!r} units"
                )
        for out_units in out_sets:
            if set(out_units) != target_units:
                raise ValueError(
                    f"boundary function {label!r} output {dist_topo!r} units do not match executing units"
                )

    ref_mesh = None
    for leaf in (*output_leaves, *input_leaves):
        shard = types.shard_layout_of(leaf.layout)
        if shard is not None and dist_topo in utils.topology_names(shard.mesh):
            candidate = utils.topology_mesh(shard.mesh, dist_topo)
            if ref_mesh is None or len(candidate.shape) > len(ref_mesh.shape):
                ref_mesh = candidate
    if function.body is None and ref_mesh is not None and input_leaves and output_leaves:
        for ordinal, extent in enumerate(ref_mesh.shape):
            if extent == 1:
                continue
            in_attrs = tuple(
                utils.attrs_by_axis(in_leaf, ref_mesh)[dist_topo, ordinal]
                for in_leaf in input_leaves
            )
            for out_idx, out_leaf in enumerate(output_leaves):
                out_attr = utils.attrs_by_axis(out_leaf, ref_mesh)[dist_topo, ordinal]
                if isinstance(out_attr, types.Broadcast) and any(
                    isinstance(attr, (types.Split, types.Partial, types.Varying))
                    for attr in in_attrs
                ):
                    raise ValueError(
                        f"boundary function {label!r} output {out_idx} is Broadcast on distributed "
                        f"{dist_topo!r} axis {ordinal} while inputs are sharded/partial/varying; "
                        "keep all-gather and all-reduce Reshards outside pass boundaries"
                    )
                if isinstance(out_attr, types.Split) and any(
                    isinstance(attr, types.Partial) for attr in in_attrs
                ):
                    raise ValueError(
                        f"boundary function {label!r} output {out_idx} reduce-scatters Partial input "
                        f"to Split on distributed {dist_topo!r} axis {ordinal}; "
                        "keep reduce-scatter Reshards outside pass boundaries"
                    )

    if function.body is not None:
        for node in core.collect_exprs(function.body):
            if not isinstance(node, expr.Call) or isinstance(node.target, core.FunctionRef):
                continue
            schema = getattr(expr, "schema_of", lambda _: None)(type(node.target))
            if getattr(schema, "name", None) != "reshard" or not node.args:
                continue
            src_type = node.args[0].type
            if is_distributed_collective(src_type, node.type, dist_topo):
                raise ValueError(
                    f"boundary function {label!r} contains a distributed {dist_topo!r} Reshard; "
                    "keep cross-rank collectives in a composite Module outside pass boundaries"
                )
