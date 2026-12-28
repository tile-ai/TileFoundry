"""TileFoundry's register-fragment invariants, independent of the golden layouts."""

from __future__ import annotations

from tilefoundry.ir import pattern, types


def _check_split_extents_match_mesh(sl: types.ShardLayout) -> None:
    mesh_shape = types.flatten_to_tuple(sl.mesh.layout.shape)
    assert len(sl.attrs) == len(mesh_shape), (
        f"attrs len {len(sl.attrs)} != mesh rank {len(mesh_shape)}"
    )
    for mesh_i, attr in enumerate(sl.attrs):
        assert isinstance(attr, types.Split), f"mma fragment shard attrs must be Split, got {attr}"
        ax = attr.axis
        assert sl.layout.shape[ax] == mesh_shape[mesh_i], (
            f"split tensor axis {ax} extent {sl.layout.shape[ax]} != "
            f"mesh axis {mesh_i} extent {mesh_shape[mesh_i]}"
        )


def _bound_fragment(atom, role: str) -> types.ShardLayout:
    declared = pattern.selected(atom.role(role), atom.bindings).layout
    bindings = dict(atom.bindings)
    if role == "C" and "n" in bindings:
        bindings["c"] = bindings["n"] // 8
    layout = types.Layout(
        pattern.fixed_value(declared.layout.shape, bindings),
        pattern.fixed_value(declared.layout.strides, bindings),
    )
    return types.ShardLayout(layout, declared.attrs, atom.required_execution_mesh)
