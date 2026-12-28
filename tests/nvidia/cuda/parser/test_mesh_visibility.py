"""Placed values are consumed only where their positions and storage reach."""

from __future__ import annotations

from pathlib import Path

from tilefoundry import cli
from tilefoundry.ir import core, expr

PLACED = Path(__file__).parents[1] / "analysis"


def test_region_boundary_captures_sibling_value() -> None:
    """A sibling region receives an earlier region value through its boundary."""
    RegionBoundaries = cli.load_authored_ir(f"{PLACED / 'region_boundaries.py'}:RegionBoundaries")
    body = RegionBoundaries.entry_function().body
    scopes = [node for node in core.collect_exprs(body) if isinstance(node, core.MeshRegion)]
    helper_call = next(
        node
        for node in core.collect_exprs(body)
        if isinstance(node, expr.Call)
        and isinstance(node.target, core.FunctionRef)
        and node.target.name == "helper"
    )
    assert any(
        scope.mesh.topologies[0].name == "cta"
        and helper_call in core.collect_exprs(scope.body)
        for scope in scopes
    )
    producer = next(scope for scope in scopes if expr.binding_name(scope.body) == "v2")
    parents = [
        node
        for node in core.collect_exprs(body)
        if producer in core.expr_children(node)
    ]
    assert len(parents) == 2
    assert any(isinstance(parent, core.MeshRegion) and producer in parent.args for parent in parents)
