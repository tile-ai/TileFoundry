"""Binding metadata and unmaterialized types in printed programs."""

import pytest

from tilefoundry import inspection
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.tir import memory
from tilefoundry.target import cpu


@pytest.mark.parametrize(
    "outer, offset, addresses",
    (
        (Layout((1, 8)), 0, range(0, 8)),
        (Layout((1, 8)), 8, range(8, 16)),
        (Layout((1, 8), (0, 2)), 0, range(0, 16, 2)),
    ),
    ids=("offset_0", "offset_8", "outer_stride_2"),
)
def test_a_composed_inner_layout_has_its_expected_addresses(outer, offset, addresses) -> None:
    """A composition reads ``offset + outer(c)``."""
    composed = ComposedLayout(Layout((1, 8), (8, 1)), offset, outer)
    assert [composed((0, j)) for j in range(8)] == list(addresses)


def test_analysis_report_names_umat_storage() -> None:
    assert inspection.type_text(TensorType.from_umat_scalar()) == "i64[] umat"


CTA = Mesh((Topology("cta", 1),), Layout((1,)), ("block",))
THREAD = Mesh((Topology("thread", 32),), Layout((32,)), ("thread",))
SQUARE = Mesh((Topology("thread", 32),), Layout((4, 4)), ("y", "t"))


def _all_broadcast_on_the_scope(meshes):
    scope = ir_utils.from_meshes(*meshes)
    attrs = tuple(types.Broadcast() for _ in ir_utils.axis_keys(scope))
    return ir_utils.filter_topologies(types.ShardLayout(types.Layout((16, 32), (32, 1)), attrs, scope))


def _split_over_a_mesh_and_a_slice(meshes):
    cta, _, unit_set = meshes
    mesh = ir_utils.from_meshes(cta, unit_set)
    return types.ShardLayout(types.Layout((1, 16), (16, 1)), (types.Split(0), types.Split(1)), mesh)


def _broadcast_on_the_whole_mesh(meshes):
    return types.ShardLayout(types.Layout((32,), (2,)), (types.Broadcast(),), meshes[0])


def _one_mode_split_twice(meshes):
    return types.ShardLayout(types.Layout((4,), (1,)), (types.Split(0), types.Split(0)), meshes[0])


@pytest.mark.parametrize(
    "meshes, names, value_of",
    [
        ((THREAD, THREAD[0:16]), "ts", _all_broadcast_on_the_scope),
        ((CTA, THREAD, THREAD[16:32]), "cts", _split_over_a_mesh_and_a_slice),
        ((THREAD, THREAD[0:16]), "ts", _broadcast_on_the_whole_mesh),
        ((SQUARE,), "m", _one_mode_split_twice),
    ],
    ids=["innermost_slice_spans_the_scope", "two_unit_sets", "units_outside_the_scope", "unfactored"],
)
def test_a_layout_whose_sugar_would_not_load_back_has_no_sugar(meshes, names, value_of) -> None:
    """Sugar the parser would read as another value, or refuse, is not written for a lowered layout.

    ``(16, 32) @ s`` would load on the slice ``s`` itself, not on the plain mesh the scope gives;
    ``((1 @ c.block, 16 @ s.thread), (16, 1))`` names two unit sets, which the parser refuses;
    ``((32,), (2,)) @ t`` names units outside the scope ``s``; ``(4 @ m.y @ m.t,)`` would factor
    4 by 4 times 4, which the parser refuses.
    See [inspection §2.3](docs/spec/inspection.md#23-dsl-text-forms).
    """
    ctx = inspection.HirPrintContext(target=cpu.Target())
    for mesh, name in zip(meshes, names, strict=True):
        ctx.push_mesh(mesh, name, sliced=ctx.reads_as_slice(mesh))

    sugar = inspection.HirPrinter().shard_surface(value_of(meshes), ctx, storage=expr.StorageKind.GMEM)

    assert sugar is None


def test_a_tir_slice_binding_names_a_unit_set() -> None:
    """A TIR ``with`` header that loads back as a slice binds a unit set, as an HIR one does.

    So a view split over ``c.block`` and ``s.thread`` is written in full: the sugar would name two
    unit sets, which the parser refuses.
    """
    meshes = (CTA, THREAD, THREAD[16:32])
    layout = _split_over_a_mesh_and_a_slice(meshes)
    view_type = types.TensorType((1, 16), expr.DType.f32, layout, expr.StorageKind.GMEM)
    source = expr.Var(name="x", type=types.TensorType.from_scalar(expr.DType.f32))
    view = expr.Call(type=view_type, target=memory.TensorView(layout=layout, shape=(1, 16)), args=(source,))
    statement = core.LetStmt(expr.Var(name="view", type=view_type), view)
    index = types.TensorType.from_scalar(expr.DType.i64, storage=expr.StorageKind.RMEM)
    for mesh, name in reversed(list(zip(meshes, "cts", strict=True))):
        statement = core.MeshScope(mesh, expr.Var(name=name, type=index), core.Sequential((statement,)))

    printed = "\n".join(inspection.TirPrinter().visit(statement))

    assert "layout=ShardLayout(" in printed
