"""Binding metadata and unmaterialized types in printed programs."""

import pytest

from tests.core._corpus import reload
from tilefoundry import inspection
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.hir import math
from tilefoundry.ir.tir import memory
from tilefoundry.target import cpu


def test_binding_metadata_names_binding():
    tensor_type = TensorType.from_scalar(DType.f32)
    source = expr.Var(name="source", type=tensor_type)
    result = expr.Call(
        target=math.Binary(kind=expr.BinaryKind.ADD),
        args=(source, source),
        type=tensor_type,
        metadata=(expr.BindingMetadata("result"),),
    )
    function = core.Function.from_parts(
        name="binding_name",
        params=(source,),
        body=result,
        return_type=tensor_type,
    )

    canonical = inspection.as_script(function)

    assert "result = tf.add(source, source)" in canonical

    unbound = expr.Call(
        target=math.Binary(kind=expr.BinaryKind.ADD),
        args=(source, source),
        type=tensor_type,
    )
    unbound_function = core.Function.from_parts(
        name="generated_name",
        params=(source,),
        body=unbound,
        return_type=tensor_type,
    )

    assert "v0 = tf.add(source, source)" in inspection.as_script(unbound_function)

    named_later = expr.Call(
        target=math.Binary(kind=expr.BinaryKind.ADD), args=(unbound, source), type=tensor_type,
        metadata=(expr.BindingMetadata("v0"),),
    )
    reserved_function = core.Function.from_parts(
        name="reserved_name", params=(source,), body=named_later, return_type=tensor_type,
    )
    reserved = inspection.as_script(
        core.Module(
            name="Reserved",
            functions=(reserved_function,),
            entry="reserved_name",
            target=cpu.Target(),
        )
    )
    assert "v0_2 = tf.add(source, source)" in reserved
    assert "v0 = tf.add(v0_2, source)" in reserved
    assert inspection.as_script(reload(reserved, "Reserved")) == reserved


def test_umat_type_round_trips() -> None:
    tensor_type = TensorType.from_scalar(DType.i64, storage=StorageKind.UMAT)
    source = expr.Var(name="source", type=tensor_type)
    function = core.Function.from_parts(
        name="umat_annotation",
        params=(source,),
        body=source,
        return_type=tensor_type,
    )

    rendered = inspection.as_script(
        core.Module(name="Umat", functions=(function,), entry="umat_annotation", target=cpu.Target())
    )

    assert 'Tensor[(), "i64", "umat"]' in rendered
    rebuilt = reload(rendered, "Umat").entry_function()
    assert rebuilt.params[0].type == tensor_type
    assert rebuilt.return_type == tensor_type


@pytest.mark.parametrize(
    "outer, offset, addresses",
    (
        (Layout((1, 8)), 0, range(0, 8)),
        (Layout((1, 8)), 8, range(8, 16)),
        (Layout((1, 8), (0, 2)), 0, range(0, 16, 2)),
    ),
    ids=("offset_0", "offset_8", "outer_stride_2"),
)
def test_a_composed_inner_layout_loads_back_at_its_addresses(outer, offset, addresses) -> None:
    """The parser keeps the inner strides of a composition, which reads ``offset + outer(c)``."""
    composed = ComposedLayout(Layout((1, 8), (8, 1)), offset, outer)
    tensor_type = TensorType((1, 8), DType.f32, composed, StorageKind.GMEM)
    source = expr.Var(name="source", type=tensor_type)
    function = core.Function.from_parts(
        name="composed", params=(source,), body=source, return_type=tensor_type
    )
    rendered = inspection.as_script(
        core.Module(name="Composed", functions=(function,), entry="composed", target=cpu.Target())
    )
    rebuilt = reload(rendered, "Composed")
    layout = rebuilt.entry_function().params[0].type.layout
    assert [layout((0, j)) for j in range(8)] == list(addresses)
    assert inspection.as_script(rebuilt) == rendered


def test_analysis_report_names_umat_storage() -> None:
    assert inspection.type_text(TensorType.from_umat_scalar()) == "i64[] umat"


@pytest.mark.parametrize("kind, alias", [(expr.BinaryKind.MUL, "mul"), (expr.BinaryKind.MIN, "min")])
def test_kinded_alias_round_trips(kind, alias):
    tensor_type = TensorType.from_scalar(DType.f32)
    source = expr.Var(name="source", type=tensor_type)
    function = core.Function.from_parts(
        name="alias_round_trip", params=(source,),
        body=expr.Call(target=math.Binary(kind=kind), args=(source, source), type=tensor_type),
        return_type=tensor_type,
    )
    rendered = inspection.as_script(core.Module(
        name="Aliases", functions=(function,), entry=function.name, target=cpu.Target(),
    ))
    assert f"tf.{alias}(source, source)" in rendered
    rebuilt = reload(rendered, "Aliases").entry_function()
    assert isinstance(rebuilt.body.target, math.Binary)
    assert rebuilt.body.target.kind is kind
    assert inspection.as_script(reload(rendered, "Aliases")) == rendered


CTA = 'with Mesh(("cta",), layout=(1,), names=("block",)) as c:'
THREAD = 'with Mesh(("thread",), layout=(32,), names=("thread",)) as t:'
SQUARE = 'with Mesh(("thread",), layout=(4, 4), names=("y", "t")) as m:'
SCOPED = '''from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class Scoped:
    @func
    def run(x: Tensor[{shape}, "f32"]):
{body}
'''


def _scope_meshes(headers: tuple[str, ...], shape: tuple[int, int]) -> list[types.Mesh]:
    """The meshes of *headers*, loaded around a reshard to *shape*, outermost first."""
    lines = [*headers, f'return tf.reshard(x, {shape}, "gmem")']
    body = "\n".join("    " * (2 + depth) + line for depth, line in enumerate(lines))
    node = reload(SCOPED.format(shape=shape, body=body), "Scoped").entry_function().body
    meshes = []
    while isinstance(node, core.MeshRegion):
        meshes.append(node.mesh)
        node = node.body
    return meshes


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
    "headers, names, shape, value_of",
    [
        ((THREAD, "with t[0:16] as s:"), "ts", (16, 32), _all_broadcast_on_the_scope),
        ((CTA, THREAD, "with t[16:32] as s:"), "cts", (1, 16), _split_over_a_mesh_and_a_slice),
        ((THREAD, "with t[0:16] as s:"), "ts", (16, 32), _broadcast_on_the_whole_mesh),
        ((SQUARE,), "m", (16, 32), _one_mode_split_twice),
    ],
    ids=["innermost_slice_spans_the_scope", "two_unit_sets", "units_outside_the_scope", "unfactored"],
)
def test_a_layout_whose_sugar_would_not_load_back_has_no_sugar(headers, names, shape, value_of) -> None:
    """Sugar the parser would read as another value, or refuse, is not written for a lowered layout.

    ``(16, 32) @ s`` would load on the slice ``s`` itself, not on the plain mesh the scope gives;
    ``((1 @ c.block, 16 @ s.thread), (16, 1))`` names two unit sets, which the parser refuses;
    ``((32,), (2,)) @ t`` names units outside the scope ``s``; ``(4 @ m.y @ m.t,)`` would factor
    4 by 4 times 4, which the parser refuses.
    See [inspection §2.3](docs/spec/inspection.md#23-dsl-text-forms).
    """
    meshes = _scope_meshes(headers, shape)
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
    meshes = _scope_meshes((CTA, THREAD, "with t[16:32] as s:"), (1, 16))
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
