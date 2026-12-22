"""Emit a sliced mesh, as a mesh scope's type and in a sharded operand's ``ShardLayout`` value.

See [runtime §2.3.2](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#232-layoutmeshcuh).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tilefoundry import cli, codegen, passes, verifier
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen
from tilefoundry_nvidia.cuda.codegen.tir import memory, stmts

_SLICES = Path(__file__).parents[1] / "fixtures" / "codegen" / "mesh_slices.py"

_THREADS = (types.Topology("thread", 128),)
_BLOCK = types.Mesh(_THREADS, types.Layout(shape=(4, 32), strides=(32, 1)), ("w", "t"))
_TWO_CTAS = types.Mesh(
    (types.Topology("cta", 2), types.Topology("thread", 128)),
    types.Layout(((2,), (4, 32)), None),
    ("c", "w", "t"),
)
_ONE_CTA = types.Mesh(
    (types.Topology("cta", 1), types.Topology("thread", 128)),
    types.Layout(((1,), (4, 32)), None),
    ("c", "w", "t"),
)
_FOUR_CTAS = types.Mesh(
    (types.Topology("cta", 4), types.Topology("thread", 128)),
    types.Layout(((4,), (128,)), None),
    ("c", "t"),
)
_NUMBERS = re.compile(r"cute::Int<(-?\d+)>")


def _scope_line(mesh: types.Mesh) -> str:
    """The mesh type a scope over *mesh* states, emitted from a verified module."""
    index = types.TensorType.from_scalar(expr.DType.i64, storage=expr.StorageKind.RMEM)
    scope = core.MeshScope(mesh, expr.Var(name="unit", type=index), core.Sequential(()))
    function = core.PrimFunction(
        name="scope",
        params=(),
        body=core.Sequential((scope,)),
        target=cuda.Target("nvidia.h200_sxm"),
        output_count=0,
    )
    verifier.verify_module(core.Module(name="Scope", functions=(function,)))
    emitter = cuda_codegen.CudaEmitter(target=function.target)
    context = emitter.context()
    emitter.visit(function.body, context)
    (line,) = [entry for entry in context.source().splitlines() if "using " in entry]
    return line


def _shard_layout(mesh: types.Mesh) -> types.ShardLayout:
    """A (4, 32) operand split both ways over *mesh*."""
    return types.ShardLayout(
        layout=types.Layout(shape=(4, 32), strides=(32, 1)),
        attrs=(types.Split(0), types.Split(1)),
        mesh=mesh,
    )


def _mesh_layout_line(mesh: types.Mesh) -> str:
    """The mesh construction in the shard layout expression."""
    rendered = memory.render_shard_layout_value(_shard_layout(mesh))
    _, factory, mesh_value = rendered.partition("tilefoundry::make_mesh_from_layout<")
    assert factory
    return mesh_value.split(", cute::tuple<", 1)[0]


def test_a_sliced_mesh_value_carries_its_offset_and_sub_box() -> None:
    """The value spells the slice as CuTe's own composed layout."""
    line = _mesh_layout_line(_BLOCK[2:4, :])
    assert (
        "cute::make_composed_layout(cute::identity{}, cute::Int<64>{}, "
        "cute::make_layout(cute::make_shape(cute::Int<2>{}, cute::Int<32>{}), "
        "cute::make_stride(cute::Int<32>{}, cute::Int<1>{})))" in line
    )


@pytest.mark.parametrize(
    ("sliced", "expected"),
    [
        (_BLOCK[2:4, :], ["64", "2", "32", "32", "1"]),
        (_TWO_CTAS[1:2, 1:3, :], ["160", "1", "2", "32", "128", "32", "1"]),
        (_ONE_CTA[0:1, 1:3, :], ["32", "1", "2", "32", "0", "32", "1"]),
        (_FOUR_CTAS[1:3, :], ["128", "2", "128", "128", "1"]),
        (
            types.Mesh(
                _THREADS,
                types.ComposedLayout(
                    types.Layout((128,), (1,)), 64, types.Layout((2, 32), (32, 1))
                ),
            ),
            ["64", "2", "32", "32", "1"],
        ),
        (
            types.Mesh(
                _THREADS,
                types.ComposedLayout(types.Layout((128,), (2,)), 16, types.Layout((1,), (1,))),
            ),
            ["32", "1", "1"],
        ),
    ],
    ids=[
        "one topology",
        "threads of one CTA",
        "threads of a CTA of one",
        "whole CTAs",
        "inner identity",
        "inner stride 2",
    ],
)
def test_a_slice_starts_at_its_first_unit_in_the_scope_and_the_value(sliced, expected) -> None:
    """Scope and value state the offset ``layout(0)`` and the same strides.

    Over any topologies, and past an inner transform that keeps each unit on that step.
    """
    assert expected[0] == str(sliced.layout(0))
    assert _NUMBERS.findall(_scope_line(sliced)) == expected
    assert _NUMBERS.findall(_mesh_layout_line(sliced)) == expected


@pytest.mark.parametrize(
    ("mesh", "expected"),
    [
        (types.Mesh(_THREADS, types.Layout((1, 32), (-7, 1))), ["1", "32", "-7", "1"]),
        (
            types.Mesh(_THREADS, types.ComposedLayout(None, 32, types.Layout((1, 32), (-7, 1)))),
            ["32", "1", "32", "-7", "1"],
        ),
    ],
    ids=["not sliced", "sliced"],
)
def test_an_axis_of_one_unit_never_steps_whatever_its_stride(mesh, expected) -> None:
    """An axis of extent 1 never steps, so its negative stride is stated, not refused."""
    assert _NUMBERS.findall(_scope_line(mesh)) == expected
    assert _NUMBERS.findall(_mesh_layout_line(mesh)) == expected


def test_an_unsliced_mesh_value_stays_a_plain_layout() -> None:
    """A mesh that is the whole level starts at zero, and says nothing more."""
    line = _mesh_layout_line(_BLOCK)
    assert "make_composed_layout" not in line
    assert (
        "cute::make_layout(cute::make_shape(cute::Int<4>{}, cute::Int<32>{}), "
        "cute::make_stride(cute::Int<32>{}, cute::Int<1>{}))" in line
    )


@pytest.mark.parametrize(
    ("mesh", "error", "match"),
    [
        (_BLOCK[:, 1:], expr.VerifyError, "contiguous thread interval"),
        (_TWO_CTAS[:, 1:3, :], expr.VerifyError, "contiguous thread interval"),
        (
            types.Mesh(
                _THREADS,
                types.ComposedLayout(
                    inner=types.Layout(shape=(4, 32), strides=(32, 1)), offset=0, outer=None
                ),
                ("w", "t"),
            ),
            NotImplementedError,
            "states an identity box",
        ),
        (
            types.Mesh(_THREADS, types.ComposedLayout(None, 63, types.Layout((32,), (-1,)))),
            NotImplementedError,
            "steps back by 1",
        ),
        (
            types.Mesh(
                _TWO_CTAS.topologies,
                types.ComposedLayout(None, 128 + 63, types.Layout(((1,), (32,)), ((128,), (-1,)))),
            ),
            NotImplementedError,
            "steps back by 1",
        ),
        (
            types.Mesh((types.Topology("thread", 32),), types.Layout((32,), (-1,))),
            NotImplementedError,
            "steps back by 1",
        ),
        (
            types.Mesh(_TWO_CTAS.topologies, types.Layout(((2,), (128,)), ((128,), (-1,)))),
            NotImplementedError,
            "steps back by 1",
        ),
        (
            types.Mesh(
                _TWO_CTAS.topologies,
                types.ComposedLayout(None, 96, types.Layout(((1,), (64,)), ((128,), (1,)))),
            ),
            NotImplementedError,
            "thread ids of this mesh run from 96 to 159, outside its units 0 to 127",
        ),
        (
            types.Mesh(_TWO_CTAS.topologies, types.Layout(((1,), (2,)), ((128,), (128,)))),
            NotImplementedError,
            "thread ids of this mesh run from 0 to 128, outside its units 0 to 127",
        ),
        (
            types.Mesh(_THREADS, types.ComposedLayout(None, -32, types.Layout((32,), (1,)))),
            NotImplementedError,
            "thread ids of this mesh run from -32 to -1, outside its units 0 to 127",
        ),
        (
            types.Mesh(
                _TWO_CTAS.topologies,
                types.ComposedLayout(None, -32, types.Layout(((1,), (32,)), ((128,), (1,)))),
            ),
            NotImplementedError,
            "cta ids of this mesh run from -1 to -1, outside its units 0 to 1",
        ),
        (
            types.Mesh(
                _THREADS,
                types.ComposedLayout(types.Layout((2, 2), (1, 2)), 0, types.Layout((4,), (1,))),
            ),
            NotImplementedError,
            "takes unit 1 of this mesh to 2",
        ),
    ],
    ids=[
        "not one run",
        "threads 32 to 95 of each of two CTAs",
        "identity box",
        "steps back",
        "steps back in CTA 1 of two",
        "steps back, not sliced",
        "steps back over two topologies, not sliced",
        "threads 96 of CTA 0 to 31 of CTA 1",
        "thread 128, not sliced",
        "first index -32",
        "first index -32 over two topologies",
        "inner transform reorders units",
    ],
)
def test_the_scope_and_the_value_refuse_the_same_meshes(mesh, error, match) -> None:
    """Each mesh here is refused by name, by the scope and by the value alike.

    A slice that is not one run of threads is refused by the check ``T.sync`` makes. An
    identity ``outer`` names no sub-box. A mesh that steps back holds units below its first,
    and one whose ids run outside a topology's units names units of another or of none. The
    runtime reads neither, sliced or not. An inner transform that moves a unit off its first
    unit's step is read elsewhere.
    """
    with pytest.raises(error, match=match):
        _scope_line(mesh)
    with pytest.raises(error, match=match):
        _mesh_layout_line(mesh)


def _device_source(selection: str) -> str:
    """The CUDA source of a program in the slices fixture, through the default pipeline."""
    module = cli.load_authored_ir(f"{_SLICES}:{selection}")
    module = passes.default_pipeline(module).run(module)
    root = codegen.build_context(module)
    (group,) = [group for group in root.groups if isinstance(group.target, cuda.Target)]
    emitter = group.target.resolve(codegen.CppEmitter, root, group)
    for fn in group.functions:
        emitter.visit(fn)
    return emitter.finish().source


@pytest.mark.parametrize(
    ("selection", "match"),
    [
        ("Backward", "steps back by 1"),
        ("BackwardInCta1", "steps back by 1"),
        ("AcrossCtas", "thread ids of this mesh run from 96 to 159, outside its units 0 to 127"),
        ("BelowCta0", "cta ids of this mesh run from -1 to -1, outside its units 0 to 1"),
    ],
)
def test_a_program_on_a_mesh_the_runtime_misreads_stops_at_the_refusal(selection, match) -> None:
    """Through the default pipeline, as compile runs it, the device source is refused by name."""
    with pytest.raises(NotImplementedError, match=match):
        _device_source(selection)


@pytest.mark.parametrize(
    ("selection", "first"),
    [("StridedInner", 32), ("OneCtaThreads", 160), ("WholeCtas", 128), ("OneUnitAxisBack", 32)],
)
def test_a_program_on_a_slice_starts_its_mesh_at_its_first_unit(selection, first) -> None:
    """Through the default pipeline, the scope's mesh starts at ``layout(0)``."""
    assert f"cute::ComposedLayout<cute::identity, cute::Int<{first}>, " in _device_source(selection)


def test_a_mesh_of_two_topologies_states_the_index_over_both() -> None:
    """Type and value carry the stored strides; ``get<L>`` divides them back in C++."""
    assert _NUMBERS.findall(stmts.mesh_type(_TWO_CTAS)) == ["2", "4", "32", "128", "32", "1"]
    assert _NUMBERS.findall(_mesh_layout_line(_TWO_CTAS)) == ["2", "4", "32", "128", "32", "1"]


def test_a_static_mesh_type_refuses_a_symbolic_extent() -> None:
    """A cute::Layout type states numbers only; a DimVar there is refused, not written."""
    blocks = expr.DimVar("blocks", 1, 64)
    mesh = types.Mesh((types.Topology("cta", blocks),), types.Layout((blocks,), (1,)), ("b",))
    with pytest.raises(NotImplementedError, match="not a static int"):
        stmts.mesh_type(mesh)
