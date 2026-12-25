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
from tilefoundry_nvidia.cuda.codegen.tir.memory import tensor_view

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
    rendered = memory.render_shard_layout_value(
        _shard_layout(mesh), expr.StorageKind.SMEM, cuda_codegen.CudaEmitter(cuda.Target("nvidia.h200_sxm")).context()
    )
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
    return codegen.build_module(module)[0].source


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


_CTA_THREAD = types.Mesh(
    (types.Topology("cta", 4), types.Topology("thread", 32)),
    types.Layout(((4,), (32,)), ((32,), (1,))),
    ("c", "t"),
)
_GPU_CTA_THREAD = types.Mesh(
    (types.Topology("gpu", 2), types.Topology("cta", 4), types.Topology("thread", 32)),
    types.Layout(((2,), (4,), (32,)), ((128,), (32,), (1,))),
    ("g", "c", "t"),
)
_CTA_ONLY = types.Mesh(
    (types.Topology("cta", 4),),
    types.Layout((4,), (1,)),
    ("c",),
)
_THREAD_ONLY = types.Mesh(
    (types.Topology("thread", 32),),
    types.Layout((32,), (1,)),
    ("t",),
)


@pytest.mark.parametrize(
    ("mesh", "shape", "attrs", "expected_shape", "expected_elements"),
    [
        pytest.param(
            _CTA_THREAD,
            (32, 16),
            (types.Broadcast(), types.Split(0)),
            (32, 16),
            512,
            id="cta_broadcast_thread_split",
        ),
        pytest.param(
            _CTA_THREAD,
            (4, 32, 16),
            (types.Split(0), types.Split(1)),
            (1, 32, 16),
            512,
            id="cta_split_and_thread_split",
        ),
        pytest.param(
            _CTA_THREAD,
            (4, 32, 16),
            (types.Split(0), types.Broadcast()),
            (1, 32, 16),
            512,
            id="cta_split_thread_broadcast",
        ),
        pytest.param(
            _GPU_CTA_THREAD,
            (2, 4, 32, 16),
            (types.Split(0), types.Split(1), types.Split(2)),
            (1, 1, 32, 16),
            512,
            id="gpu_cta_thread_splits",
        ),
        pytest.param(
            _CTA_ONLY,
            (4, 16),
            (types.Split(0),),
            (1, 16),
            16,
            id="cta_only_split",
        ),
        pytest.param(
            _THREAD_ONLY,
            (32, 16),
            (types.Split(0),),
            (32, 16),
            512,
            id="thread_only_split",
        ),
    ],
)
def test_smem_engine_layout_keeps_thread_split_extents(
    mesh: types.Mesh,
    shape: tuple[int, ...],
    attrs: tuple[types.ShardAttr, ...],
    expected_shape: tuple[int, ...],
    expected_elements: int,
) -> None:
    """Shared memory divides only by CTA or coarser splits and keeps thread-split extents."""
    target = cuda.Target("nvidia.h200_sxm")
    shard = types.ShardLayout.from_modes(
        shape, mesh, attrs, storage=expr.StorageKind.SMEM, owners=target.storage_owners
    )
    engine = tensor_view.shard_engine_layout(shard, expr.StorageKind.SMEM)
    assert engine.shape == expected_shape
    assert types.cosize(engine) == expected_elements

    tensor_type = types.TensorType(
        shape=shape, dtype=expr.DType.f32, layout=shard, storage=expr.StorageKind.SMEM
    )
    emitter = cuda_codegen.CudaEmitter(target=target)
    ctx = emitter.context()
    emitter.visit(core.Allocate(expr.Var(name="stage", type=tensor_type)), ctx)
    assert f"__shared__ __align__(128) float stage_1_buf[{expected_elements}];" in ctx.source()


def test_smem_engine_layout_handles_swizzle_and_shared_mode_split() -> None:
    """CTA-split swizzled SMEM allocates one CTA share; shared-mode splits divide only by CTA."""
    target = cuda.Target("nvidia.h200_sxm")
    canonical = types.ComposedLayout(
        types.Swizzle(2, 2, 2), 0, types.Layout((4, 32, 16), (0, 16, 1))
    )
    canonical_shard = types.ShardLayout(canonical, (types.Split(0), types.Split(1)), _CTA_THREAD)
    assert tensor_view.shard_engine_layout(canonical_shard, expr.StorageKind.SMEM) == types.Layout(
        (1, 32, 16), (0, 16, 1)
    )
    tensor_type = types.TensorType(
        shape=(4, 32, 16), dtype=expr.DType.f32, layout=canonical_shard, storage=expr.StorageKind.SMEM
    )
    emitter = cuda_codegen.CudaEmitter(target=target)
    ctx = emitter.context()
    emitter.visit(core.Allocate(expr.Var(name="tile", type=tensor_type)), ctx)
    assert "__shared__ __align__(256) float tile_1_buf[512];" in ctx.source()

    shared_mode = types.ShardLayout(
        types.Layout((128, 16), (16, 1)), (types.Split(0), types.Split(0)), _CTA_THREAD
    )
    assert tensor_view.shard_engine_layout(shared_mode, expr.StorageKind.SMEM) == types.Layout(
        (32, 16), (16, 1)
    )


def test_smem_engine_layout_handles_sliced_nested_partial_varying_and_tmem() -> None:
    """Sliced meshes, nested layouts, Partial/Varying attrs, and TMEM keep thread extents."""
    sliced_two = _TWO_CTAS[1:2, 1:3, :]
    sliced_shard = types.ShardLayout(
        types.Layout((2, 32, 16), (512, 16, 1)),
        (types.Broadcast(), types.Split(0), types.Split(1)),
        sliced_two,
    )
    assert tensor_view.shard_engine_layout(sliced_shard, expr.StorageKind.SMEM) == types.Layout(
        (2, 32, 16), (512, 16, 1)
    )

    sliced_four = _FOUR_CTAS[1:3, :]
    four_shard = types.ShardLayout(
        types.Layout((2, 128, 8), (0, 8, 1)),
        (types.Split(0), types.Split(1)),
        sliced_four,
    )
    assert tensor_view.shard_engine_layout(four_shard, expr.StorageKind.SMEM) == types.Layout(
        (1, 128, 8), (0, 8, 1)
    )

    nested_shard = types.ShardLayout(
        types.Layout(((4, 2), (32, 16)), ((0, 512), (16, 1))),
        (types.Split(0), types.Split(2)),
        _CTA_THREAD,
    )
    assert tensor_view.shard_engine_layout(nested_shard, expr.StorageKind.SMEM) == types.Layout(
        (1, 2, 32, 16), (0, 512, 16, 1)
    )

    pv_shard = types.ShardLayout(
        types.Layout((32, 16), (16, 1)),
        (types.Varying(), types.Partial("sum")),
        _CTA_THREAD,
    )
    assert tensor_view.shard_engine_layout(pv_shard, expr.StorageKind.SMEM) == types.Layout(
        (32, 16), (16, 1)
    )

    tmem_cta_thread = types.ShardLayout(
        types.Layout((4, 32, 16), (0, 16, 1)),
        (types.Split(0), types.Split(1)),
        _CTA_THREAD,
    )
    assert tensor_view.shard_engine_layout(tmem_cta_thread, expr.StorageKind.TMEM) == types.Layout(
        (1, 32, 16), (0, 16, 1)
    )
    tmem_thread = types.ShardLayout(
        types.Layout((32, 16), (16, 1)),
        (types.Split(0),),
        _THREAD_ONLY,
    )
    assert tensor_view.shard_engine_layout(tmem_thread, expr.StorageKind.TMEM) == types.Layout(
        (32, 16), (16, 1)
    )


def test_smem_engine_layout_dynamic_cta_splits_and_mesh_refusals() -> None:
    """Decidable symbolic CTA splits divide cleanly; undecidable or malformed meshes raise."""
    blocks = expr.DimVar("blocks", 1, 8)
    other = expr.DimVar("other", 1, 8)
    dyn_mesh = types.Mesh(
        (types.Topology("cta", blocks), types.Topology("thread", 32)),
        types.Layout(((blocks,), (32,)), ((32,), (1,))),
        ("c", "t"),
    )
    decidable = types.ShardLayout(
        types.Layout((blocks, 32, 16), (0, 16, 1)),
        (types.Split(0), types.Split(1)),
        dyn_mesh,
    )
    assert tensor_view.shard_engine_layout(decidable, expr.StorageKind.SMEM) == types.Layout(
        (1, 32, 16), (0, 16, 1)
    )
    undecidable = types.ShardLayout(
        types.Layout((other, 32, 16), (0, 16, 1)),
        (types.Split(0), types.Split(1)),
        dyn_mesh,
    )
    with pytest.raises(ValueError, match="divisibility relation"):
        tensor_view.shard_engine_layout(undecidable, expr.StorageKind.SMEM)

    identity_mesh = types.Mesh(
        _THREADS,
        types.ComposedLayout(
            inner=types.Layout(shape=(4, 32), strides=(32, 1)), offset=0, outer=None
        ),
        ("w", "t"),
    )
    identity_shard = _shard_layout(identity_mesh)
    identity_type = types.TensorType(
        shape=(4, 32), dtype=expr.DType.f32, layout=identity_shard, storage=expr.StorageKind.SMEM
    )
    ctx = cuda_codegen.CudaEmitter(cuda.Target("nvidia.h200_sxm")).context()
    with pytest.raises(NotImplementedError, match="states an identity box"):
        tensor_view.tensor_value("ptr", identity_type, identity_shard, ctx)

    bare_mesh = types.Mesh(("thread",), types.Layout((32,), (1,)), ("t",))
    bare_shard = types.ShardLayout(types.Layout((32, 16), (16, 1)), (types.Split(0),), bare_mesh)
    with pytest.raises(RuntimeError, match="still a bare name"):
        tensor_view.shard_engine_layout(bare_shard, expr.StorageKind.SMEM)


def test_smem_engine_layout_supports_symbolic_unsplit_extent_and_rmem_local_shape() -> None:
    """Symbolic unsplit dimensions survive CTA division for SMEM; RMEM still divides by threads."""
    target = cuda.Target("nvidia.h200_sxm")
    rows = expr.DimVar("rows", 1, 8)
    smem_shard = types.ShardLayout(
        types.Layout((4, rows, 32), (0, 32, 1)),
        (types.Split(0), types.Split(2)),
        _CTA_THREAD,
    )
    engine = tensor_view.shard_engine_layout(smem_shard, expr.StorageKind.SMEM)
    assert engine.shape == (1, rows, 32)
    smem_type = types.TensorType(
        shape=(4, rows, 32), dtype=expr.DType.f32, layout=smem_shard, storage=expr.StorageKind.SMEM
    )
    emitter = cuda_codegen.CudaEmitter(target=target)
    ctx = emitter.context()
    ctx.bind_extents((expr.Var(name="src", type=types.TensorType.from_shape((rows,), expr.DType.f32)),))
    emitter.visit(core.Allocate(expr.Var(name="buf", type=smem_type)), ctx)
    assert "__shared__ __align__(128) float buf_1_buf[256];" in ctx.source()

    rmem_shard = types.ShardLayout.from_modes(
        (4, 32, 16),
        _CTA_THREAD,
        (types.Split(0), types.Split(1)),
        storage=expr.StorageKind.RMEM,
        owners=target.storage_owners,
    )
    rmem_engine = tensor_view.shard_engine_layout(rmem_shard, expr.StorageKind.RMEM)
    assert rmem_engine.shape == (1, 1, 16)
    assert types.cosize(rmem_engine) == 16
