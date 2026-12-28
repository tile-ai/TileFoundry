"""CUDA shard engine queries over layouts outside the authored TIR allocation path.

See [runtime §2.3.2](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#232-layoutmeshcuh).
"""

from __future__ import annotations

import pytest

from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen
from tilefoundry_nvidia.cuda.codegen.tir import memory, stmts
from tilefoundry_nvidia.cuda.codegen.tir.memory import tensor_view

_CTA_THREAD = types.Mesh(
    (types.Topology("cta", 4), types.Topology("thread", 32)),
    types.Layout(((4,), (32,)), ((32,), (1,))),
    ("c", "t"),
)
_THREAD_ONLY = types.Mesh(
    (types.Topology("thread", 32),),
    types.Layout((32,), (1,)),
    ("t",),
)


def test_smem_engine_divides_gpu_and_cta_splits_before_thread_splits() -> None:
    gpu_cta_thread = types.Mesh(
        (types.Topology("gpu", 2), *_CTA_THREAD.topologies),
        types.Layout(((2,), (4,), (32,)), ((128,), (32,), (1,))),
        ("g", "c", "t"),
    )
    target = cuda.Target("nvidia.h200_sxm")
    shape = (2, 4, 32, 16)
    shard = types.ShardLayout.from_modes(
        shape, gpu_cta_thread, (types.Split(0), types.Split(1), types.Split(2)),
        storage=expr.StorageKind.SMEM, owners=target.storage_owners,
    )
    engine = tensor_view.shard_engine_layout(shard, expr.StorageKind.SMEM)
    assert engine.shape == (1, 1, 32, 16)
    assert types.cosize(engine) == 512

    tensor_type = types.TensorType(shape=shape, dtype=expr.DType.f32, layout=shard, storage=expr.StorageKind.SMEM)
    emitter = cuda_codegen.CudaEmitter(target=target)
    ctx = emitter.context()
    emitter.visit(core.Allocate(expr.Var(name="stage", type=tensor_type)), ctx)
    assert "__shared__ __align__(128) float stage_1_buf[512];" in ctx.source()


def test_smem_engine_layout_divides_a_shared_mode_by_cta() -> None:
    shared_mode = types.ShardLayout(
        types.Layout((128, 16), (16, 1)), (types.Split(0), types.Split(0)), _CTA_THREAD
    )
    assert tensor_view.shard_engine_layout(shared_mode, expr.StorageKind.SMEM) == types.Layout(
        (32, 16), (16, 1)
    )


def test_tmem_engine_keeps_thread_split_extents() -> None:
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


def test_smem_engine_layout_divides_matching_symbolic_cta_extent() -> None:
    blocks = expr.DimVar("blocks", 1, 8)
    dynamic_mesh = types.Mesh(
        (types.Topology("cta", blocks), types.Topology("thread", 32)),
        types.Layout(((blocks,), (32,)), ((32,), (1,))),
        ("c", "t"),
    )
    decidable = types.ShardLayout(
        types.Layout((blocks, 32, 16), (0, 16, 1)),
        (types.Split(0), types.Split(1)),
        dynamic_mesh,
    )
    assert tensor_view.shard_engine_layout(decidable, expr.StorageKind.SMEM) == types.Layout(
        (1, 32, 16), (0, 16, 1)
    )


def test_scope_and_shard_value_refuse_a_mesh_without_a_slice_box() -> None:
    mesh = types.Mesh(
        (types.Topology("thread", 128),),
        types.ComposedLayout(inner=types.Layout((4, 32), (32, 1)), offset=0, outer=None),
        ("w", "t"),
    )
    shard = types.ShardLayout(types.Layout((4, 32), (32, 1)), (types.Split(0), types.Split(1)), mesh)
    tensor_type = types.TensorType(
        shape=(4, 32), dtype=expr.DType.f32, layout=shard, storage=expr.StorageKind.SMEM
    )
    ctx = cuda_codegen.CudaEmitter(cuda.Target("nvidia.h200_sxm")).context()
    with pytest.raises(NotImplementedError, match="states an identity box"):
        stmts.mesh_type(mesh)
    with pytest.raises(NotImplementedError, match="states an identity box"):
        memory.render_shard_layout_value(shard, expr.StorageKind.SMEM, ctx)
    with pytest.raises(NotImplementedError, match="states an identity box"):
        tensor_view.tensor_value("ptr", tensor_type, shard, ctx)


def test_smem_engine_requires_topologies_resolved_to_their_values() -> None:
    bare_mesh = types.Mesh(("thread",), types.Layout((32,), (1,)), ("t",))
    bare_shard = types.ShardLayout(types.Layout((32, 16), (16, 1)), (types.Split(0),), bare_mesh)
    with pytest.raises(RuntimeError, match="still a bare name"):
        tensor_view.shard_engine_layout(bare_shard, expr.StorageKind.SMEM)
