"""Cover CUDA async-copy validation, emission, and execution.

The family requires gmem-to-smem matching dtypes and nonnegative wait groups.
GPU staging through copy, commit, and wait must reproduce synchronous output.
Both ends of the staging state the same split: ``copy_async`` moves one
unit's share, so where that share lands in the CTA's shared tile is the
destination's layout to say, not something inferred from the source's offset.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tests.nvidia.cuda.ops.tir.targets import CUDA_TARGETS, retarget
from tilefoundry import cli, verifier
from tilefoundry.ir import core, expr, tir, types
from tilefoundry_nvidia import cuda

TIR = Path(__file__).parents[2] / "fixtures" / "tir"
OPS = Path(__file__).parents[2] / "fixtures" / "ops"


def _copy_async_pf(src_ty: types.TensorType, dst_ty: types.TensorType) -> core.PrimFunction:
    src = expr.Var(type=src_ty, name="src")
    dst = expr.Var(type=dst_ty, name="dst")
    mesh = types.Mesh((types.Topology("thread", 32),), types.Layout((32,), (1,)))
    return core.PrimFunction(
        target=cuda.Target("nvidia.h200_sxm"),
        name="fn",
        params=(src, dst),
        body=core.Sequential(
            body=(
                core.MeshScope(
                    mesh,
                    expr.Var(name="thread", type=mesh),
                    core.Sequential(body=(core.Evaluate(callable=tir.async_copy.CopyAsync(), args=(src, dst)),)),
                ),
                core.Return(),
            )
        ),
    )


def _wait_pf(n: int) -> core.PrimFunction:
    mesh = types.Mesh((types.Topology("thread", 32),), types.Layout((32,), (1,)))
    return core.PrimFunction(
        target=cuda.Target("nvidia.h200_sxm"),
        name="fn",
        params=(),
        body=core.Sequential(
            body=(
                core.MeshScope(
                    mesh,
                    expr.Var(name="thread", type=mesh),
                    core.Sequential(body=(core.Evaluate(callable=tir.async_copy.CpAsyncWait(n=n), args=()),)),
                ),
                core.Return(),
            )
        ),
    )


REJECTED = [
    pytest.param(
        _copy_async_pf(
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f32"), storage="gmem"),
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f32"), storage="gmem"),
        ),
        "dst: gmem does not match smem",
        id="non_smem_destination",
    ),
    pytest.param(
        _copy_async_pf(
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f32"), storage="smem"),
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f32"), storage="smem"),
        ),
        "src: smem does not match gmem",
        id="non_gmem_source",
    ),
    pytest.param(
        _copy_async_pf(
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f16"), storage="gmem"),
            types.TensorType.from_shape((128, 4), expr.DType.from_name("f32"), storage="smem"),
        ),
        "reads src.dtype = dst.dtype",
        id="dtype_mismatch",
    ),
    pytest.param(_wait_pf(-1), "could not satisfy wait_groups >= 0", id="negative_wait"),
]


@pytest.mark.parametrize(("stated", "refusal"), REJECTED)
def test_verify_rejects_invalid_async_copy(stated, refusal) -> None:
    with pytest.raises(expr.VerifyError, match=refusal):
        verifier.verify_prim_function(stated)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_copy_stage_matches_input(target: cuda.Target) -> None:
    torch.manual_seed(3)
    source = torch.randn(128, 4, dtype=torch.float32, device="cuda")
    out = torch.empty_like(source)
    AsyncStage = cli.load_authored_ir(f"{TIR / 'async_sync.py'}:AsyncStage")
    runtime = tilefoundry.compile(retarget(AsyncStage, target), target=target)
    runtime(source, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, source, rtol=0, atol=0)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_parameter_stages_by_coordinate(target: cuda.Target) -> None:
    """A parameter staged into a shared tile of its layout keeps its rows.

    CUDA holds the parameter as one flat mode. Beside the (2, 4) tile it shared
    no run CuTe could vectorize, so the copy used to stop at compile time.
    """
    module = retarget(cli.load_authored_ir(f"{TIR / 'parameter_stage.py'}:ParameterStage"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.arange(8, dtype=torch.float32, device="cuda").view(2, 4)
    out = torch.zeros_like(a)
    runtime(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, a)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_copy_stages_two_runs(target: cuda.Target) -> None:
    """Each thread's second run lands 512 elements after its first, as the destination states."""
    module = retarget(cli.load_authored_ir(f"{TIR / 'split_stage.py'}:SplitStage"), target)
    verifier.verify_module(module)
    runtime = tilefoundry.compile(module, target=target)
    torch.manual_seed(4)
    source = torch.randn(2, 128, 4, dtype=torch.float32, device="cuda")
    out = torch.empty_like(source)
    runtime(source, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, source, rtol=0, atol=0)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rows_of_six_stage_in_words_a_row_holds(target: cuda.Target) -> None:
    """Two rows of six floats stage through cp.async and come back.

    The rows run on as 48 bytes, but no word of 16 bytes splits a row stride of
    24, so the copy used to stop at compile time.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'odd_rows_stage.py'}:SixRows"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.randn(2, 6, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(a)
    runtime(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, a)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_staged_part_row_leaves_the_rest_of_its_tile(target: cuda.Target) -> None:
    """Six floats staged into a row of eight leave the other two as they were.

    Words of 16 bytes covered 32 bytes of the 24 the six hold. They read the two
    floats after the source and wrote them over the guard.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'odd_rows_stage.py'}:PartRow"), target)
    runtime = tilefoundry.compile(module, target=target)
    source = torch.arange(8, dtype=torch.float32, device="cuda")
    a = source[:6].view(1, 6)
    guard = torch.full((2, 8), -1.0, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(guard)
    runtime(a, guard, out)
    torch.cuda.synchronize()
    expected = guard.clone()
    expected[0, :6] = a[0]
    assert torch.equal(out, expected)
