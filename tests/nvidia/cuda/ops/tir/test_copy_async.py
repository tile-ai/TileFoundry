"""Cover CUDA async-copy validation, emission, and execution.

The family requires gmem-to-smem matching dtypes and nonnegative wait groups.
GPU staging through copy, commit, and wait must reproduce synchronous output.
Both ends of the staging state the same split: ``copy_async`` moves one
unit's share, so where that share lands in the CTA's shared tile is the
destination's layout to say, not something inferred from the source's offset.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest
import torch

import tilefoundry
from tests.nvidia.cuda.ops.tir.targets import CUDA_TARGETS, retarget
from tilefoundry import cli, codegen, verifier
from tilefoundry.ir import core, expr, tir, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen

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


def _refused(runtime, arguments, out, refusal) -> None:
    """The launcher refuses *arguments* naming ``a`` and *refusal*, and *out* stays untouched."""
    with pytest.raises(RuntimeError, match=f"argument 'a': copy_async reads it {refusal} byte"):
        runtime(*arguments)
    torch.cuda.synchronize()
    assert bool((out == -1.0).all())


STARTS = (
    pytest.param("RowsAsync", 4, 0, 0, None, id="16 byte words, parameter on 16 bytes"),
    pytest.param("RowsAsync", 4, 0, 1, "4 bytes past the 16", id="16 byte words, one float in"),
    pytest.param("RowsAsync", 4, 0, 2, "8 bytes past the 16", id="16 byte words, two floats in"),
    pytest.param("RowsAsync", 4, 0, 3, "12 bytes past the 16", id="16 byte words, three floats in"),
    pytest.param("PairsAsync", 2, 0, 2, None, id="8 byte words, parameter on 8 bytes"),
    pytest.param("PairsAsync", 2, 0, 1, "4 bytes past the 8", id="8 byte words, one float in"),
    pytest.param("ColumnsFromOne", 8, 1, 3, None, id="copy one float into a parameter three in"),
    pytest.param("ColumnsFromOne", 8, 1, 0, "4 bytes past the 16", id="copy one float into a parameter on 16"),
    pytest.param("ColumnsEachRound", 12, 5, 3, None, id="each round one float in, parameter three in"),
    pytest.param("ColumnsEachRound", 12, 5, 0, "4 bytes past the 16", id="each round one float in, parameter on 16"),
)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.parametrize(("name", "columns", "first", "offset", "refusal"), STARTS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_launch_checks_where_a_parameter_copy_starts(
    name, columns, first, offset, refusal, target
) -> None:
    """A parameter starting ``offset`` floats into its storage, as a PyTorch view can.

    ``cp.async`` reads it in words the layouts choose, so a copy that starts off
    a word faulted on the misaligned address. The launcher now refuses it before
    the kernel runs, and a copy that starts on a word copies the rows exactly.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'copy_async_start.py'}:{name}"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.randn(offset + 128 * columns, device="cuda")[offset:].view(128, columns)
    copied = a[:, first : first + min(columns, 4)]
    out = torch.full(copied.shape, -1.0, device="cuda")
    if refusal is not None:
        _refused(runtime, (a, out), out, refusal)
        return
    runtime(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, copied)


SKIPPED = (
    pytest.param("RowsInNoRound", 1, 1, None, id="copy in a loop of no rounds, one float in"),
    pytest.param("RowsInLoopFromIntMin", 1, 1, "4 bytes past the 16", id="one round from int min"),
    pytest.param("RowsInLoopBelowIntMin", 1, 1, "4 bytes past the 16", id="one round below int min"),
    pytest.param("RowsAfterReturn", 1, 1, None, id="copy after a return, one float in"),
    pytest.param("ColumnsWhenLong", 4, 0, None, id="copy n skips one float in"),
    pytest.param("ColumnsWhenLong", 4, 1, "4 bytes past the 16", id="copy every launch runs one float in"),
)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.parametrize(("name", "length", "offset", "refusal"), SKIPPED)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_launch_checks_only_a_copy_every_launch_runs(name, length, offset, refusal, target) -> None:
    """A copy the kernel may skip is not tested, so the address it would misread is accepted.

    No copy of ``RowsInNoRound`` or ``RowsAfterReturn`` runs, and the last writes
    nothing. ``RowsInLoopFromIntMin`` and ``RowsInLoopBelowIntMin`` copy once and
    are refused. ``ColumnsWhenLong`` copies a second time only when ``n`` holds more
    than four elements; its first copy runs on every launch and is refused.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'copy_async_start.py'}:{name}"), target)
    runtime = tilefoundry.compile(module, target=target)
    columns = 8 if name == "ColumnsWhenLong" else 4
    a = torch.randn(offset + 128 * columns, device="cuda")[offset:].view(128, columns)
    out = torch.full((128, 4), -1.0, device="cuda")
    arguments = (a, torch.zeros(length, device="cuda"), out) if name == "ColumnsWhenLong" else (a, out)
    if refusal is not None:
        _refused(runtime, arguments, out, refusal)
        return
    runtime(*arguments)
    torch.cuda.synchronize()
    if name == "ColumnsWhenLong":
        assert torch.equal(out, a[:, 0:4])
    if name == "RowsAfterReturn":
        assert torch.equal(out, torch.full((128, 4), -1.0, device="cuda"))


SLICES = (
    pytest.param("RowsInFirstHalf", 64, 0, None, id="threads 0 to 63, parameter on 16 bytes"),
    pytest.param("RowsInFirstHalf", 64, 1, "4 bytes past the 16", id="threads 0 to 63, one float in"),
    pytest.param("RowsInSecondHalf", 64, 0, None, id="threads 64 to 127, parameter on 16 bytes"),
    pytest.param("RowsInSecondCta", 128, 0, None, id="CTA 1, parameter on 16 bytes"),
)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.parametrize(("name", "rows", "offset", "refusal"), SLICES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_launch_checks_a_copy_in_a_slice(name, rows, offset, refusal, target) -> None:
    """A copy in a slice, launched by the host entry.

    Every launch runs thread 0, so a copy in threads 0 to 63 is refused one
    float in. Each slice copies its rows exactly from a parameter on 16 bytes.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'copy_async_start.py'}:{name}"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.randn(offset + rows * 4, device="cuda")[offset:].view(rows, 4)
    out = torch.full((rows, 4), -1.0, device="cuda")
    if refusal is not None:
        _refused(runtime, (a, out), out, refusal)
        return
    runtime(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, a)


def _launcher(module, runtime):
    """The C launcher of *module*'s ``device``, which the host entry calls with a grid and block."""
    device = next(function for function in module.functions if function.name == "device")
    launcher = getattr(
        ctypes.CDLL(str(runtime.library_path)), cuda_codegen.launcher_symbol(codegen.mangle(module, device))
    )
    launcher.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    launcher.restype = ctypes.c_char_p
    return launcher


UNREACHED = (
    pytest.param("RowsInSecondCta", 128, 1, 128, id="CTA 1, one CTA launched"),
    pytest.param("RowsInSecondHalf", 64, 1, 64, id="threads 64 to 127, 64 threads launched"),
)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.parametrize(("name", "rows", "grid", "block"), UNREACHED)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_launcher_accepts_a_copy_in_a_slice_past_unit_zero(name, rows, grid, block, target) -> None:
    """A slice past unit 0 need not be launched, so its copy is not tested.

    The launcher is handed its grid and block and holds neither against the
    mesh. Called directly with too few CTAs or threads to reach the slice, it
    launches a kernel whose copy never runs: the address one float in is
    accepted and nothing is written.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'copy_async_start.py'}:{name}"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.randn(1 + rows * 4, device="cuda")[1:].view(rows, 4)
    out = torch.full((rows, 4), -1.0, device="cuda")
    assert _launcher(module, runtime)(a.data_ptr(), out.data_ptr(), grid, block, 0) is None
    torch.cuda.synchronize()
    assert bool((out == -1.0).all())


GATHERS = (
    pytest.param("GatherRows", "4 bytes past the 16", None, id="no fill"),
    pytest.param("GatherRowsOrZero", None, 0.0, id="fill of 0", marks=pytest.mark.sm89),
    pytest.param("GatherRowsOrFill", None, 2.5, id="fill of 2.5"),
)


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.parametrize(("name", "refusal", "fill"), GATHERS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_launch_checks_an_indexed_copy_only_without_a_fill(name, refusal, fill, target) -> None:
    """An indexed copy one float in, whose every index misses the 128 rows.

    Without a fill a missed row reads row 0, so the launch is refused. With a
    fill it reads no byte of ``a``, so the launch is not refused and writes the
    fill. A fill of 0 still issues ``cp.async``, reading 0 bytes at row 0, which
    only an sm_89 card has run, so that case carries the ``sm89`` marker.
    """
    module = retarget(cli.load_authored_ir(f"{OPS / 'copy_async_start.py'}:{name}"), target)
    runtime = tilefoundry.compile(module, target=target)
    a = torch.randn(1 + 128 * 4, device="cuda")[1:].view(128, 4)
    idx = torch.full((128,), 1000, dtype=torch.int64, device="cuda")
    out = torch.full((128, 4), -1.0, device="cuda")
    if refusal is not None:
        _refused(runtime, (a, idx, out), out, refusal)
        return
    runtime(a, idx, out)
    torch.cuda.synchronize()
    assert bool((out == fill).all())
