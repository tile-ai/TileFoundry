"""Cover the CUDA staging-copy definition: direction, dtype, shape, and the call.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import cli, verifier
from tilefoundry.dsl import *
from tilefoundry.interfaces import schedule, verify
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda.ir.tir import memory
from tilefoundry_nvidia.cuda.ir.tir.memory import copy_async_tensor

OPS = Path(__file__).parents[2] / "fixtures" / "ops"
_BAR = TensorType.from_shape((1,), DType.from_name("i64"), storage="smem")


@pytest.mark.parametrize("dtype", (DType.bf16, DType.f16, DType.f32, DType.fp8e4m3))
@pytest.mark.parametrize("mode", tuple(mode for mode in copy_async_tensor.TmaSwizzle if mode.value))
def test_tensor_map_box_swizzle_uses_element_indices(dtype, mode):
    width = mode.value * 8 // dtype.bit_width
    element_bytes = dtype.bit_width // 8
    swizzle = types.Swizzle(mode.value.bit_length() - 5, 4 - (element_bytes.bit_length() - 1), 3)
    layout = ComposedLayout(swizzle, 0, Layout((8, width), (width, 1)))
    declared = copy_async_tensor.tma_box_pattern("dtype")
    captures = {"dtype": dtype}
    assert declared.match(layout, captures) is not None
    wrong_units = replace(layout, inner=replace(layout.inner, base=layout.inner.base + 1))
    assert declared.match(wrong_units, captures) is None


@pytest.mark.parametrize("offset", (0, 32, 64, 256))
def test_tensor_map_window_requires_128_byte_alignment(offset):
    """A SW64 window may start inside its period, at a 128-byte boundary."""
    src = TensorType.from_shape((8, 32), DType.bf16, storage="gmem")
    dst = replace(src, storage=expr.StorageKind.SMEM,
                  layout=ComposedLayout(Swizzle(2, 3, 3), offset, Layout((8, 32), (32, 1))))
    operands = tuple(expr.Var(name=name, type=type_) for name, type_ in (("src", src), ("dst", dst)))
    mesh = Mesh((Topology("thread", 32),), Layout((32,), (1,)))
    if offset == 32:
        with pytest.raises(schedule.RefusalError, match=r"offset.*128") as refusal:
            schedule.check_call(memory.CopyAsyncTensor(), operands, mesh, ctx=verify.Context())
        assert dict(refusal.value.path)["offset"] == offset
    else:
        schedule.check_call(memory.CopyAsyncTensor(), operands, mesh, ctx=verify.Context())


def _pf(src, dst, bar=_BAR) -> core.PrimFunction:
    args = tuple(expr.Var(type=t, name=n) for t, n in ((src, "src"), (dst, "dst"), (bar, "bar")))
    mesh = Mesh((Topology("thread", 32),), Layout((32,), (1,)))
    return core.PrimFunction(
        target=cuda.Target("nvidia.h200_sxm"),
        name="fn",
        params=args,
        body=core.Sequential(
            body=(
                core.MeshScope(
                    mesh=mesh,
                    binding=expr.Var(name="thread", type=mesh),
                    body=core.Sequential(body=(core.Evaluate(callable=memory.CopyAsyncBulk(), args=args),)),
                ),
                core.Return(),
            )
        ),
    )


def _ty(n, dtype=DType.from_name("f32"), storage="gmem"):
    return TensorType.from_shape((n,), dtype, storage=storage)


def test_tma_accepts_gmem_to_smem() -> None:
    """The shape this op is built for: a gmem run into a shared tile."""
    verifier.verify_prim_function(_pf(_ty(8), _ty(8, storage="smem")))


def test_tma_refuses_wrong_direction() -> None:
    """Only gmem into smem is this instruction."""
    with pytest.raises(expr.VerifyError, match="src: smem does not match gmem"):
        verifier.verify_prim_function(_pf(_ty(8, storage="smem"), _ty(8, storage="smem")))
    with pytest.raises(expr.VerifyError, match="dst: gmem does not match smem"):
        verifier.verify_prim_function(_pf(_ty(8), _ty(8, storage="gmem")))


def test_tma_refuses_gmem_barrier() -> None:
    with pytest.raises(expr.VerifyError, match="barrier: gmem does not match smem"):
        verifier.verify_prim_function(
            _pf(
                _ty(8),
                _ty(8, storage="smem"),
                TensorType.from_shape((1,), DType.from_name("i64"), storage="gmem"),
            )
        )


def test_tma_refuses_dtype_change() -> None:
    """A staging copy moves bytes; it does not convert them."""
    with pytest.raises(expr.VerifyError, match="reads src.dtype = dst.dtype"):
        verifier.verify_prim_function(_pf(_ty(8), _ty(8, DType.from_name("bf16"), storage="smem")))


def test_tma_refuses_shape_change() -> None:
    with pytest.raises(expr.VerifyError, match="reads src.shape = dst.shape"):
        verifier.verify_prim_function(_pf(_ty(8), _ty(4, storage="smem")))


@pytest.mark.parametrize(
    ("n", "dtype"),
    [(5, DType.from_name("f32")), (1, DType.from_name("f32")), (7, DType.from_name("bf16"))],
)
def test_tma_admits_off_grain_transfer(n, dtype) -> None:
    """The grain belongs to one instruction, and the op does not name one.

    See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
    """
    verifier.verify_prim_function(_pf(_ty(n, dtype), _ty(n, dtype, storage="smem")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_parameter_bulk_stages_by_coordinate() -> None:
    """A (3, 2) parameter staged through the strided tier keeps its rows.

    A 24-byte tile takes the strided tier, which pairs the parameter and
    the shared tile by coordinate through their typed layouts.
    """
    module = cli.load_authored_ir(f"{OPS / 'parameter_bulk_stage.py'}:ParameterBulkStage")
    rm = tilefoundry.compile(module, target=cuda.Target("nvidia.h200_sxm"))
    a = torch.arange(6, dtype=torch.float32, device="cuda").view(3, 2)
    out = torch.zeros_like(a)
    rm(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_barrier_broadcast_over_a_slice_stages_the_tile() -> None:
    """Both warps of a slice wait on the one word of a barrier marked Broadcast over it.

    Codegen used to project it through a function the runtime does not define.
    """
    module = cli.load_authored_ir(f"{OPS / 'barrier_layouts.py'}:SlicedBarrierStage")
    rm = tilefoundry.compile(module, target=cuda.Target("nvidia.h200_sxm"))
    a = torch.arange(8, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(a)
    rm(a, out)
    torch.cuda.synchronize()
    assert torch.equal(out, a)


def test_split_barrier_is_refused() -> None:
    """The copy arrives once per CTA, so a barrier split over the warps is refused."""
    with pytest.raises(expr.VerifyError, match="one word every unit of the mesh shares"):
        cli.load_authored_ir(f"{OPS / 'barrier_layouts.py'}:SplitBarrierStage")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tma_tiers_stage_input_unchanged() -> None:
    """One compile behind two assertions, each naming the tier that failed."""
    TmaTiers = cli.load_authored_ir(f"{OPS / 'tma_tiers.py'}:TmaTiers")
    rm = tilefoundry.compile(TmaTiers, target=cuda.Target("nvidia.h200_sxm"))
    torch.manual_seed(0)
    bulk_a = torch.randn(256, dtype=torch.float32, device="cuda")
    bulk_b = torch.zeros(256, dtype=torch.float32, device="cuda")
    odd_a = torch.randn(5, dtype=torch.float32, device="cuda")
    odd_b = torch.zeros(5, dtype=torch.float32, device="cuda")
    rm(bulk_a, bulk_b, odd_a, odd_b)
    torch.cuda.synchronize()
    assert torch.equal(bulk_b, bulk_a), (
        "bulk tier (two contiguous runs of the same element type): one_run_v is "
        "cosize == size on the projected view, and a broadcast operand's "
        "projection is the allocation's own layout, so bulk_eligible_v is true "
        "at compile time. 256 floats is 1024 bytes, a whole number of grains, so "
        "the first thread of the mesh issues the instruction and the block waits on the phase"
    )
    assert torch.equal(odd_b, odd_a), (
        "strided tier (a byte count the bulk instruction refuses): five floats "
        "is 20 bytes and bytes & 15 is not zero, which is the check Bulk makes "
        "before issuing and now the only route into Strided by construction, "
        "the static tier having been retired -- every instance of the "
        "destination mesh strides the run, then one arrival says the tile is "
        "readable. Same entry, same barrier, same answer"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tiers_stage_from_a_warp_after_the_first() -> None:
    """Both tiers complete their barrier when the first warp of the block does not run the copy.

    The thread that issues the copy and arrives is the first thread of the executing mesh.
    """
    module = cli.load_authored_ir(f"{OPS / 'tma_tiers.py'}:SecondWarpTiers")
    rm = tilefoundry.compile(module, target=cuda.Target("nvidia.h200_sxm"))
    bulk_a = torch.arange(8, dtype=torch.float32, device="cuda")
    bulk_b = torch.zeros_like(bulk_a)
    odd_a = torch.arange(5, dtype=torch.float32, device="cuda")
    odd_b = torch.zeros_like(odd_a)
    rm(bulk_a, bulk_b, odd_a, odd_b)
    torch.cuda.synchronize()
    assert torch.equal(bulk_b, bulk_a), "bulk tier: 32 bytes, one cp.async.bulk"
    assert torch.equal(odd_b, odd_a), "strided tier: 20 bytes, element by element"
