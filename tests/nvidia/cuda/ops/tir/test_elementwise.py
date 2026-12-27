"""``ops::elementwise`` over the three ways a mesh can name what holds a tile.

A stride-0 operand is the whole of broadcast. Beyond it, a tile can be cut by
two levels at once -- a CTA takes a block of it and a thread takes a row of
that -- or by two axes of one level, which is the same cut written as a grid.

See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tests.nvidia.cuda.ops.tir._targets import CUDA_TARGETS, retarget
from tilefoundry import cli, verifier
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, tir
from tilefoundry_nvidia import cuda

OPS = Path(__file__).parents[2] / "fixtures" / "ops"
_CUDA = cuda.Target("nvidia.h200_sxm")

_CTAS, _THREADS = 4, 8
_ROWS = _CTAS * _THREADS


def test_binary_refuses_smem_operand() -> None:
    types = (
        TensorType.from_shape((8,), storage="smem"),
        TensorType.from_shape((8,), storage="rmem"),
        TensorType.from_shape((8,), storage="rmem"),
    )
    args = tuple(expr.Var(type=type_, name=f"a{index}") for index, type_ in enumerate(types))
    mesh = Mesh((Topology("thread", 32),), Layout((32,), (1,)))
    fn = core.PrimFunction(
        target=cuda.Target("nvidia.h200_sxm"),
        name="fn",
        params=args,
        body=core.Sequential(
            body=(
                core.MeshScope(
                    mesh,
                    expr.Var(name="thread", type=mesh),
                    core.Sequential(body=(core.Evaluate(callable=tir.arith.Binary(kind=expr.BinaryKind.ADD), args=args),)),
                ),
                core.Return(),
            )
        ),
    )
    with pytest.raises(expr.VerifyError, match=r"lhs: smem does not match rmem"):
        verifier.verify_prim_function(fn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_elementwise_mesh_cuts_match_torch() -> None:
    """Broadcast, two levels over one tile, and two axes over one tensor axis.

    The last two cut the same tile the same way and must agree: a CTA taking a
    block of rows while a thread takes one of them is the grid one level writes
    as two axes.
    """
    Elementwise = cli.load_authored_ir(f"{OPS.parent.parent / 'ops/ir/elementwise_mesh_cuts.py'}:Elementwise")
    rm = tilefoundry.compile(Elementwise, target=_CUDA)
    torch.manual_seed(0)
    a = torch.randn(32, dtype=torch.float32, device="cuda")
    r = torch.randn(4, dtype=torch.float32, device="cuda")
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    out_sub = torch.zeros_like(out)
    out_scalar = torch.zeros_like(out)
    rows = torch.randn(_ROWS, dtype=torch.float32, device="cuda")
    level_out = torch.zeros(_ROWS, dtype=torch.float32, device="cuda")
    axis_out = torch.zeros(_ROWS, dtype=torch.float32, device="cuda")

    rm(a, r, out, out_sub, out_scalar, rows, level_out, rows, axis_out)
    torch.cuda.synchronize()

    assert torch.allclose(out, a * r.repeat_interleave(8), rtol=0, atol=0)
    assert torch.allclose(out_sub, r.repeat_interleave(8) - a, rtol=0, atol=0)
    assert torch.allclose(out_scalar, a + 0.5, rtol=0, atol=0)
    assert torch.allclose(level_out, rows * rows, rtol=0, atol=0)
    assert torch.equal(level_out, axis_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_binary_broadcasts_by_axis() -> None:
    module = cli.load_authored_ir(f"{OPS / 'binary_broadcast.py'}:AxisBroadcast")
    run = tilefoundry.compile(module)
    shapes = ((4, 8), (2, 3, 4), (1, 8), (4,), (3, 1), (1, 3, 4), (2, 1, 4))
    a, b, row, tail, column, plane, middle = [
        torch.arange(1, 1 + shape.numel(), dtype=torch.float32, device="cuda").reshape(shape)
        for shape in map(torch.Size, shapes)
    ]
    rows = torch.empty((2, *a.shape), device="cuda")
    volumes = torch.empty((4, *b.shape), device="cuda")
    run(a, b, row, tail, column, plane, middle, rows, volumes)
    torch.cuda.synchronize()

    assert torch.equal(rows, torch.stack((a - row, row - a)))
    assert torch.equal(volumes, torch.stack((tail - b, b - column, plane - b, b - middle)))


def test_binary_rejects_different_local_broadcast_axes():
    module = cli.load_authored_ir(f"{OPS / 'binary_broadcast.py'}:ShardBroadcast")
    with pytest.raises(ValueError, match="CUDA pointwise rhs axis 1 has a different local extent or split"):
        tilefoundry.compile(module)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cast_and_fill_execute() -> None:
    """Effect-form Cast, Fill on a kernel parameter, and a mesh-coordinate window."""
    CastWindowHost = cli.load_authored_ir(f"{OPS / 'cast_window.py'}:CastWindowHost")
    rm = tilefoundry.compile(CastWindowHost, target=_CUDA)
    torch.manual_seed(0)
    a = torch.randn(_ROWS, dtype=torch.float32, device="cuda")
    out = torch.zeros(_ROWS, dtype=torch.float16, device="cuda")
    filled = torch.zeros(_ROWS, dtype=torch.float32, device="cuda")

    rm(a, out, filled)
    torch.cuda.synchronize()

    assert torch.equal(out, a.half())
    assert torch.equal(filled, torch.full_like(filled, 0.5))


@pytest.mark.parametrize("target", CUDA_TARGETS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fill_reads_a_scalar_parameter(target: cuda.Target) -> None:
    """``T.fill`` writes the value a rank-zero parameter holds, not its address."""
    module = retarget(cli.load_authored_ir(f"{OPS / 'fill_scalar.py'}:FillFromParameter"), target)
    runtime = tilefoundry.compile(module, target=target)
    value = torch.tensor(2.5, dtype=torch.float32, device="cuda")
    out = torch.zeros(1, dtype=torch.float32, device="cuda")

    runtime(value, out)
    torch.cuda.synchronize()

    assert torch.equal(out, value.reshape(1))
