"""CUDA operand alignment facts for layout, instruction and storage inputs."""

import pytest

from tilefoundry import target
from tilefoundry.ir import expr, tir, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda.ir.tir import memory, nn

_WGMMA = nn.TiledMma(
    atom=nn.Wgmma(
        n=64,
        dtype=expr.DType.bf16,
        form=nn.Form.SS,
        a_major=nn.wgmma.Major.K,
        b_major=nn.wgmma.Major.K,
    )
)


@pytest.mark.parametrize(
    "op,operand,alignments",
    (
        (memory.CopyAsyncTensor(), "dst", (128, 128, 1024)),
        (memory.CopyAsyncTensorTx(), "dst", (128, 128, 1024)),
        (memory.CopyAsyncTensorTx(), "barrier", (1, 1, 1)),
        (memory.CopyReduceAsyncTensor(), "src", (128, 128, 1024)),
        (_WGMMA, "lhs", (16, 16, 1024)),
        (_WGMMA, "rhs", (16, 16, 1024)),
        (_WGMMA, "acc", (1, 1, 1)),
        (memory.CopyAsyncBulk(), "dst", (16, 16, 16)),
        (memory.CopyAsyncBulk(), "barrier", (1, 1, 1)),
        (tir.memory.Copy(), "dst", (1, 1, 1)),
    ),
)
@pytest.mark.parametrize("swizzle_index", range(3))
def test_instruction_alignment_depends_on_operand_memory(op, operand, alignments, swizzle_index):
    layout = types.Layout((64, 64))
    swizzle = (None, types.Swizzle(0, 3, 3), types.Swizzle(3, 3, 3))[swizzle_index]
    if swizzle is not None:
        layout = types.ComposedLayout(swizzle, 0, layout)
    for storage in (expr.StorageKind.SMEM, expr.StorageKind.GMEM, expr.StorageKind.RMEM):
        held = types.TensorType((64, 64), expr.DType.bf16, layout, storage)
        query = target.AlignmentQuery(op, operand, held)
        actual = cuda.Target("nvidia.h200_sxm").get_facts(target.AddressAlignmentFacts, query)
        assert actual.bytes == (
            alignments[swizzle_index] if storage is expr.StorageKind.SMEM else 1
        )
