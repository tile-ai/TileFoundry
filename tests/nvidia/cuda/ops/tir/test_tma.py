"""Cover the CUDA staging-copy definition: direction, dtype, shape, and the call.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tilefoundry.dsl import *
from tilefoundry.interfaces import schedule, verify
from tilefoundry.ir import expr, types
from tilefoundry_nvidia.cuda.ir.tir import memory
from tilefoundry_nvidia.cuda.ir.tir.memory import copy_async_tensor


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
    dst = replace(
        src,
        storage=expr.StorageKind.SMEM,
        layout=ComposedLayout(Swizzle(2, 3, 3), offset, Layout((8, 32), (32, 1))),
    )
    operands = tuple(
        expr.Var(name=name, type=type_) for name, type_ in (("src", src), ("dst", dst))
    )
    mesh = Mesh((Topology("thread", 32),), Layout((32,), (1,)))
    if offset == 32:
        with pytest.raises(schedule.RefusalError, match=r"offset.*128") as refusal:
            schedule.check_call(memory.CopyAsyncTensor(), operands, mesh, ctx=verify.Context())
        assert dict(refusal.value.path)["offset"] == offset
    else:
        schedule.check_call(memory.CopyAsyncTensor(), operands, mesh, ctx=verify.Context())
