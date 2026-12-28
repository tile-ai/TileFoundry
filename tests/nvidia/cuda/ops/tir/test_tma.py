"""Check the element units of a CUDA tensor-map box.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tilefoundry.dsl import ComposedLayout, DType, Layout
from tilefoundry.ir import types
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
