"""Palette descriptors state the index width and the underlying float type."""

import pytest

from tilefoundry.ir import expr


@pytest.mark.parametrize("width", (4, 6, 8))
def test_palette_dtype_contract(width):
    dtype = expr.DType.from_name(f"f16p{width}")
    assert isinstance(dtype, expr.PaletteDType)
    assert dtype is expr.DType.from_name(f"f16p{width}")
    assert (dtype.bit_width, dtype.exponent_bits, dtype.mantissa_bits) == (width, 5, 10)
    assert dtype.value_dtype is expr.DType.f16
