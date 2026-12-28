"""Logical operand extents for one register-fragment MMA instruction."""

import pytest

from tilefoundry.dsl import T
from tilefoundry_nvidia.cuda.ir.tir.nn import wgmma

from ._cute_reference import tv_configs


@pytest.mark.parametrize(
    ("atom", "k"), [(T.cuda.sm80.Mma(), 16), (T.cuda.sm89.Mma(), 32)], ids=["sm80", "sm89"]
)
def test_warp_mma_operand_shapes(atom, k):
    assert atom.operand_shapes() == ((16, 8), (16, k), (k, 8))


def test_wgmma_operand_shapes():
    """Each contraction fragment spans 32 bytes across its element axis."""
    for dtype, form, n in tv_configs():
        atom = T.cuda.sm90.Wgmma(
            n=n, dtype=dtype, form=form, a_major=wgmma.Major.K, b_major=wgmma.Major.K
        )
        k = 256 // dtype.bit_width
        assert atom.operand_shapes() == ((64, n), (64, k), (k, n))
