"""MatMul API cases outside the authored program surface."""

import pytest

from tests.core.ops.ir._support import infer_call
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import nn


@pytest.mark.parametrize("attribute", ("a_layout", "b_layout"))
def test_matmul_rejects_invalid_layout(attribute):
    """DSL Literal validation rejects these before the API's matmul_axes check."""
    with pytest.raises(ValueError, match=f"{attribute} must be"):
        infer_call(
            nn.MatMul(**{attribute: "bad"}),
            types.TensorType.from_shape((2, 3), expr.DType.f32),
            types.TensorType.from_shape((4, 3), expr.DType.f32),
        )


def test_matmul_rejects_unknown_output_dtype():
    """hir.md: MatMul resolves a stated dtype name at construction."""
    with pytest.raises(ValueError, match="DType: unknown value 'f99'"):
        nn.MatMul(out_dtype="f99")


def test_on_chip_without_a_target_is_undecided():
    """core-ir.md §Target inheritance: a root DSL Module cannot omit its target."""
    actual = infer_call(
        nn.MatMul(out_dtype="f32"),
        types.TensorType.from_shape((64, 16), expr.DType.bf16, "smem"),
        types.TensorType.from_shape((16, 32), expr.DType.bf16, "smem"),
    )
    assert actual == types.TensorType.from_shape((64, 32), expr.DType.f32, "umat")
