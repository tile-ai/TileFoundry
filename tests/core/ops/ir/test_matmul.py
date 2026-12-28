"""MatMul API cases outside the authored program surface."""

from dataclasses import replace

import pytest

from tests.core.ops.ir._support import infer_call, make_call
from tilefoundry.interfaces import cost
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


@pytest.mark.parametrize(
    "context",
    (
        pytest.param(cost.Context(), id="logical"),
        pytest.param(cost.Context(topology="cta", topologies=(types.Topology("cta", 1),)), id="cta"),
    ),
)
def test_matmul_layouts_share_cost_for_default_layout(context):
    op = nn.MatMul()
    lhs = types.TensorType.from_shape((2, 3), expr.DType.f32)
    rhs = types.TensorType.from_shape((3, 4), expr.DType.f32)
    output = infer_call(op, lhs, rhs)
    assert output == types.TensorType.from_shape((2, 4), expr.DType.f32)

    call = replace(make_call(op, (lhs, rhs)), type=output)
    value = cost.Visitor().visit_Call(call, context)
    assert value.flops == {expr.DType.f32: 2 * 2 * 3 * 4}
    assert not value.service
    assert value.traffic == (
        cost.TrafficBytes(read=2 * 3 * 4),
        cost.TrafficBytes(read=4 * 3 * 4),
        cost.TrafficBytes(write=2 * 4 * 4),
    )
