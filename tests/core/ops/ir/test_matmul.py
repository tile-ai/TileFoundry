"""MatMul API cases outside the authored program surface."""

from dataclasses import replace

import pytest

from tilefoundry.interfaces import cost, typeinfer
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import nn


def _call(op: nn.MatMul, lhs: types.TensorType, rhs: types.TensorType) -> expr.Call:
    args = (expr.Var("lhs", type=lhs), expr.Var("rhs", type=rhs))
    return expr.Call(target=op, args=args, type=lhs)


@pytest.mark.parametrize("attribute", ("a_layout", "b_layout"))
def test_matmul_rejects_invalid_layout(attribute):
    """DSL Literal validation rejects these before the API's matmul_axes check."""
    with pytest.raises(expr.VerifyError, match=f"{attribute} must be"):
        call = _call(
            nn.MatMul(**{attribute: "bad"}),
            types.TensorType.from_shape((2, 3), expr.DType.f32),
            types.TensorType.from_shape((4, 3), expr.DType.f32),
        )
        typeinfer.inference_type(call)


def test_matmul_rejects_unknown_output_dtype():
    """hir.md: MatMul resolves a stated dtype name at construction."""
    with pytest.raises(ValueError, match="DType: unknown value 'f99'"):
        nn.MatMul(out_dtype="f99")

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
    call = _call(op, lhs, rhs)
    output = typeinfer.inference_type(call)
    assert output == types.TensorType.from_shape((2, 4), expr.DType.f32)

    call = replace(call, type=output)
    value = cost.Visitor().visit_Call(call, context)
    assert value.flops == {expr.DType.f32: 2 * 2 * 3 * 4}
    assert not value.service
    assert value.traffic == (
        cost.TrafficBytes(read=2 * 3 * 4),
        cost.TrafficBytes(read=4 * 3 * 4),
        cost.TrafficBytes(write=2 * 4 * 4),
    )
