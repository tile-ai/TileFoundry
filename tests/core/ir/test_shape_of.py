"""The public ShapeOf constructor and isolated-node verifier."""

from __future__ import annotations

import pytest

from tilefoundry import verifier
from tilefoundry.ir import core, expr, types


def _x_param() -> expr.Var:
    return expr.Var(
        type=types.TensorType(shape=(4, 8), dtype=expr.DType.f32, layout=None, storage="gmem"), name="x"
    )


def test_shape_of_rejects_negative_axis():
    p = _x_param()
    so = core.ShapeOf(
        type=types.TensorType.from_scalar(dtype=expr.DType.i32, storage=expr.StorageKind.RMEM),
        param=p,
        axis=-1,
    )
    with pytest.raises(expr.VerifyError, match="non-negative"):
        verifier.verify_shape_of(so)


def test_shape_of_rejects_wrong_type():
    p = _x_param()
    so = core.ShapeOf(
        type=types.TensorType(shape=(4,), dtype=expr.DType.i32, layout=None, storage="rmem"),
        param=p,
        axis=0,
    )
    with pytest.raises(expr.VerifyError, match="rank-0 i32"):
        verifier.verify_shape_of(so)


SCALAR = types.TensorType.from_scalar(expr.DType.i64)
N, M = expr.DimVar("N", 1, 64), expr.DimVar("M", 1, 8)


@pytest.mark.parametrize(
    ("param_type", "held"),
    [
        (types.TensorType.from_shape((N,), expr.DType.f32), expr.RangeMetadata(1, 65)),
        (types.TensorType.from_shape((N // M,), expr.DType.f32), None),
        (types.TensorType.from_shape((expr.Var(type=SCALAR, name="n"),), expr.DType.f32), None),
        (types.TupleType((SCALAR, SCALAR)), None),
    ],
    ids=["declared", "symbolic-divisor", "unbounded", "not-a-tensor"],
)
def test_shape_of_carries_the_range_of_its_stated_extent(param_type, held):
    """The range ``dim_range`` gives the stated extent, and none where it gives none or errs."""
    shape_of = core.ShapeOf(param=expr.Var(type=param_type, name="x"), axis=0)
    assert expr.get_metadata(shape_of, expr.RangeMetadata) == held
