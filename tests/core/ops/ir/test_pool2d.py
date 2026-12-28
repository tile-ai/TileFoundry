"""Pool2D's raw Python kind contract."""

import pytest

from tests.core.ops.ir._support import infer_call
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import nn


def test_pool_kind_rejects_wrong_python_type():
    """The DSL converts enum strings; only raw IR can retain a wrong Python type."""
    source = types.TensorType.from_shape((1, 32, 16, 16), expr.DType.f32)
    with pytest.raises(expr.VerifyError, match="kind must be PoolKind"):
        infer_call(nn.Pool2D(kernel_size=(2, 2), stride=(2, 2), kind="max"), source)
