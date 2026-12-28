"""Quant's default storage owners when inference has no target."""

import math

from tests.core.ops.ir._support import infer_call
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.hir import tensor


def test_quant_propagates_outer_split_without_target() -> None:
    shape, split_axis, expected_scale_shape = (4, 256), 0, (4, 2)
    source = utils.make_shard_tensor_type(
        shape,
        expr.DType.bf16,
        mesh=types.Mesh((types.Topology("gpu", 4),), types.Layout((4,), (1,)), ("g",)),
        attrs=(types.Split(split_axis),),
    )
    quantized, scale = infer_call(tensor.Quant(group=128), source).fields
    assert quantized.shape == shape
    assert scale.shape == expected_scale_shape
    for field in (quantized, scale):
        assert isinstance(field.layout, types.ShardLayout)
        assert field.layout is not source.layout
        assert types.split_target_axes(field.layout, field.shape) == (split_axis,)
        assert math.prod(field.layout.layout.shape) == math.prod(field.shape)
