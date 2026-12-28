"""Split's evaluator value wrapper preserves each result field type."""

import torch

from tests.core.ops.ir._support import infer_call
from tilefoundry import core
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.hir import tensor


def test_split_values_carry_field_types() -> None:
    source_type = utils.make_shard_tensor_type(
        (8, 4),
        dtype=expr.DType.f32,
        storage="rmem",
        mesh=types.Mesh((types.Topology("gpu", 4),), types.Layout((4,), (1,)), ("g",)),
        attrs=(types.Split(0),),
    )
    op = tensor.Split(axis=1, num_splits=2)
    result_type = infer_call(op, source_type)
    handler = evaluator.registry.get(tensor.Split, None)
    assert handler is not None
    result = handler(
        evaluator.EvaluateContext(
            op=op,
            args=(evaluator.TensorValue(core.ShardTensor(source_type, torch.arange(32).reshape(8, 4).float())),),
            result_type=result_type,
        )
    )
    assert isinstance(result, evaluator.TupleValue)
    assert tuple((element.type for element in result.elements)) == result_type.fields
    assert result.type == result_type
