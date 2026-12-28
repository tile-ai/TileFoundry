"""Layout derivation from independent affine relations and shard states."""

import isl
import pytest

from tilefoundry import utils
from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import types

_GPU = types.Mesh((types.Topology("gpu", 8),), layout=(8,), names=("g",))


def _access(source: str) -> access.Relation:
    relation = isl.map(source)
    return access.Relation(relation, affine=utils.as_multi_aff(relation))


def test_unsharded_operands_have_no_output_shard() -> None:
    operands = (types.TensorType.from_shape((16, 4)), types.TensorType.from_shape((4, 8)))
    relation = (
        _access("{ [m, n, k] -> [m, k] }"),
        _access("{ [m, n, k] -> [k, n] }"),
        _access("{ [m, n, k] -> [m, n] }"),
    )
    assert typeinfer.derive_output_shard_layout(operands, relation, (16, 8)) is None


def test_a_complete_contraction_broadcasts() -> None:
    layout = types.ShardLayout(types.Layout((16, 4), (4, 1)), (types.Split(1),), _GPU)
    operands = (
        types.TensorType.from_shape((16, 4), layout=layout),
        types.TensorType.from_shape((4, 8)),
    )
    relation = (
        _access("{ [m, n, k] -> [m, k] }"),
        _access("{ [m, n, k] -> [k, n] }"),
        _access("{ [m, n, k] -> [m, n] }"),
    )
    output = typeinfer.derive_output_shard_layout(operands, relation, (16, 8))
    assert output.attrs == (types.Broadcast(),)


def test_a_split_cannot_survive_a_non_projection_output() -> None:
    layout = types.ShardLayout(types.Layout((4, 8), (8, 1)), (types.Split(0),), _GPU)
    operand = types.TensorType.from_shape((4, 8), layout=layout)
    relations = (_access("{ [m, n] -> [m, n] }"), _access("{ [m, n] -> [m + n] }"))
    with pytest.raises(ValueError, match="non-projection output access"):
        typeinfer.derive_output_shard_layout((operand,), relations, (12,))


@pytest.mark.parametrize(
    ("attrs", "reductions"),
    [
        ((types.Partial("sum"), types.Broadcast()), ("sum", None)),
        ((types.Broadcast(), types.Partial("sum")), (None, "sum")),
        ((types.Partial("sum"), types.Partial("max")), ("sum", "max")),
    ],
)
def test_partial_reductions_are_read_per_axis(attrs, reductions) -> None:
    mesh = types.Mesh((types.Topology("gpu", 4),), layout=(2, 2), names=("a", "b"))
    shard = types.ShardLayout(types.Layout((4, 8), (8, 1)), attrs, mesh)
    assert types.partial_reductions_by_axis(shard) == reductions
    assert types.partial_reductions_by_axis(types.TensorType.from_shape((4, 8))) == ()
