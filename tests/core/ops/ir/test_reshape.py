"""A plain tensor has the same shape in its local view."""

from tilefoundry import core
from tilefoundry.ir import types


def test_local_type_preserves_the_plain_reshape_result():
    output = types.TensorType.from_shape((1, 256, 16, 128))
    assert core.local_type(output).shape == (1, 256, 16, 128)
