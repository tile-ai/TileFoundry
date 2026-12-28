"""A change in mode factorization preserves row-major logical addresses."""

import pytest

from tilefoundry.ir import types
from tilefoundry.ir.hir import tensor


@pytest.mark.parametrize("source_layout,result_layout", [
    (types.Layout((64,), (1,)), types.Layout(((8, 8),), ((8, 1),))),
    (types.Layout(((8, 8),), ((8, 1),)), types.Layout((64,), (1,))),
])
def test_compact_and_factored_bitcast_address_maps_are_identity(source_layout, result_layout):
    assert tensor.address_mapping(source_layout, result_layout, 64, (64,), (64,)) == tuple(range(64))
    assert tensor.address_relation(source_layout, result_layout, (64,), (64,)).is_identity()
