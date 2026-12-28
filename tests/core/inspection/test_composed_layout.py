"""Address arithmetic for composed layouts."""

import pytest

from tilefoundry.dsl import ComposedLayout, Layout


@pytest.mark.parametrize(
    "outer, offset, addresses",
    (
        (Layout((1, 8)), 0, range(0, 8)),
        (Layout((1, 8)), 8, range(8, 16)),
        (Layout((1, 8), (0, 2)), 0, range(0, 16, 2)),
    ),
    ids=("offset_0", "offset_8", "outer_stride_2"),
)
def test_a_composed_inner_layout_has_its_expected_addresses(outer, offset, addresses) -> None:
    """A composition reads ``offset + outer(c)``."""
    composed = ComposedLayout(Layout((1, 8), (8, 1)), offset, outer)
    assert [composed((0, j)) for j in range(8)] == list(addresses)
