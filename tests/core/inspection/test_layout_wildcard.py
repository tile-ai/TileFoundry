"""The wildcard marker uses the authored spelling in Python representations."""

from tilefoundry.ir import clause


def test_layout_wildcard_repr():
    assert repr(clause.LAYOUT_WILDCARD) == "_"
