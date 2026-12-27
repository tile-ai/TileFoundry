"""Excluded text is checked between positive matches, including a tail without a newline."""

import pytest

from tests._filecheck import check


@pytest.mark.parametrize(
    "directives,text,status",
    [
        ("CHECK-NOT: item\nCHECK: item\nCHECK-NOT: item\n", "item\n", 0),
        ("CHECK-NOT: item\nCHECK: item\nCHECK-NOT: item\n", "item\nitem\n", 1),
        ("CHECK-NOT: item\nCHECK: item\nCHECK-NOT: item\n", "item\nitem", 1),
        ("CHECK-NOT: item\nCHECK-COUNT-2: item\nCHECK-NOT: item\n", "item\nitem\n", 0),
        ("CHECK: first\nCHECK-NOT: bad\nCHECK: last\n", "first\nbad\nlast\n", 1),
        ("CHECK: first\nCHECK-NOT: last\nCHECK-NEXT: last\n", "first\nlast\n", 0),
        ("CHECK: first\nCHECK-NOT: last\nCHECK-SAME: last\n", "first last\n", 0),
        ("CHECK: item\nCHECK-NOT: bad\n", "item\nbad", 1),
    ],
)
def test_exclusion_boundaries(tmp_path, directives, text, status):
    path = tmp_path / "checks.txt"
    path.write_text(directives)
    assert check([str(path)], text) == status


def test_full_line_exclusions_keep_the_positive_boundary(tmp_path):
    path = tmp_path / "checks.txt"
    path.write_text("CHECK-NOT: item\nCHECK: item\nCHECK-NOT: item\n")
    assert check([str(path), "--match-full-lines"], "item\n") == 0
