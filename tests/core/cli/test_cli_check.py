"""Target-neutral command-line checks and dimension-binding diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tilefoundry import cli

FIXTURES = Path(__file__).parents[1] / "Inputs"
DISPATCHING = f"{Path(__file__).parents[1] / 'ir' / 'core' / 'Inputs' / 'gqa_decode.py'}:GqaOnline.gqa_online_attend"


@pytest.mark.parametrize(
    ("selector", "dim", "refusal"),
    (
        ("Staged.main", "BT=8", None),
        ("Rooted.main", "BT=8", None),
        ("Staged.main", "BTT=8", "has no dimension named ['BTT']; the dimensions it reaches are BT (stage)"),
        ("DeadScratch.main", "BT=8", "no function it reaches declares a dimension"),
    ),
)
def test_dim_binds_declaring_function(
    selector, dim, refusal, tmp_path, capsys
) -> None:
    """--dim binds a helper's own axis, here or behind a module boundary.

    A name nothing reachable declares is refused with the functions that do
    declare dims; a binding the block dropped declares nothing.
    """
    x = torch.arange(4, dtype=torch.float32)
    torch.save(x, tmp_path / "x.pt")
    torch.save(x, tmp_path / "expected.pt")
    code = cli.main(
        [
            "check",
            f"{FIXTURES / 'logical' / 'callee_dim.py'}:{selector}",
            "--inputs",
            f"files:{tmp_path / 'x.pt'}",
            "--expected",
            str(tmp_path / "expected.pt"),
            "--out",
            "output",
            "--fn",
            "allclose",
            "--atol",
            "1e-6",
            "--rtol",
            "1e-6",
            "--dim",
            dim,
        ]
    )
    captured = capsys.readouterr()
    if refusal is None:
        assert code == 0 and "PASS" in captured.out
    else:
        assert code != 0 and refusal in captured.err
