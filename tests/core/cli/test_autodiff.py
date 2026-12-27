"""Autodiff command argument handling, before any program is loaded."""

import pytest

from tilefoundry import cli


def test_missing_wrt_is_a_usage_error(capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["autodiff", "unused.py"])
    assert stopped.value.code == 2
    assert "--wrt" in capsys.readouterr().err
