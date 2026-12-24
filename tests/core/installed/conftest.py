"""One installation, and commands aimed at it.

Named ``smoke_*.py``, these tests use the wheel environment in ``TF_SMOKE_VENV``.

Subprocesses run from outside the checkout with ``PYTHONPATH`` removed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

_PROBE = """\
import json

import tilefoundry
from tilefoundry.cli import data

models = data.model_catalog()
print(json.dumps({
    "the tilefoundry package": tilefoundry.__file__,
    "spec": str(data.directory("spec")),
    **({"models": str(next(iter(models.values()))[1].parent)} if models else {}),
    "tutorial": str(data.directory("tutorial")),
}))
"""

def _run(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """*argv* to completion, with no ``PYTHONPATH`` for it to read a checkout by."""
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    return subprocess.run(
        [str(part) for part in argv],
        cwd=str(cwd),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="session", autouse=True)
def installation() -> Path:
    """Use the wheel environment supplied by the verification driver."""
    supplied = os.environ.get("TF_SMOKE_VENV")
    if not supplied:
        pytest.fail("Set TF_SMOKE_VENV to an environment with the TileFoundry wheels already installed")
    venv = Path(supplied).resolve()
    if not (venv / "bin" / "tilefoundry").is_file():
        pytest.fail(f"TF_SMOKE_VENV={venv} holds no installed tilefoundry")
    return venv


@pytest.fixture(scope="session")
def shipped(installation: Path, tmp_path_factory) -> dict[str, str]:
    """Where the installation reads each shipped kind from, as it reports it."""
    where = tmp_path_factory.mktemp("probe")
    done = _run([installation / "bin" / "python", "-c", _PROBE], where)
    if done.returncode != 0:
        pytest.fail(f"probing the installation\n{done.stderr}")
    return json.loads(done.stdout)


@pytest.fixture
def mine(tmp_path) -> Path:
    """A two-file model of one's own, which the installation never shipped."""
    home = tmp_path / "mine"
    shutil.copytree(REPO / "tests/core/fixtures/cli/mine", home)
    return home / "runtime_model.py"


def _fixture_path(category: str, name: str) -> Path:
    return REPO / "tests" / "core" / "fixtures" / category / name


@pytest.fixture(scope="module")
def square_twin() -> Path:
    return _fixture_path("placed", "square_twin.py")


@pytest.fixture(scope="module")
def weighted_twin() -> Path:
    return _fixture_path("placed", "weighted_twin.py")


@pytest.fixture(scope="module")
def fused_twin() -> Path:
    return _fixture_path("placed", "fused_twin.py")


@pytest.fixture(scope="module")
def orchestrated_twin() -> Path:
    return _fixture_path("logical", "orchestrated_twin.py")


@pytest.fixture(scope="module")
def nested_twin() -> Path:
    return _fixture_path("placed", "nested_twin.py")


@pytest.fixture(scope="module")
def handwritten_twin() -> Path:
    return _fixture_path("logical", "handwritten_twin.py")


@pytest.fixture(scope="module")
def mislabelled_twin() -> Path:
    return _fixture_path("logical", "mislabelled_twin.py")


@pytest.fixture(scope="module")
def square_cpu() -> Path:
    return _fixture_path("placed", "square_cpu.py")
