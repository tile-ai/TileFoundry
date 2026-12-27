"""Installed command fixtures and authored NVIDIA source paths."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.core.installed.conftest import (
    REPO,
    installation,
    shipped,
    square_cpu,
)


@pytest.fixture
def cmine() -> Path:
    """The corpus' unplaced matmul followed by RMS norm."""
    return REPO / "tests" / "nvidia" / "cuda" / "fixtures" / "logical" / "matmul_rms_norm.py"


@pytest.fixture
def siblings(tmp_path) -> Callable[[str, str], Path]:
    """Write a model and, beside it, a module that imports it and prints."""

    def write(directory: str, name: str) -> Path:
        home = tmp_path / directory
        source = REPO / "tests/nvidia/cuda/fixtures/cli/siblings" / name
        shutil.copytree(source, home)
        return home / "runtime_model.py"

    return write


@pytest.fixture(scope="module")
def mesh_slice_start() -> Path:
    return Path(__file__).parents[1] / "analysis/mesh_slice_start.py"


@pytest.fixture(scope="module")
def dynamic_trip_count() -> Path:
    return Path(__file__).parents[1] / "analysis/dynamic_trip_count.py"


@pytest.fixture(scope="module")
def derived_prefill() -> Path:
    return Path(__file__).parents[1] / "analysis/derived_prefill.py"


@pytest.fixture
def cwide() -> Path:
    return Path(__file__).parents[1] / "analysis/square_cuda.py"


@pytest.fixture(scope="module")
def leaf_weights() -> Path:
    return Path(__file__).parents[1] / "analysis/leaf_weights.py"


@pytest.fixture(scope="module")
def hir_composition() -> Path:
    return _fixture_path("logical", "hir_composition.py")


@pytest.fixture(scope="module")
def specialize_through_call() -> Path:
    return Path(__file__).parents[1] / "analysis/specialize_through_call.py"


def _fixture_path(category: str, name: str) -> Path:
    return Path(__file__).parents[1] / "fixtures" / category / name
