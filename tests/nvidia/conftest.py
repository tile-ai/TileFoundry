"""CUDA-specific hardware markers and admission."""

import pytest


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "sm89: requires a local CUDA device with compute capability 8.9 or newer")


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip an ``sm89`` test unless the local device has compute capability 8.9 or newer.

    The target ships ``compute_89`` PTX, which newer devices can JIT compile.
    """
    if item.get_closest_marker("sm89") is None:
        return
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("needs a local CUDA device with compute capability 8.9 or newer")
