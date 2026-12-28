"""Process-selected CUDA device handling."""

from __future__ import annotations

import pytest
import torch

from tilefoundry import runtime


def test_bare_cuda_resolves_current_device() -> None:
    if not torch.cuda.is_available():
        assert runtime.resolved_device("cuda") == "cuda"
        return
    assert runtime.resolved_device("cuda") == f"cuda:{torch.cuda.current_device()}"


def test_resolved_device_tracks_set_device() -> None:
    """The resolved device tracks a later `set_device`.

    The resolved device tracks a later `set_device`, so a worker assigned a card
    after import still loads onto that card.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("tracking a later set_device needs a second card to move to")
    original = torch.cuda.current_device()
    try:
        for index in (0, 1):
            torch.cuda.set_device(index)
            assert runtime.resolved_device("cuda") == f"cuda:{index}"
    finally:
        torch.cuda.set_device(original)
