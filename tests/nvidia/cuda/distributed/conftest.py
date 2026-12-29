"""One NCCL process group over the cards that torchrun starts."""

import os
from datetime import timedelta

import pytest
import torch


def pytest_runtest_setup() -> None:
    """Open the group of all cards before the first test."""
    if torch.distributed.is_initialized():
        return
    rank = os.environ.get("LOCAL_RANK")
    if rank is None:
        pytest.fail(
            "these tests need one process for each card; start them with "
            "`torchrun --nproc-per-node 2 -m pytest tests/*/*/distributed -x -q`"
        )
    device = torch.device("cuda", int(rank))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=40))


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Close the group when no test failed.

    Closing waits for the other cards, which may wait for a card that failed, so only its
    exit lets torchrun stop them.
    """
    if torch.distributed.is_initialized() and not session.testsfailed:
        torch.distributed.destroy_process_group()


@pytest.fixture
def card() -> int:
    """The card of this process."""
    return torch.cuda.current_device()
