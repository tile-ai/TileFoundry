"""One NCCL process group over the cards that torchrun starts."""

import os
from collections.abc import Iterator
from datetime import timedelta

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def card(request: pytest.FixtureRequest) -> Iterator[int]:
    """The card of this process, with the NCCL group of all cards open.

    A card that failed does not close the group. Closing waits for the other cards, which may
    wait for this one, so only its exit lets torchrun stop them.
    """
    rank = os.environ.get("LOCAL_RANK")
    if rank is None:
        pytest.fail(
            "these tests need one process for each card; start them with "
            "`torchrun --nproc-per-node 2 -m pytest tests/*/*/distributed -x -q`"
        )
    device = torch.device("cuda", int(rank))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=40))
    yield device.index
    if not request.session.testsfailed:
        torch.distributed.destroy_process_group()
