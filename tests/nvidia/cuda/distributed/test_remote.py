"""A kernel reads and writes the part of a tensor that the other card holds.

See [shard §7.7](docs/spec/shard.md#77-address-of-the-part-of-each-unit).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed._symmetric_memory as symm
from torch.distributed.tensor import DeviceMesh, DTensor, Replicate, Shard

import tilefoundry
from tilefoundry import cli, runtime

RING = Path(__file__).parents[1] / "Inputs/distributed/ring.py"
ROWS, COLS = 64, 4


def compiled(name: str) -> runtime.CompiledModule:
    entry = tilefoundry.compile(cli.load_authored_ir(f"{RING}:{name}"))
    entry.load(runtime.DictResource({}), placement=runtime.placement_from_env())
    return entry


def meet() -> None:
    """Wait until the kernels of every card are done."""
    torch.cuda.synchronize()
    torch.distributed.barrier()


@pytest.fixture(scope="module")
def mapped(card: int) -> Iterator[tuple[torch.Tensor, int]]:
    """The part of this card in memory that both cards map, and the elements between two parts.

    An offset of 32 bits cannot hold the distance. The handle owns the mapping.
    """
    symm.set_backend("NCCL")
    memory = symm.empty(ROWS, COLS, dtype=torch.float32, device=f"cuda:{card}")
    handle = symm.rendezvous(memory, torch.distributed.group.WORLD)
    distance = (handle.buffer_ptrs[1] - handle.buffer_ptrs[0]) // memory.element_size()
    assert distance > 2**31
    yield handle.get_buffer(card, memory.shape, memory.dtype), distance


def values(card: int) -> torch.Tensor:
    """What *card* holds: no two elements of the two cards are equal."""
    return torch.arange(ROWS * COLS, dtype=torch.float32, device="cuda").view(ROWS, COLS) + 1000 * card


def test_kernel_reads_other_card(card: int, mapped) -> None:
    part, distance = mapped
    part.copy_(values(card))
    meet()
    a = DTensor.from_local(part, DeviceMesh("cuda", [0, 1]), [Shard(0)])
    out = torch.zeros(ROWS, COLS, device="cuda")
    compiled("Pull")(tilefoundry.ShardTensor.from_dtensor(a, strides=(distance,)), out)
    meet()
    assert torch.equal(out, values(1 - card))


def test_kernel_writes_other_card(card: int, mapped) -> None:
    part, distance = mapped
    part.zero_()
    meet()
    out = tilefoundry.ShardTensor.from_dtensor(
        DTensor.from_local(part, DeviceMesh("cuda", [0, 1]), [Shard(0)]), strides=(distance,)
    )
    assert compiled("Push")(values(card), out) is out
    meet()
    assert torch.equal(part, values(1 - card))


def test_kernel_reads_other_card_on_second_mesh_axis(card: int, mapped) -> None:
    part, distance = mapped
    part.copy_(values(card))
    meet()
    a = DTensor.from_local(part, DeviceMesh("cuda", [[0, 1]]), [Shard(0), Shard(1)])
    out = torch.zeros(ROWS, COLS, device="cuda")
    compiled("PullColumns")(tilefoundry.ShardTensor.from_dtensor(a, strides=(0, distance)), out)
    meet()
    assert torch.equal(out, values(1 - card))


def test_call_refuses_another_distribution(card: int, mapped) -> None:
    """A tensor that states no distance, or another split, does not reach the kernel."""
    part, distance = mapped
    mesh = DeviceMesh("cuda", [0, 1])
    entry = compiled("Pull")
    rows = DTensor.from_local(part, mesh, [Shard(0)])
    columns = DTensor.from_local(part, mesh, [Shard(1)])
    out = torch.zeros(ROWS, COLS, device="cuda")
    with pytest.raises(ValueError, match="only a ShardTensor states"):
        entry(part, out)
    with pytest.raises(ValueError, match="parameter 'a' is"):
        entry(tilefoundry.ShardTensor.from_dtensor(columns, strides=(distance,)), out)
    with pytest.raises(ValueError, match="'S' was declared over"):
        entry(tilefoundry.ShardTensor.from_dtensor(rows, strides=(0,)), out)
    with pytest.raises(ValueError, match="its stride is 0"):
        tilefoundry.ShardTensor.from_dtensor(DTensor.from_local(part, mesh, [Replicate()]), strides=(1,))
