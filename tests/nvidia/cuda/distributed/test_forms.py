"""Each form that addresses the part of a different card reads the same data.

See [tir §2.4](docs/spec/tir.md#24-access-to-the-part-of-a-different-unit).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed._symmetric_memory as symm
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

import tilefoundry
from tilefoundry import cli, runtime

FORMS = Path(__file__).parents[1] / "Inputs/distributed/forms.py"


def test_forms_read_part_of_every_card(card: int) -> None:
    symm.set_backend("NCCL")
    memory = symm.empty(64, 4, dtype=torch.float32, device=f"cuda:{card}")
    handle = symm.rendezvous(memory, torch.distributed.group.WORLD)
    first, own = (handle.get_buffer(rank, memory.shape, memory.dtype) for rank in (0, card))
    starts = torch.tensor(handle.buffer_ptrs, device="cuda")
    distance = (starts[1] - starts[0]) // memory.element_size()
    to_next = (starts[1 - card] - starts[card]) // memory.element_size()

    expected = torch.arange(512, dtype=torch.float32, device="cuda").view(2, 64, 4)
    own.copy_(expected[card])
    torch.cuda.synchronize()
    torch.distributed.barrier()

    entry = tilefoundry.compile(cli.load_authored_ir(f"{FORMS}:Forms"))
    entry.load(runtime.DictResource({}), placement=runtime.placement_from_env())
    a = tilefoundry.ShardTensor.from_dtensor(
        DTensor.from_local(own, DeviceMesh("cuda", [0, 1]), [Shard(0)]), strides=(int(distance),)
    )
    outs = entry(a, first, own, distance, to_next, starts)
    torch.cuda.synchronize()
    torch.distributed.barrier()

    names = [param.name for param in entry.type.output_params]
    assert [name for name, out in zip(names, outs, strict=True) if not torch.equal(out, expected)] == []
