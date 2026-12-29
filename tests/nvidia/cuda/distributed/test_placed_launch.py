"""What a launch is told about which card it is, checked on two of them.

The host places a card and the kernel projects its own rows out of the shard
layout it was given. Which rows come back written is the only thing that says
the id survived the whole way: through the entry's internal argument, the
launch shim, the block's copy of it, and ``unit_id`` inside a tensor view.
"""

from __future__ import annotations

from pathlib import Path

import torch

import tilefoundry
from tilefoundry import cli, runtime


def test_placed_kernel_writes_own_rows(card: int) -> None:
    """Each card writes its own rows and leaves every other card's alone."""
    gpu_placed_rows = Path(__file__).parents[1] / "Inputs/placed/gpu_placed_rows.py"
    constants = cli.load_namespace(str(gpu_placed_rows))[0]
    COLS, ROWS, ROWS_PER_CARD = (constants[name] for name in ("COLS", "ROWS", "ROWS_PER_CARD"))

    compiled = tilefoundry.compile(cli.load_authored_ir(f"{gpu_placed_rows}:GpuPlacedRows"))
    assert tuple(p.topology for p in compiled.type.leading) == ("gpu",)
    compiled.load(runtime.DictResource({}), placement=runtime.placement_from_env())

    source = torch.arange(ROWS * COLS, dtype=torch.float32, device=card).reshape(ROWS, COLS)
    written = torch.zeros_like(source)
    compiled(source, written)
    torch.cuda.synchronize()

    mine = slice(card * ROWS_PER_CARD, (card + 1) * ROWS_PER_CARD)
    assert torch.equal(written[mine], source[mine])
    elsewhere = torch.ones(ROWS, dtype=torch.bool, device=card)
    elsewhere[mine] = False
    assert not written[elsewhere].any(), "wrote rows another card holds"
