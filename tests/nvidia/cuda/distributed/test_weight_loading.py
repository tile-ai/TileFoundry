"""Two cards, one checkpoint: does each get the shard it is owed.

The judgement is in the twin's own function bodies
(``tests/nvidia/cuda/analysis/tiny_tp_decoder.py``), where the runtime hands one
program its weights. What is left here is the staging a distributed read needs
and the two properties a body cannot see: that a card reads the checkpoint once
rather than once per call, and that a repeated dispatch is handed back the
tensor already held.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tilefoundry import cli, runtime

PROGRAM = Path(__file__).parents[1] / "analysis/tiny_tp_decoder.py"


class _Counted:
    """A resource that records every raw name read through it, prefix and all."""

    def __init__(self, inner, counts: "dict[str, int] | None" = None, prefix: str = "") -> None:
        self.inner, self.prefix = inner, prefix
        self.counts = {} if counts is None else counts

    def load(self, name: str) -> torch.Tensor:
        key = f"{self.prefix}{name}"
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.inner.load(name)

    def release(self, name: str) -> None:
        self.inner.release(name)

    def load_group(self, name: str):
        return self.inner.load_group(name)

    def subtree(self, seg: str) -> "_Counted":
        return _Counted(self.inner.subtree(seg), self.counts, f"{self.prefix}{seg}.")


def test_weight_shard_per_card(card: int, tmp_path_factory) -> None:
    """Each body sees only the shard of its card. Card 0 writes the checkpoint that all read."""
    shared = [str(tmp_path_factory.mktemp("checkpoint"))]
    torch.distributed.broadcast_object_list(shared, src=0)
    program = cli.load_namespace(str(PROGRAM))[0]
    if card == 0:
        cli.load_authored_ir(f"{PROGRAM}:TinyTPDecoderLM").prepare(
            runtime.DictResource({
                "layer.project_weight": program["PROJECT_FULL"],
                "layer.decode_weight": program["DECODE_FULL"],
            }),
            shared[0],
        )
    torch.distributed.barrier()
    reads = _Counted(runtime.SafetensorsResource(shared[0], device="cuda"))
    here = runtime.placement_from_env()
    twin = program["TinyTPDecoderLMTwin"]()
    twin.load(reads, placement=here)

    x, row = torch.zeros(program["R"], program["C"], device=card), torch.zeros(program["R"], device=card)
    first, replicated = twin.forward(x, row, 2)
    again, _ = twin.forward(x, row, 2)

    assert first.to_local(here).device.index == card
    assert replicated.to_local(here).device.index == card
    assert again.to_local(here).data_ptr() == first.to_local(here).data_ptr(), (
        "the second call read the weight again instead of the one it held"
    )
    assert reads.counts == {"layer.project_weight": 1, "layer.decode_weight": 1}
    assert not reads.inner.read_tensors
