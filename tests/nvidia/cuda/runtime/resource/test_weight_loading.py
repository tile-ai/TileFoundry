"""The shard of a weight that one placement reads from a checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tilefoundry import cli, runtime
from tilefoundry.ir import types

PLACED = Path(__file__).parents[2] / "analysis"


@pytest.mark.parametrize("case", ("cyclic", "mesh_order"))
def test_weight_load_reads_noncanonical_axes(tmp_path, case):
    """A split inside an axis, or mesh axes in the other order, still select the right elements."""
    root, size = {"cyclic": ("CyclicSplitWeight", 8), "mesh_order": ("MeshOrderWeight", 32)}[case]
    program = cli.load_authored_ir(f"{PLACED / 'cyclic_split_weight.py'}:{root}")
    twin_type = cli.load_namespace(str(PLACED / "cyclic_split_weight.py"))[0][f"{root}Twin"]
    program.prepare(runtime.DictResource({"weight": torch.arange(size, dtype=torch.float32)}), str(tmp_path))
    twin = twin_type()
    twin.load(runtime.SafetensorsResource(str(tmp_path), device="cpu"), placement=types.Placement({"gpu": 1}))
    expected = {"cyclic": [1.0, 5.0], "mesh_order": [8.0]}[case]
    assert twin.read().to_local(types.Placement({"gpu": 1})).flatten().tolist() == expected
