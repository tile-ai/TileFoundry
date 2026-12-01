"""Offline checks for the Whisper encoder's model resources."""

import importlib
import struct
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def quantize(monkeypatch):
    path = Path(__file__).resolve().parents[4] / "examples" / "whisper_large_v3_turbo-apple"
    if not (path / "quantize.py").is_file():
        pytest.skip("local Whisper example is unavailable")
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("quantize")


@pytest.mark.parametrize("bits", [6, 8])
def test_palette_resource_roundtrip(quantize, monkeypatch, tmp_path, bits):
    shape = (1, 5, 1, 1)
    monkeypatch.setattr(quantize, "ROLES", {name: shape[:2] for name in quantize.ROLES})
    ids = [0, (1 << bits) - 1, 17, 42, 33]
    packed = sum(value << (index * bits) for index, value in enumerate(ids))
    stored = np.frombuffer(packed.to_bytes((len(ids) * bits + 7) // 8, "little"), dtype=np.uint8)
    table = np.arange(1 << bits, dtype=np.float16) / 4
    palette = quantize.PaletteWeight(table, quantize.unpack_indices(stored, bits, shape))
    np.testing.assert_array_equal(palette.indices.flatten(), ids)

    for kind, roles in quantize.OPS.items():
        directory = tmp_path / f"{kind}00.mlmodelc"
        (directory / "weights").mkdir(parents=True)
        lines = []
        for role in roles:
            name = quantize.weight_name(0, role)
            bias = "" if role == "k" else "bias = b, "
            lines.append(f" = conv({bias}weight = {name})")
        lines.append("b = const()[offset = tensor<uint64, []>(0)]")
        (directory / "model.mil").write_text("\n".join(lines))
        payload = struct.pack("<IIQQe", 0xDEADBEEF, 1, 2, 24, 1.5)
        (directory / "weights" / "weight.bin").write_bytes(payload)

    model = quantize.ModelWeights({(0, role): palette for role in quantize.ROLES}, tmp_path)
    for (kind, roles), resource in zip(quantize.OPS.items(), quantize.layer_resources(model, 0), strict=True):
        assert set(resource.data) == {f"{kind}_{role}" for kind in ("w", "b") for role in roles}
        for role in roles:
            weight = resource.load(f"w_{role}")
            assert weight.dtype == torch.float16 and tuple(weight.shape) == shape
            np.testing.assert_array_equal(weight.numpy().flatten(), table[ids])
            assert resource.load(f"b_{role}").item() == (0 if role == "k" else 1.5), kind
