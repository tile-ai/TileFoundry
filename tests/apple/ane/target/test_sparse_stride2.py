"""Compare full scheduled-HIR HWX images with the accepted H14 sparse controls."""

import json
import struct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from tests.apple.ane.fixtures.sparse_stride2.position_windows import position_windows
from tests.apple.ane.fixtures.sparse_stride2.scheduled import short_sparse, short_sparse_chain, wide_sparse_chain
from tests.apple.ane.fixtures.sparse_stride2.wide_windows import Program as WideWindows
from tilefoundry import analysis
from tilefoundry.schedule import finalize
from tilefoundry_apple.ane.codegen.module import function_image

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sparse_stride2"
PROVENANCE = json.loads((FIXTURE / "apple_provenance.json").read_text())
CASES = (
    ("fp16_s2", "f16", 0, False, False),
    ("fp16_pad", "f16", 1, False, False),
    ("p6_pad", "f16p6", 1, False, False),
    ("p6_pad_bias", "f16p6", 1, True, False),
    ("p6_pad_bias_gelu", "f16p6", 1, True, True),
)


@pytest.mark.parametrize(("label", "dtype", "padding", "bias", "gelu"), CASES, ids=[item[0] for item in CASES])
def test_apple_sparse_stride2_image(label, dtype, padding, bias, gelu):
    replay = replay_image(short_sparse(dtype, padding, bias, gelu), label, bias)
    if label in ("fp16_s2", "p6_pad_bias_gelu"):
        assert replay == (FIXTURE / f"{label}.hwx").read_bytes()


def test_apple_short_sparse_ne_continuation():
    replay_image(short_sparse_chain(), "chain_short_w66", bias=True)


@pytest.mark.parametrize(("model", "bias_bytes", "records", "descriptor_hash"), [
    (wide_sparse_chain(), 320, 34, "b47366ee93ab1fa34081a5ac7b80e71b69126a4864bab09939e694d31dd93b34"),
    (WideWindows, 2560, 132, "823084a80957b049602c4d1b0763c8133e9a146e08d223122d1680eb1a3be054"),
], ids=("single-window", "eight-windows"))
def test_apple_w641_sparse_ne_continuation(model, bias_bytes, records, descriptor_hash):
    checked = analysis.check_program(model, model.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    inside, outside = struct.pack("<e", 0.125), struct.pack("<e", -0.25)
    w1 = inside * (1280 * 128 * 3)
    # Store the two runs along O, so only the full tensor contains the second value.
    w2 = inside * (160 * 1280 * 3) + outside * ((1280 - 160) * 1280 * 3)
    image = function_image(lowered.entry_function(), {"w1": w1, "w2": w2, "b1": bytes(2560), "b2": bytes(bias_bytes)})
    assert sha256(image.program.to_bytes()).hexdigest() == descriptor_hash
    assert image.record_count == records
    assert all(coefficient.layout.sparse_codebook == (outside + inside).ljust(128, b"\0")
               for coefficient in image.coefficients[1:])
    image.to_bytes()


@pytest.mark.parametrize(("count", "edge", "apple_text", "image_hash"), [
    (2, None, "25c327426f029195bd2672ac42240cb683319dc82e1c83413c46691c3db5c243",
     "ae76b7c5a45d2161a382cdd30d8545d13cc293c303279f04f538ba109b37ccb5"),
    (8, None, "41d4370393f0551773fb07ee24c297235367118a31cf41626714976e18ce711a",
     "397eb1ef4832858fa829687a3edfce922c221a216d169d255c0c2c0f477427fb"),
    (8, "first", "1acae48f8c7359777fdfc929846221eb9fdaa9e8f563453de6f1ada63ce4d742",
     "634400cc6ef5aee64347a6acef520dd382a7f130005ca41b49a4a509db2938b4"),
    (8, "tail", "46fa1b92e59a49d5d395c684bf8972a36d9c6c64e96685fb74c6250b1928a6af",
     "18797c87418b8dacef8f53d829731618f3f313afcb4387ece02760c51fad0d1c"),
], ids=("two", "eight", "first", "tail"))
def test_apple_w320_position_windows(tmp_path, count, edge, apple_text, image_hash):
    model = position_windows(tmp_path, count, edge=edge)
    checked = analysis.check_program(model, model.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    inside, outside = struct.pack("<e", 0.125), struct.pack("<e", -0.25)
    width = 220 if edge == "tail" else 320
    constants = {
        "w1": inside * (1280 * 128 * 3),
        "b1": bytes(2560),
        "w2": inside * (160 * 1280 * 3) + outside * (1120 * 1280 * 3),
        "b2": bytes(2560),
        "pos": b"".join(struct.pack("<H", index % 0x3c00) for index in range(count * 160 * width)),
    }
    image = function_image(lowered.entry_function(), constants)
    assert sha256(image.program.to_bytes()).hexdigest() == apple_text
    assert sha256(image.to_bytes()).hexdigest() == image_hash
    with pytest.raises(ValueError, match="text constants need a verified position chain"):
        replace(image, text_constants=image.text_constants[:-2]).to_bytes()


def replay_image(model, label, bias):
    checked = analysis.check_program(model, model.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    constants = {"w": (FIXTURE / "weights.bin").read_bytes()}
    if bias:
        constants["b"] = (FIXTURE / "bias.bin").read_bytes()
    image = function_image(lowered.entry_function(), constants)
    apple = PROVENANCE[label]
    symbol = apple["kernel_digest"]
    # Apple recorded its compile paths, build banner and kernel symbol in the HWX.
    # Import those strings only. All records, relocations, instructions and lanes
    # are encoded anew by the normal serializer.
    replay = replace(
        image, kernel_digest=tuple(symbol) if isinstance(symbol, list) else symbol,
        source_info=PROVENANCE["source_info"],
        compiler_banner=PROVENANCE["compiler_banner"] + apple["compiler_paths"],
    ).to_bytes()
    assert sha256(replay).hexdigest() == apple["sha256"]
    return replay
