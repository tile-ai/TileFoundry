"""The audited multiwindow schedules compose normally lowered position chains."""

import json
import struct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from tests.apple.ane.fixtures.sparse_stride2.position_windows import position_windows
from tilefoundry import analysis
from tilefoundry.schedule import finalize
from tilefoundry_apple.ane.codegen.module import function_image
from tilefoundry_apple.ane.codegen.spatial import compose
from tilefoundry_apple.ane.target import PackedSpatialFacts, Target

FIXTURE = Path(__file__).parents[1] / "fixtures" / "packed_spatial.json"


@pytest.fixture(scope="module")
def windows(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed-spatial")
    inside, outside = struct.pack("<e", 0.125), struct.pack("<e", -0.25)
    weights = {
        "w1": inside * (1280 * 128 * 3), "b1": bytes(2560),
        "w2": inside * (160 * 1280 * 3) + outside * (1120 * 1280 * 3), "b2": bytes(2560),
    }
    images = []
    for index, edge in enumerate(("first", None, "tail")):
        directory = root / str(index)
        directory.mkdir()
        authored = position_windows(directory, 8, edge=edge)
        checked = analysis.check_program(authored, authored.entry_function())
        fn = finalize(analysis.analyze(*checked, analysis=("memory",))).entry_function()
        width = 220 if edge == "tail" else 320
        pos = b"".join(struct.pack("<H", (j + index) % 0x3c00) for j in range(1280 * width))
        images.append(function_image(fn, weights | {"pos": pos}))
    return (images[0], images[1], images[1], images[1], images[2])


def test_packed_spatial_images(windows):
    facts = Target("apple.m2_pro.ane").get_facts(PackedSpatialFacts)
    expected = json.loads(FIXTURE.read_text())
    for profile, fixture in zip(facts.profiles, expected, strict=True):
        group = windows[1:3] if len(profile.windows) == 2 else windows
        image = compose(profile, group)
        assert {
            "tasks": len(image.program.tds),
            "records": image.record_count,
            "input": list(profile.input.shape),
            "output": list(profile.output.shape),
            "zero_tail": profile.zero_tail,
            "td_sha256": sha256(image.program.to_bytes()).hexdigest(),
            "hwx_sha256": sha256(image.to_bytes()).hexdigest(),
        } == fixture
        with pytest.raises(ValueError, match="complete constants and zero tail"):
            replace(image, text_constants=image.text_constants[:-2]).to_bytes()
        if profile.zero_tail:
            at = profile.windows[-1].position_bytes * 8
            invalid = image.text_constants[:at] + b"\x01" + image.text_constants[at + 1:]
            with pytest.raises(ValueError, match="complete constants and zero tail"):
                replace(image, text_constants=invalid).to_bytes()
