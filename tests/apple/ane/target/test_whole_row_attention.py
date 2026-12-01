"""Check the verified whole-row profile and a complete synthetic 29-TD image."""

import json
import struct
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest

from tilefoundry.ir import core, expr, types
from tilefoundry_apple.ane.codegen import hwx, module
from tilefoundry_apple.ane.codegen.hwx import macho
from tilefoundry_apple.ane.codegen.whole_row import WholeRowAttention
from tilefoundry_apple.ane.target import Target, WholeRowAttentionFacts

FIXTURE = Path(__file__).parents[1] / "fixtures/whole_row_attention.json"


def whole_row_report():
    target = Target("apple.m2_pro.ane")
    facts = target.get_facts(WholeRowAttentionFacts)
    dims = (1, 1280, 12, 128)
    vectors = (1, 1280, 1, 128)
    signature = {
        "x": dims, "scale": vectors, "ln_bias": vectors,
        **{f"w_{role}": (1280, 1280, 1, 1) for role in ("q", "k", "v")},
        **{f"b_{role}": (1280,) for role in ("q", "k", "v")},
        "q": dims, "k": dims, "v": dims,
    }
    params = []
    for name, shape in signature.items():
        dtype = expr.DType.f16p6 if name.startswith("w_") else expr.DType.f16
        type_ = types.TensorType(shape, dtype, None, expr.StorageKind.GMEM)
        params.append(expr.Var(name, annotation=type_, type=type_, is_const=name.startswith(("w_", "b_"))))
    fn = core.PrimFunction("whole_row", tuple(params), core.Sequential(()), 3, target)
    fn.attach_metadata(WholeRowAttention(facts.epsilon))
    palette = struct.pack("<64e", *(i / 32 for i in range(64)))
    indices = bytes((i % 64 for i in range(65536))) * 25
    bias = struct.pack("<1280e", *(i / 512 for i in range(1280)))
    constants = {"q": (palette, indices), "k": (palette, indices), "v": (palette, indices),
                 "b_q": bias, "b_k": bytes(len(bias)), "b_v": bias}
    image = module.function_image(fn, constants)
    raw = image.to_bytes()
    first = macho.HEADER.size + macho.SEGMENT.size
    scratch = macho.SEGMENT.unpack(raw, first)
    section = macho.SECTION.unpack(raw, first + macho.SEGMENT.size)
    expected = {
        "facts": asdict(facts), "td_sha256": sha256(image.program.to_bytes()).hexdigest(),
        "lanes_sha256": sha256(hwx.coefficients.coefficient_section(image.coefficients)).hexdigest(),
        "hwx_sha256": sha256(raw).hexdigest(),
        "scratch": [scratch["address"], section["size"], scratch["file_size"], section["flags"]],
        "relocations": [[r.word_offset, r.coefficient] for r in image.coefficient_relocs],
        "bindings": [binding.name for binding in image.bindings()],
        "request_order": [binding.name for binding in image.io],
    }
    return json.loads(json.dumps(expected)), image


def test_whole_row_image():
    report, image = whole_row_report()
    assert report == json.loads(FIXTURE.read_text())
    with pytest.raises(ValueError, match="DMA range"):
        replace(image, scratch_bytes=image.scratch_bytes - 64).to_bytes()
