"""Compare lane bytes and complete palettized FFN images without loading the ANE."""

import hashlib
import json
import shutil
import struct
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import tilefoundry
from tilefoundry import analysis, cli, utils
from tilefoundry.schedule import finalize
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.codegen import hwx, module
from tilefoundry_apple.ane.codegen.hwx.validation import validate
from tilefoundry_apple.ane.ir.tir.ne import nonlinear

WINDOWS = {6: (1024, 256), 8: (768, 192)}
LANE_STRIDES = {
    6: (61824,) * 5 + (61632,) * 5,
    8: (62208,) * 6 + (41664,) + (62016,) * 6 + (41536,),
}


@pytest.mark.parametrize(("bits", "prefix"), [(4, "10 f2"), (6, "40 20 fc"), (8, "00 01 02 ff")])
@pytest.mark.parametrize("lut", [b"", bytes(range(128))], ids=["no-lut", "lut"])
def test_palette_bytes(bits, prefix, lut):
    """Check the table, both passes, the last palette index and padding in all lanes."""
    capacity = 1 << bits
    outputs, inputs = 320, 5
    layout = hwx.CoefficientLayout((outputs, inputs, 1, 1), lut=lut, bias=True, palette_bits=bits)
    weights = [index % capacity for index in range(outputs * inputs)]
    weights[:4 * inputs:inputs] = [0, 1, 2, capacity - 1]
    biases = tuple(range(outputs))
    coefficient = hwx.Coefficient(
        layout, struct.pack(f"<{len(weights)}H", *weights), struct.pack(f"<{outputs}H", *biases)
    )
    data = coefficient.pack()
    table = struct.pack(f"<{capacity}H", *range(capacity)).ljust(max(64, 2 * capacity), b"\0")
    header = lut + table
    for lane in range(16):
        expected = bytearray(header)
        for start, count in ((16 * lane, 16), (256 + 4 * lane, 4)):
            channels = range(start, start + count)
            expected.extend(struct.pack(f"<{count}H", *biases[start:start + count]))
            indices = [weights[channel * inputs + tap] for tap in range(inputs) for channel in channels]
            word = sum(index << (bits * position) for position, index in enumerate(indices))
            expected.extend(word.to_bytes(bits * len(indices) // 8, "little"))
        assert data[lane * layout.stride:(lane + 1) * layout.stride] == expected.ljust(layout.stride, b"\0")
    first_weight = len(header) + 32
    assert data[first_weight:first_weight + len(bytes.fromhex(prefix))] == bytes.fromhex(prefix)


def _activation(channels, space):
    shape = (1, channels, 1, 128)
    return f'Tensor[{shape}, "f16", ({shape}, ({channels * 128}, 128, 128, 1)), "{space}"]'


def _ffn_source(bits):
    activation = _activation(1280, "gmem")
    entry = f"palette_ffn_{bits}"
    lines = [f'''from tilefoundry.dsl import *
from tilefoundry_apple import ane

@module(entry="{entry}", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def {entry}(
        x: {activation},
        w1: ConstTensor[(5120, 1280, 1, 1), "f16p{bits}", ((5120, 1280, 1, 1), (1280, 1, 1, 1)), "gmem"],
        b1: ConstTensor[(5120,), "f16", ((5120,), (1,)), "gmem"],
        w2: ConstTensor[(1280, 5120, 1, 1), "f16p{bits}", ((1280, 5120, 1, 1), (5120, 1, 1, 1)), "gmem"],
        b2: ConstTensor[(1280,), "f16", ((1280,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty({_activation(1280, "smem")})), op=T.ane.load())''']
    for layer, (outputs, window, source, dest) in enumerate(
        zip((5120, 1280), WINDOWS[bits], ("xs", "hidden"), ("hidden", "projected"), strict=True), start=1
    ):
        lines.append(f'            {dest} = tf.empty({_activation(outputs, "smem")})')
        nonlinear = "nonlinear=T.ane.Nonlinear.GELU" if layer == 1 else ""
        for start in range(0, outputs, window):
            stop = min(start + window, outputs)
            lines.append(
                f"            result = tf.schedule(({source}, w{layer}[{start}:{stop}, :, :, :], "
                f'tf.empty({_activation(stop - start, "smem")}), b{layer}[{start}:{stop}]), '
                f"op=T.ane.conv({nonlinear}))"
            )
            lines.append(f"            {dest} = tf.insert_slice({dest}, result, (0, {start}, 0, 0))")
    lines.extend((
        f'            z = tf.schedule((projected, xs, tf.empty({_activation(1280, "smem")})), '
        "op=T.ane.binary(kind=BinaryKind.ADD))",
        f"            return tf.schedule((z, tf.empty({activation})), op=T.ane.store())",
    ))
    return "\n".join(lines) + "\n"


def _reject_palette_word(image, address, bad_word):
    index = next(
        index for index, td in enumerate(image.program.tds)
        if any(addr == address for packet in td.packets for addr, _ in packet.writes)
    )
    tds = list(image.program.tds)
    tds[index] = replace(tds[index], packets=tuple(
        replace(packet, writes=tuple((addr, bad_word if addr == address else value) for addr, value in packet.writes))
        for packet in tds[index].packets
    ))
    invalid = replace(image, program=replace(image.program, tds=tuple(tds)))
    with pytest.raises(ValueError, match="palette format disagrees"):
        invalid.to_bytes()


@pytest.mark.parametrize("bits", WINDOWS)
def test_ffn_palette_writer(bits, tmp_path):
    """Check full-size windows against Apple lane sizes and the compiled token's image bytes."""
    path = tmp_path / f"palette_ffn_{bits}.py"
    path.write_text(_ffn_source(bits))
    authored = cli.load_authored_ir(str(path))
    checked = analysis.check_program(authored, authored.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    generator = utils.torch.Generator().manual_seed(60 + bits)
    shapes = {"w1": (5120, 1280, 1, 1), "b1": (5120,), "w2": (1280, 5120, 1, 1), "b2": (1280,)}
    capacity = 1 << bits
    weights = {
        name: (utils.torch.randint(-capacity // 2, capacity // 2, shape, generator=generator)
               .to(utils.torch.float16) / 4096)
        for name, shape in shapes.items()
    }
    constant_bytes = {name: value.numpy().tobytes() for name, value in weights.items()}
    image = module.function_image(lowered.entry_function(), constant_bytes)
    address = isa.NE.kernel_palette_bits.addr
    word = (bits << 4) | 0x6
    assert [td.values()[address] for td in image.program.tds if address in td.values()] == [word] * len(LANE_STRIDES[bits])
    assert tuple(item.layout.stride for item in image.coefficients) == LANE_STRIDES[bits]
    for field_mask in (0x4, 0x20, 0x3):
        _reject_palette_word(image, address, word ^ field_mask)
    payload = image.to_bytes()
    table = struct.pack(f"<{capacity}e", *(value / 4096 for value in range(-capacity // 2, capacity // 2)))
    lut = nonlinear.TABLES[nonlinear.Nonlinear.GELU]
    kernel = hwx.coefficient_offset(payload)
    for index, item in enumerate(image.coefficients):
        head = (lut if index < len(LANE_STRIDES[bits]) // 2 else b"") + table
        for lane in range(16):
            start = kernel + item.layout.base + lane * LANE_STRIDES[bits][index]
            assert payload[start:start + len(head)] == head
    if sys.platform == "darwin" and shutil.which("clang++") is not None:
        compiled = tilefoundry.compile(lowered)
        token = compiled.functions["create"]()
        try:
            for name, value in weights.items():
                compiled.functions["set_weight"](token, name, value)
            assert bytes(compiled.functions["image"](token)) == payload
        finally:
            compiled.functions["destroy"](token)


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_palette_refusals(bits):
    """Refuse overflowing tables and lane memories, and layouts outside the supported scope."""
    capacity = 1 << bits
    layout = hwx.CoefficientLayout((16, capacity + 4, 1, 1), palette_bits=bits)
    values = tuple(range(capacity + 1)) + (0,) * (16 * (capacity + 4) - capacity - 1)
    with pytest.raises(ValueError, match="distinct weights do not fit"):
        hwx.Coefficient(layout, struct.pack(f"<{len(values)}H", *values)).pack()
    with pytest.raises(ValueError, match="coefficient lane.*above 65536"):
        hwx.CoefficientLayout((1280, 4096, 1, 1), bias=True, palette_bits=bits)
    with pytest.raises(ValueError, match="depthwise convolution"):
        hwx.CoefficientLayout((16, 1, 3, 3), depthwise=True, palette_bits=bits)
    if bits in WINDOWS:
        with pytest.raises(ValueError, match="palette over .*not decoded"):
            hwx.CoefficientLayout((16, 16, 3, 3), palette_bits=bits)
    if bits != 8:
        with pytest.raises(ValueError, match="palette over .*not decoded"):
            hwx.CoefficientLayout((16, 3, 1, 1), palette_bits=bits)


@pytest.mark.parametrize("bits", [1, 2])
def test_unencoded_width(bits):
    """Index widths without a writer fail at layout construction."""
    with pytest.raises(ValueError, match="palette over .*not decoded"):
        hwx.CoefficientLayout((16, 16, 1, 1), palette_bits=bits)


def test_apple_streamed_gelu_fixture():
    """Reconstruct Apple's captured register packets and hash every packed coefficient lane."""
    directory = Path(__file__).parents[1] / "fixtures"
    sample = json.loads((directory / "streamed_fc1_gelu.json").read_text())
    authored = cli.load_authored_ir(str(directory / "scheduled/conv_streamed.py"))
    checked = analysis.check_program(authored, authored.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    rng = np.random.default_rng(0)
    palette = (np.sort(rng.standard_normal(64)) / np.sqrt(1280)).astype("<f2")
    weights = palette[rng.integers(0, 64, (5120, 1280, 1, 1))]
    bias = (rng.standard_normal(5120) * 0.02).astype("<f2")
    image = module.function_image(lowered.entry_function(), {"w": weights.tobytes(), "b": bias.tobytes()})
    validate(image)
    assert len(image.program.tds) == 2
    assert len(image.coefficients) == 1
    block, = image.coefficients
    assert block.layout.stride == 308096
    assert hashlib.sha256(block.pack()).hexdigest() == sample["coefficient_sha256"]

    first, td = image.program.tds
    offset = 16 + len(first.to_bytes(16))
    assert hashlib.sha256(td.to_bytes(offset)).hexdigest() == sample["tilefoundry_td_sha256"]
    emitted = dict(write for packet in td.packets for write in packet.writes)
    # The capture uses different L2 bases, a dependent PE source, and implicit
    # unit-window and single-row geometry. The kernel and DMA words match.
    assert emitted[0x0504] == 0x00400100
    assert emitted[0x0510] == 0x50000
    assert emitted[0x0020] == 0x5000A041
    del emitted[0x0020], emitted[0x0510]
    emitted.pop(0x0508, None)
    emitted.update({0x0504: 0x108, 0x0534: 0xA0000})
    expected = bytes.fromhex(sample["td_hex"])
    header_bytes = 8 * 4
    rebuilt = bytearray(expected[:header_bytes])
    seen = set()
    offset = header_bytes
    while offset < len(expected):
        (header,) = struct.unpack_from("<I", expected, offset)
        base = (header & 0x7FFF) * 4
        if header >> 31:
            mask = (header >> 15) & 0xFFFF
            addresses = [base] + [base + 4 * (1 + bit) for bit in range(16) if mask >> bit & 1]
        else:
            addresses = [base + 4 * word for word in range(1 + (header >> 15 & 0x3F))]
        rebuilt += struct.pack("<I", header)
        rebuilt += b"".join(struct.pack("<I", emitted[address]) for address in addresses)
        seen.update(addresses)
        offset += 4 * (1 + len(addresses))
    assert seen == set(emitted)
    assert bytes(rebuilt) == expected

    for address, value in ((0x1900, emitted[0x1900] ^ 0x80), (0x195C, 0)):
        bad_td = replace(td, packets=tuple(
            replace(packet, writes=tuple((addr, value if addr == address else word)
                                         for addr, word in packet.writes))
            for packet in td.packets
        ))
        invalid = replace(image, program=replace(image.program, tds=(image.program.tds[0], bad_td)))
        with pytest.raises(ValueError, match="streamed coefficient DMA word"):
            validate(invalid)
