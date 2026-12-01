"""Validate multi-surface ANE containers and the local Whisper schedules offline."""

import importlib.util
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

from tilefoundry import cli
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.codegen import hwx, module
from tilefoundry_apple.ane.codegen.hwx import macho, records, relocations


def entry(tmp_path, source):
    path = tmp_path / "program.py"
    path.write_text(source)
    return cli.load_authored_ir(str(path)).entry_function()


def segment_resources(payload):
    offset = macho.HEADER.size
    for _ in range(macho.HEADER.unpack(payload)["command_count"]):
        command = macho.COMMAND.unpack(payload, offset)
        if command["command"] == 4 and command["size"] == records.SEGMENT_RECORD.size:
            return records.SEGMENT_RECORD.unpack(payload, offset)["resources"]
        offset += command["size"]
    raise AssertionError("HWX has no ANE segment record")


def check_slots(image, names):
    payload = image.to_bytes()
    bindings = image.bindings()
    assert tuple(binding.name for binding in bindings) == names
    resources = segment_resources(payload)
    assert resources[:len(names)] == tuple(binding.address for binding in bindings)
    assert resources[len(names)] > resources[len(names) - 1]
    assert not any(resources[len(names) + 1:])
    flags = {first: packet.flags for _, first, packet in relocations.packet_slots(image.program)}
    for reloc in image.relocs:
        assert flags[reloc.word_offset] == isa.io_relocation(names.index(reloc.symbol))
    for reloc in image.coefficient_relocs:
        assert flags[reloc.word_offset] == isa.io_relocation(len(names))


def replace_base(image, register, update):
    tds = image.program.tds
    index = next(index for index, reg, _ in hwx.base_slots(image.program).values() if reg == register)
    td = tds[index]
    packets = tuple(update(packet) if packet.writes[0][0] == register else packet for packet in td.packets)
    return replace(image, program=isa.Program((*tds[:index], replace(td, packets=packets), *tds[index + 1:])))


@pytest.mark.parametrize(("inputs", "outputs"), [(1, 1), (2, 1), (3, 3), (4, 1)])
def test_multislot_kernel_relocation(tmp_path, inputs, outputs):
    input_names = tuple(f"in{index}" for index in range(inputs))
    output_names = tuple(f"out{index}" for index in range(outputs))
    tensor = 'Tensor[(1, 32, 1, 128), "f16"]'
    params = ", ".join(f"{name}: {tensor}" for name in (*input_names, *output_names))
    source = f'''from tilefoundry.dsl import *
from tilefoundry_apple import ane

@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @prim_func(output_count={outputs})
    def forward(w: ConstTensor[(32, 32, 1, 1), "f16"], {params}):
        with Mesh((Topology("engine", 1),), layout=(1,), names=("engine",)) as _engine:
'''
    view = 'dtype="f16", storage="smem", layout=(1, 32, 1, 128), shape=(1, 32, 1, 128)'
    for index, name in enumerate(input_names):
        source += f"            src{index} = T.tensor_view(0, {view})\n"
        source += f"            T.ane.load({name}, src{index})\n"
        if index >= inputs - outputs:
            output = output_names[index - (inputs - outputs)]
            source += f"            dst{index} = T.tensor_view(8192, {view})\n"
            source += f"            T.ane.conv(src{index}, w, dst{index}, nonlinear=T.ane.Nonlinear.GELU)\n"
            source += f"            T.ane.store(dst{index}, {output})\n"
    image = module.function_image(entry(tmp_path, source))
    check_slots(image, (*output_names, *input_names))

    kernel_base = isa.KernelDMA.kernel_dma_src_base_lo.addr
    invalid = replace_base(image, kernel_base, lambda packet: replace(packet, flags=isa.io_relocation(len(image.io) - 1)))
    with pytest.raises(ValueError, match="coefficient relocation flags do not name the kernel segment"):
        invalid.to_bytes()
    src_base = isa.TileDMASrc.tile_dma_src_base_addr_lo.addr
    invalid = replace_base(image, src_base, lambda packet: replace(packet, flags=isa.io_relocation(0)))
    with pytest.raises(ValueError, match="DMA relocation flags do not name"):
        invalid.to_bytes()
    storage = image.io[0].desc.storage_bytes
    invalid = replace_base(image, src_base, lambda packet: replace(packet, writes=((src_base, storage), packet.writes[1])))
    with pytest.raises(ValueError, match="DMA range.*exceeds"):
        invalid.to_bytes()
    if outputs > 1:
        with pytest.raises(ValueError, match="each output must be written by T.ane.store"):
            module.function_image(entry(tmp_path, source.rsplit("T.ane.store", 1)[0].rstrip() + "\n"))


def test_flagged_single_coefficient_base_is_rejected():
    register = isa.KernelDMA.kernel_dma_lut_base.addr
    packet = isa.Packet("run", ((register, 0),), isa.io_relocation(2))
    descriptor = isa.TD((packet,))
    with pytest.raises(ValueError, match="relocation packet flags disagree with its base register"):
        hwx.base_slots(isa.Program((descriptor,)))


@pytest.mark.parametrize("name", ["abcdefg", "abcdefgh", "abcdefghi"])
def test_buffer_reference_name_needs_terminator(tmp_path, name):
    source = f'''from tilefoundry.dsl import *
from tilefoundry_apple import ane

@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @prim_func(output_count=1)
    def forward({name}: Tensor[(1, 32, 1, 128), "f16"], out: Tensor[(1, 32, 1, 128), "f16"]):
        with Mesh((Topology("engine", 1),), layout=(1,), names=("engine",)) as _engine:
            x = T.tensor_view(0, dtype="f16", storage="smem", layout=(1, 32, 1, 128), shape=(1, 32, 1, 128))
            y = T.tensor_view(8192, dtype="f16", storage="smem", layout=(1, 32, 1, 128), shape=(1, 32, 1, 128))
            T.ane.load({name}, x)
            T.ane.unary(x, y)
            T.ane.store(y, out)
'''
    image = module.function_image(entry(tmp_path, source))
    if len(name) == 7:
        assert image.to_bytes()
    else:
        with pytest.raises(ValueError, match="needs a NUL terminator in the 8-byte buffer reference"):
            image.to_bytes()


@pytest.fixture(scope="module")
def layer_programs():
    path = Path(__file__).parents[4] / "examples/whisper_large_v3_turbo-apple/layer/programs.py"
    if not path.exists():
        pytest.skip("local Whisper example is not part of the tracked test corpus")
    spec = importlib.util.spec_from_file_location("whisper_layer_programs", path)
    programs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(programs)
    return programs


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("tiles", [1, 12])
@pytest.mark.parametrize("name", ["attention_inputs", "layer_tail"])
def test_layer_dma_windows(tmp_path, layer_programs, bits, tiles, name):
    programs = layer_programs.build_programs(tokens=128 if tiles == 1 else 1500, palette_bits=bits,
                                             attention_eps=1e-5, ffn_eps=1e-5)
    image = module.function_image(entry(tmp_path, getattr(programs, name)))
    names = ("q", "k", "v", "x") if name == "attention_inputs" else ("out", "a", "x")
    check_slots(image, (*names, "scale", "ln_bias"))
    slots = hwx.base_slots(image.program)
    offsets = defaultdict(list)
    for reloc in image.relocs:
        offsets[reloc.symbol].append(slots[reloc.word_offset][2])
    assert offsets == {**{symbol: list(range(0, 256 * tiles, 256)) for symbol in names},
                       "scale": [0] * tiles, "ln_bias": [0] * tiles}
    kernel = isa.KernelDMA
    weight_tasks = {index for index, reg, _ in slots.values() if reg == kernel.kernel_dma_src_base_lo.addr}
    assert Counter(reloc.coefficient for reloc in image.coefficient_relocs
                   if slots[reloc.word_offset][1] == kernel.kernel_dma_src_base_lo.addr) == {
                       index: tiles for index in range(len(image.coefficients))}
    peak = 0
    for index, td in enumerate(image.program.tds):
        values = td.values()
        intervals = isa.dma.check_l2(values, isa.dma.geometry(values))
        peak = max(peak, *(end for _, _, end in intervals))
        if index in weight_tasks:
            tag = kernel.kernel_dma_coeff_tag
            lane_tag = kernel.kernel_dma_src_coeff_tag[0]
            assert tag.get(values[tag.addr]) == index + 1
            assert lane_tag.get(values[lane_tag.addr]) == index % 256
    assert 0 < peak <= isa.dma.L2_CAPACITY


@pytest.mark.parametrize("override", [{"tokens": 129}, {"palette_bits": 5},
                                       {"attention_eps": float("nan")}, {"ffn_eps": 0}])
def test_layer_invalid_geometry(layer_programs, override):
    with pytest.raises(ValueError, match="expected"):
        layer_programs.build_programs(**({"attention_eps": 1e-5, "ffn_eps": 1e-5} | override))
