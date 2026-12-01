"""Validate multi-surface ANE containers offline."""

from dataclasses import replace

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
