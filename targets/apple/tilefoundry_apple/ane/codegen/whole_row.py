"""Lower the verified H14 whole-row reduction, affine and projection schedule."""

from dataclasses import dataclass, replace

from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields, intrinsic
from tilefoundry_apple.ane.isa.serialize import Packet, serialize
from tilefoundry_apple.ane.target.facts import WholeRowAttentionFacts

from . import hwx
from .hwx.coefficients import LANE_MEMORY, LANE_PASS_OUTPUTS, MAX_COEFF_LANES
from .hwx.relocations import packet_slots
from .spatial import transpose_bypass

FACTS = WholeRowAttentionFacts()
SCRATCH = 0x10C
SRC = fields.TileDMASrc.tile_dma_src_base_addr_lo.addr
DST = fields.TileDMADst.tile_dma_dst_base_addr_lo.addr
RECORD_COUNT = 360


@dataclass(frozen=True)
class WholeRowAttention(expr.IRMetadata):
    """Select the device-verified H14 W1536 physical schedule for the lowered graph."""

    epsilon: float = FACTS.epsilon


def emit(index, words, slots, *, command=0, log=0, debug=0xFFF800, drams=0, engine=1):
    """Wrap a typed register image with the observed per-stage header controls."""
    hdr = {0x04: command, 0x08: log, 0x10: debug, 0x18: drams, 0x1C: engine}
    return isa.TD(tuple(serialize(words, slots)), tid=index, header=hdr)


def geometry(width, channels, *, height=1):
    return intrinsic.COMMON.pack(win=width, hin=height, cin=channels, wout=width, hout=height, cout=channels,
                         tile_height=height, node_id=0)


def norm_statistics(width):
    return ((width + 16) // 16) * 64


def transpose_input(row, surface):
    channels, width = row.channels, row.width
    pitch = (width * 2 + 63) // 64 * 64
    lanes = 8
    words = transpose_bypass(width, channels, 2)
    words.merge(intrinsic.dma_source(pitch))
    words.merge(intrinsic.dma_result(channels * 2 * lanes, interleave=lanes, hint=15))
    words.update({0x0504: 0x00500172, 0x0530: 0x0050007A | (lanes << 8), 0x050C: 256, 0x0534: channels * 256,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), channels * 256)})
    return emit(0, words, {SRC: surface, DST: SCRATCH}, command=0x73,
                log=8, debug=0x68, engine=0x50001)


def mean_group(index, group, row, count):
    channels, width = row.channels, row.width
    lanes = 8
    # The PE reads the transposed row in four equal parts.
    words = geometry(channels // 4, count, height=4)
    words.merge(intrinsic.COMMON.pack(task_type=fields.TaskType.PE_EW_REDUCE_UNARY, patch_width=9, pe_output_cto_w=1,
                             source_routing=1))
    words.merge(intrinsic.dma_source(channels * 2 * lanes, tag=index, interleave=lanes, hint=0xE1, cache=0xEE,
                           address=group * count * channels * 2, phase=index - 1, row=channels * lanes // 2))
    words.update({0x0504: (lanes << 8) | (0x62 if index == 1 else 0x42),
                  0x0508: norm_statistics(width), 0x050C: channels // 2,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), count * (channels // 2)),
                  0x090C: intrinsic.fp32(1 / channels, "LayerNorm mean scale")})
    if group:
        words[0x0534] = group * count * 2
    return emit(index, words, {SRC: SCRATCH}, command=7, drams=1)


def variance_group(index, group, row, count, epsilon):
    channels, width = row.channels, row.width
    lanes = 8
    words = geometry(channels, count)
    words.merge(intrinsic.COMMON.pack(task_type=fields.TaskType.PE_EW_REDUCE_BINARY, patch_width=9, pe_output_cto_w=1,
                             pe_src1_transpose=1, source_routing=2))
    # PE src1 is the retained mean. Only src2 reads the transposed activation.
    words.update({0x0034: 0x501, 0x1100: 0x10000021, 0x1104: index << 16 | 0x0EE0,
                  0x110C: 0xEE, 0x1128: group * count * channels * 2, 0x112C: 0,
                  0x1134: channels * 2 * lanes, 0x1154: (lanes << 24) | 0x2031,
                  0x051C: norm_statistics(width), 0x0520: 1024,
                  0x0504: 0x01400040 | (lanes << 8),
                  0x0524: count * 1024 + 32, 0x0528: count * 1024, 0x052C: count * 1024,
                  0x0534: norm_statistics(width) // 2 + group * count * 2})
    words.merge(intrinsic.PE.pack(op=fields.PEOp.SUM_SQUARE, nl_mode=fields.PENonlinear.RSQRT, first_source=1, second_source=2,
                         reduction_epsilon=intrinsic.fp16(epsilon, "epsilon"), pre_scale=intrinsic.fp16(1.0, "pre_scale"),
                         final_scale=intrinsic.fp32(1 / channels, "LayerNorm variance scale")))
    if group:
        words[0x0508] = group * count * 2
    td = emit(index, words, {0x1128: SCRATCH}, command=7, drams=1)
    # This Apple profile uses one mask for both DMA hint words and the src2 pitch.
    a, b = td.packets[1:3]
    return replace(td, packets=(td.packets[0], Packet("mask", a.writes + b.writes), *td.packets[3:]))


def normalize_output(index, feature):
    """Normalize with the two L2 statistic vectors and transpose to scratch slab 1."""
    channels, width = feature.channels, feature.width
    row = width * 256
    statistics = norm_statistics(width)
    norm = geometry(channels, width)
    norm.merge(intrinsic.COMMON.pack(task_type=fields.TaskType.PE_GOC, patch_width=7,
                             pe_src2_transpose=1, source_routing=1))
    norm.merge(intrinsic.dma_source(channels * 16, tag=index, interleave=8, hint=0x41, cache=0x4E, phase=15))
    norm.update({0x0504: 0x400842, 0x0508: statistics + row, 0x050C: 256,
                 **dict.fromkeys((0x0510, 0x0514, 0x0518), row), 0x0524: statistics // 2,
                 0x0530: 0x103, 0x0534: statistics, 0x0538: 256,
                 **dict.fromkeys((0x053C, 0x0540, 0x0544), row), 0x0900: 0xC0000})
    transposed = transpose_bypass(channels, width, 0)
    transposed.merge(intrinsic.dma_result(width * 16, tag=index + 1, interleave=8, address=feature.storage_bytes, hint=15))
    transposed.update({0x0504: 0x103, 0x0508: statistics, 0x050C: 256,
                       **dict.fromkeys((0x0510, 0x0514, 0x0518), row), 0x0530: 0x84A,
                       0x0534: statistics + 2 * row})
    return (
        emit(index, norm, {SRC: SCRATCH}, command=0x39, engine=0),
        emit(index + 1, transposed, {DST: SCRATCH}, debug=0, drams=0x7F, engine=0x50001),
    )


def affine_stage(i, row, operand, *, final):
    """Reload one channel vector and round the PE result to fp16 before the next stage."""
    channels, width, span = row.channels, row.width, row.storage_bytes
    vector, plane = channels * 16, channels * 1024
    load = intrinsic.COMMON.pack(win=1, hin=1, cin=channels, wout=1, hout=1, cout=channels, num_groups=1,
                         unicast_en=1, unicast_cin=1, tile_height=1, node_id=1, source_routing=1)
    load.update({0x001C: 0, 0x0038: 0x200001})
    load.merge(intrinsic.NE.pack(op=fields.NEOp.BYPASS, kernel_mode=1, ne_binary_point=intrinsic.NE_BINARY_POINT,
                         arg_output_select=intrinsic.NE_OUTPUT_SELECT, post_scale=intrinsic.fp16(1.0, "post_scale")))
    load.merge(intrinsic.dma_source(64, tag=i))
    load.update({0x0504: 0x100142 if final else 0x142, 0x0508: vector, 0x050C: 16,
                 **dict.fromkeys((0x0510, 0x0514, 0x0518), vector),
                 0x0530: 0x100140 if final else 0x140, 0x0538: 16})
    binary = geometry(width, channels)
    binary.merge(intrinsic.COMMON.pack(task_type=fields.TaskType.PE_EW_BINARY, patch_width=9, source_routing=1))
    binary[0x0034] = 0x10
    binary.merge(intrinsic.PE.pack(op=fields.PEOp.ADD if final else fields.PEOp.MUL, second_source=2))
    binary.merge(intrinsic.dma_source(width * 16, tag=i + 1, interleave=8, hint=0x41, cache=0x4E,
                            address=(2 if final else 1) * span, phase=1))
    binary.merge(intrinsic.dma_result(width * 16, tag=i + 1, interleave=8, address=0 if final else 2 * span,
                          hint=15, control=0x44000000 if final else 0))
    binary.update({0x0504: 0x872, 0x0508: vector, 0x050C: 1024,
                   **dict.fromkeys((0x0510, 0x0514, 0x0518), plane),
                   0x0520: 16, 0x0530: 0x84A, 0x0534: vector + plane})
    return (
        emit(i, load, {SRC: operand}, command=4, drams=1, debug=0, engine=0x50001),
        emit(i + 1, binary, {SRC: SCRATCH, DST: SCRATCH}, command=0x73, drams=1),
    )


def projection(index, i, row, output, start, layout, surface, kernel, *, last):
    """Read interleaved scratch; write a contiguous channel window of one signature output."""
    channels, width = row.channels, row.width
    words = intrinsic.convolution(row, output, index=index, ocg_size=4, coeff_stride=layout.stride,
                          coeff_base=layout.base, palette_bits=6, bias=layout.bias, armed=last,
                          streamed=True, result_base=channels * 256, address=start * output.channel, read_config=False)
    del words[fields.Common.dout.addr], words[fields.Common.kw.addr]
    words.put(fields.Common.win, width)
    words.put(fields.Common.hin, 1)
    words.put(fields.L2.l2_src_channel_stride, intrinsic.l2_units(256))
    words.merge(intrinsic.dma_source(width * 16, tag=index, interleave=8, hint=0x41 if last else 0xE1,
                           cache=0x4E if last else 0xEE, phase=i))
    words.merge(intrinsic.dma_result(output.channel, tag=index, address=start * output.channel))
    words.merge(intrinsic.L2.pack(l2_src_type=fields.L2Access.DMA_READ, l2_src_dma_format=fields.TensorFormatMode.COMPRESSED,
                          l2_src_interleave=8, l2_src_alias_planar_src=i == 0))
    for field in (fields.L2.l2_src_row_stride, fields.L2.l2_src_depth_stride, fields.L2.l2_src_group_stride):
        words.put(field, intrinsic.l2_units(channels * 256))
    slots = {fields.KernelDMA.kernel_dma_src_base_lo.addr: kernel, SRC: SCRATCH, DST: surface}
    return emit(index, words, slots, command=0x49 if start else 0xEA, engine=0x50001,
                log=0x22 if last else 0, debug=0xFFF868 if last else 0xFFF800)


def projection_layouts(row):
    """Split each pointwise projection into the supported coefficient lane spans."""
    base = 0
    bits = expr.DType.f16p6.bit_width
    # Share a channel split across the projections. Reserve bias in every
    # pass when computing the lane capacity, including the bias-free phase.
    pass_bytes = LANE_PASS_OUTPUTS * (row.channels * bits // 8 + row.element_bytes)
    maximum = (LANE_MEMORY - (row.element_bytes << bits)) // pass_bytes * MAX_COEFF_LANES * LANE_PASS_OUTPUTS
    for phase, bias in enumerate((True, True, False)):
        for start in reversed(range(0, row.channels, maximum)):
            count = min(maximum, row.channels - start)
            layout = hwx.CoefficientLayout((count, row.channels, 1, 1), base, bias=bias,
                                           palette_bits=bits, whole_row=True)
            yield phase, start, layout
            base += layout.size


def program(row, io, source, affine, outputs, layouts):
    # The HWX container assigns whole-row surface slots in lexical binding order.
    slots = {name: isa.io_relocation(i) for i, name in enumerate(sorted(binding.name for binding in io))}
    groups = tuple(reversed(range(row.width // FACTS.reduction_tokens)))
    tasks = [transpose_input(row, slots[source])]
    tasks.extend(mean_group(len(tasks), group, row, FACTS.reduction_tokens) for group in groups)
    tasks.extend(variance_group(len(tasks), group, row, FACTS.reduction_tokens, FACTS.epsilon)
                 for group in groups)
    tasks.extend(normalize_output(len(tasks), row))
    for i, operand in enumerate(affine):
        tasks.extend(affine_stage(len(tasks), row, slots[operand], final=i > 0))
    for i, (phase, start, layout) in enumerate(layouts):
        output = isa.TensorDesc.from_shape("f16", (1, layout.shape[0], 1, row.width))
        tasks.append(projection(len(tasks), i, row, output, start, layout, slots[outputs[phase]],
                                isa.io_relocation(len(io)), last=i + 1 == len(layouts)))
    stream = isa.Program(tuple(tasks))
    slots = {flag: name for name, flag in slots.items()}
    bases = hwx.base_slots(stream)
    relocs = tuple(hwx.Reloc(word, slots[packet.flags])
                   for _, word, packet in packet_slots(stream) if word in bases and packet.flags in slots)
    coefficient_relocs = hwx.coefficient_relocations(stream, {
        i: i + len(layouts) - len(tasks) for i in range(len(tasks) - len(layouts), len(tasks))
    })
    return stream, relocs, coefficient_relocs


def image_for(fn, schedule, constants):
    """Bind activation, affine operands and projection pairs in signature order."""
    split = len(fn.params) - fn.output_count
    inputs = tuple(param for param in fn.params[:split] if not param.is_const)
    weights = tuple(p for p in fn.params[:split] if p.is_const and p.type.dtype == expr.DType.f16p6)
    biases = tuple(p for p in fn.params[:split] if p.is_const and p.type.dtype == expr.DType.f16)
    results = fn.params[split:]
    if (fn.target.get_facts(WholeRowAttentionFacts) != FACTS or schedule.epsilon != FACTS.epsilon
            or len(inputs) != 3 or len(results) != 3 or len(weights) != 3 or len(biases) != 3
            or len(fn.params) != len(inputs) + len(results) + len(weights) + len(biases)):
        raise ValueError("whole-row attention needs the verified reduction and projection schedule")
    activation, gain, offset = inputs
    batch, channels, rows, tile = map(expr.static_dim_value, activation.type.shape)
    width = rows * tile
    if (batch != 1 or (channels, width, tile)
            != (FACTS.channels, FACTS.width, FACTS.affine_channel_stride_bytes * 2)):
        raise ValueError("whole-row attention needs verified DMA and reduction geometry")
    row = isa.TensorDesc.from_shape("f16", (batch, channels, 1, width))
    vector = isa.TensorDesc.from_shape("f16", (batch, channels, 1, 1))
    for param, shape, dtype in (
        *((param, (batch, channels, rows, tile), expr.DType.f16) for param in (activation, *results)),
        *((param, (batch, channels, 1, tile), expr.DType.f16) for param in (gain, offset)),
        *((param, (channels, channels, 1, 1), expr.DType.f16p6) for param in weights),
        *((param, (channels,), expr.DType.f16) for param in biases),
    ):
        if tuple(map(expr.static_dim_value, param.type.shape)) != shape or param.type.dtype != dtype:
            raise ValueError(f"whole-row attention: unsupported parameter {param.name!r}")
    if any(param.is_const for param in results):
        raise ValueError("whole-row attention outputs must be nonconstant")
    if constants is None:
        raise ValueError("whole-row attention requires the checkpoint's original six-bit indices")
    # The verified phase starts with the last signature output, then finishes
    # with the unbiased projection. The channel spans follow the lane limit.
    order = (2, 0, 1)
    outputs = tuple(results[i].name for i in order)
    payloads = []
    expected = set()
    for i in order:
        weight, bias = weights[i], biases[i]
        name = weight.name if weight.name in constants else results[i].name
        if name not in constants or bias.name not in constants:
            raise ValueError(f"whole-row attention needs constants for {weight.name!r} and {bias.name!r}")
        expected.update((name, bias.name))
        payloads.append((*constants[name], constants[bias.name]))
    if set(constants) != expected or any(payloads[-1][2]):
        raise ValueError("whole-row attention requires zero bias for the final projection")
    io = tuple(hwx.TensorBinding(param.name, row if param is activation else vector)
               for param in sorted(inputs, key=lambda param: param.name))
    io += tuple(hwx.TensorBinding(name, row) for name in sorted(outputs))
    layouts = tuple(projection_layouts(row))
    blocks = tuple(hwx.coefficients.PaletteWindow(layout, *payloads[phase][:2],
                                                 payloads[phase][2] if layout.bias else b"", start)
                   for phase, start, layout in layouts)
    stream, relocs, coefficient_relocs = program(row, io, activation.name, (gain.name, offset.name), outputs, layouts)
    return hwx.Image(stream, io, relocs, output_count=len(results), scratch_bytes=FACTS.scratch_planes * row.storage_bytes,
                     record_count=RECORD_COUNT, coefficients=blocks, coefficient_relocs=coefficient_relocs, whole_row=True)


def validate(image):
    """Require the analyzed DMA stream and the verified hidden and coefficient ranges."""
    error = "invalid whole-row attention program, DMA range, or coefficient layout"
    inputs, outputs = image.io[:-3], image.io[-3:]
    row = isa.TensorDesc.from_shape("f16", (1, FACTS.channels, 1, FACTS.width))
    vector = isa.TensorDesc.from_shape("f16", (1, row.channels, 1, 1))
    layouts = tuple(projection_layouts(row))
    if (len(inputs) != 3 or image.output_count != 3 or len(image.program.tds) != FACTS.descriptors
            or [b.desc for b in inputs].count(row) != 1 or [b.desc for b in inputs].count(vector) != 2
            or any(b.desc != row for b in outputs)
            or image.record_count != RECORD_COUNT or image.layout != "canonical"
            or image.packed_spatial is not None or image.text_constants or image.format_code not in (None, 0xEA)
            or image.scratch_bytes != FACTS.scratch_planes * row.storage_bytes
            or tuple(block.layout for block in image.coefficients) != tuple(layout for _, _, layout in layouts)):
        raise ValueError(error)
    # Read the operand permutation from the bindings, then validate all words
    # against the same schedule used for emission.
    bases = hwx.base_slots(image.program)
    transfers = {bases[r.word_offset][:2]: r.symbol for r in image.relocs if r.word_offset in bases}
    first = len(image.program.tds) - len(layouts)
    source = transfers.get((0, SRC))
    affine = tuple(transfers.get((i, SRC)) for i in range(first - 4, first, 2))
    projected = tuple(transfers.get((i, DST)) for i in range(first, len(image.program.tds),
                                                           len(layouts) // len(outputs)))
    if (source not in {b.name for b in inputs if b.desc == row}
            or set(affine) != {b.name for b in inputs if b.desc == vector}
            or set(projected) != {b.name for b in outputs}):
        raise ValueError(error)
    stream, relocs, coeff_relocs = program(row, image.io, source, affine, projected, layouts)
    if (image.relocs != relocs or image.coefficient_relocs != coeff_relocs
            or image.program.to_bytes() != stream.to_bytes()):
        raise ValueError(error)
    for block in image.coefficients:
        if not isinstance(block, hwx.coefficients.PaletteWindow):
            raise ValueError("whole-row attention requires validated palette windows")
        block.validate()
