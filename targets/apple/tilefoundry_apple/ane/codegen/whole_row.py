"""Emit the H14 whole-row LayerNorm and Q/K/V schedule at its verified geometry."""

from dataclasses import dataclass, replace
from functools import lru_cache

from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields as F, intrinsic as I
from tilefoundry_apple.ane.isa.serialize import Packet, serialize
from tilefoundry_apple.ane.target.facts import WholeRowAttentionFacts

from . import hwx
from .hwx.relocations import packet_slots
from .spatial import transpose_bypass

FACTS = WholeRowAttentionFacts()
C, WIDTH, GROUP = FACTS.channels, FACTS.width, FACTS.reduction_tokens
EPSILON = FACTS.epsilon
SPAN = 2 * C * WIDTH
SCRATCH = 0x10C
SURFACES = {name: isa.io_relocation(i) for i, name in enumerate(("k", "ln_bias", "q", "scale", "v", "x"))}
KERNEL = isa.io_relocation(len(SURFACES))
INPUTS, OUTPUTS = ("x", "scale", "ln_bias"), ("q", "k", "v")
WINDOWS = tuple((role, start, count) for role in ("v", "q", "k") for start, count in ((1024, 256), (0, 1024)))


@dataclass(frozen=True)
class WholeRowAttention(expr.IRMetadata):
    """Select the device-verified H14 W1536 physical schedule for the lowered graph."""

    epsilon: float = EPSILON


def emit(index, words, slots, *, command=0, log=0, debug=0xFFF800, drams=0, engine=1):
    """Wrap a typed register image with the observed per-stage header controls."""
    hdr = {0x04: command, 0x08: log, 0x10: debug, 0x18: drams, 0x1C: engine}
    return isa.TD(tuple(serialize(words, slots)), tid=index, header=hdr)


def source_dma(index, pitch, lanes, *, hint, cache, offset=0, phase=None, row=0):
    words = I.SRC_DMA.pack(tile_dma_src_hint=hint, tile_dma_src_data_set_id=I.DATA_SET_ID,
                          tile_dma_src_user_tag=index, tile_dma_src_cache_hint=cache,
                          tile_dma_src_base_addr_lo=offset, tile_dma_src_base_addr_hi=0,
                          tile_dma_src_format_mode=F.TensorFormatMode.COMPRESSED,
                          tile_dma_src_trunc=I.F16_TRUNC,
                          tile_dma_src_memory_format=F.TensorMemoryFormat.TILED,
                          tile_dma_src_interleave=lanes)
    if pitch:
        words.put(F.TileDMASrc.tile_dma_src_channel_stride, I.dram_units(pitch))
    if row:
        words.put(F.TileDMASrc.tile_dma_src_row_stride, I.dram_units(row))
    if phase is not None:
        words[F.TileDMASrc.tile_dma_src_hint.addr] |= (16 + phase) << 24
    return words


def dest_dma(index, pitch, lanes, *, offset=0, scratch=False, phase=0):
    words = I.DST_DMA.pack(tile_dma_dst_enable=1, tile_dma_dst_hint=15 if scratch else I.DEST_HINT,
                          tile_dma_dst_data_set_id=I.DATA_SET_ID, tile_dma_dst_user_tag=index,
                          tile_dma_dst_fifo_mode=1, tile_dma_dst_base_addr_lo=offset,
                          tile_dma_dst_base_addr_hi=0,
                          tile_dma_dst_channel_stride=I.dram_units(pitch),
                          tile_dma_dst_format_mode=F.TensorFormatMode.COMPRESSED,
                          tile_dma_dst_trunc=I.F16_TRUNC, tile_dma_dst_memory_format=F.TensorMemoryFormat.TILED,
                          tile_dma_dst_zero_pad_first=1, tile_dma_dst_zero_pad_last=1,
                          tile_dma_dst_interleave=lanes)
    words[F.TileDMADst.tile_dma_dst_enable.addr] |= phase
    return words


def geometry(width, channels, *, height=1):
    return I.COMMON.pack(win=width, hin=height, cin=channels, wout=width, hout=height, cout=channels,
                         tile_height=height, node_id=0)


def norm_statistics(width):
    return ((width + 16) // 16) * 64


def transpose_input(width):
    pitch = (width * 2 + 63) // 64 * 64
    lanes = 8
    words = transpose_bypass(width, C, 2)
    words.merge(source_dma(0, pitch, 1, hint=0x21, cache=0xCE))
    words.merge(dest_dma(0, C * 2 * lanes, lanes, scratch=True))
    words.update({0x0504: 0x00500172, 0x0530: 0x0050007A | (lanes << 8), 0x050C: 256, 0x0534: C * 256,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), C * 256)})
    return emit(0, words, {0x1110: SURFACES["x"], 0x1508: SCRATCH}, command=0x73,
                log=8, debug=0x68, engine=0x50001)


def mean_group(index, group, width):
    count = GROUP
    lanes = 8
    # Four parts of 320 fp16 share the transposed row.
    words = geometry(C // 4, count, height=4)
    words.merge(I.COMMON.pack(task_type=F.TaskType.PE_EW_REDUCE_UNARY, patch_width=9, pe_output_cto_w=1,
                             source_routing=1))
    words.merge(source_dma(index, C * 2 * lanes, lanes, hint=0xE1, cache=0xEE,
                           offset=group * GROUP * C * 2, phase=index - 1, row=C * lanes // 2))
    words.update({0x0504: (lanes << 8) | (0x62 if index == 1 else 0x42),
                  0x0508: norm_statistics(width), 0x050C: C // 2,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), count * (C // 2)),
                  0x090C: I.fp32(1 / C, "LayerNorm mean scale")})
    if group:
        words[0x0534] = group * GROUP * 2
    return emit(index, words, {0x1110: SCRATCH}, command=7, drams=1)


def variance_group(index, group, width, epsilon):
    count = GROUP
    lanes = 8
    words = geometry(C, count)
    words.merge(I.COMMON.pack(task_type=F.TaskType.PE_EW_REDUCE_BINARY, patch_width=9, pe_output_cto_w=1,
                             pe_src1_transpose=1, source_routing=2))
    # PE src1 is the retained mean. Only src2 reads the transposed activation.
    words.update({0x0034: 0x501, 0x1100: 0x10000021, 0x1104: index << 16 | 0x0EE0,
                  0x110C: 0xEE, 0x1128: group * GROUP * C * 2, 0x112C: 0,
                  0x1134: C * 2 * lanes, 0x1154: (lanes << 24) | 0x2031,
                  0x051C: norm_statistics(width), 0x0520: 1024,
                  0x0504: 0x01400040 | (lanes << 8),
                  0x0524: count * 1024 + 32, 0x0528: count * 1024, 0x052C: count * 1024,
                  0x0534: norm_statistics(width) // 2 + group * GROUP * 2})
    words.merge(I.PE.pack(op=F.PEOp.SUM_SQUARE, nl_mode=F.PENonlinear.RSQRT, first_source=1, second_source=2,
                         reduction_epsilon=I.fp16(epsilon, "epsilon"), pre_scale=I.fp16(1.0, "pre_scale"),
                         final_scale=I.fp32(1 / C, "LayerNorm variance scale")))
    if group:
        words[0x0508] = group * GROUP * 2
    td = emit(index, words, {0x1128: SCRATCH}, command=7, drams=1)
    # This Apple profile uses one mask for both DMA hint words and the src2 pitch.
    a, b = td.packets[1:3]
    return replace(td, packets=(td.packets[0], Packet("mask", a.writes + b.writes), *td.packets[3:]))


def normalize_output():
    """Normalize with the two L2 statistic vectors and transpose to scratch slab 1."""
    row = WIDTH * 256
    statistics = norm_statistics(WIDTH)
    norm = geometry(C, WIDTH)
    norm.merge(I.COMMON.pack(task_type=F.TaskType.PE_GOC, patch_width=7,
                             pe_src2_transpose=1, source_routing=1))
    norm.merge(source_dma(17, C * 16, 8, hint=0x41, cache=0x4E, phase=15))
    norm.update({0x0504: 0x400842, 0x0508: statistics + row, 0x050C: 256,
                 **dict.fromkeys((0x0510, 0x0514, 0x0518), row), 0x0524: statistics // 2,
                 0x0530: 0x103, 0x0534: statistics, 0x0538: 256,
                 **dict.fromkeys((0x053C, 0x0540, 0x0544), row), 0x0900: 0xC0000})
    transposed = transpose_bypass(C, WIDTH, 0)
    transposed.merge(dest_dma(18, WIDTH * 16, 8, offset=SPAN, scratch=True))
    transposed.update({0x0504: 0x103, 0x0508: statistics, 0x050C: 256,
                       **dict.fromkeys((0x0510, 0x0514, 0x0518), row), 0x0530: 0x84A,
                       0x0534: statistics + 2 * row})
    return (
        emit(17, norm, {0x1110: SCRATCH}, command=0x39, engine=0),
        emit(18, transposed, {0x1508: SCRATCH}, debug=0, drams=0x7F, engine=0x50001),
    )


def affine_stage(final):
    """Reload one C-vector and round the PE result to fp16 before the next stage."""
    i = 21 if final else 19
    vector, plane = C * 16, C * 1024
    load = I.COMMON.pack(win=1, hin=1, cin=C, wout=1, hout=1, cout=C, num_groups=1,
                         unicast_en=1, unicast_cin=1, tile_height=1, node_id=1, source_routing=1)
    load.update({0x001C: 0, 0x0038: 0x200001})
    load.merge(I.NE.pack(op=F.NEOp.BYPASS, kernel_mode=1, ne_binary_point=I.NE_BINARY_POINT,
                         arg_output_select=I.NE_OUTPUT_SELECT, post_scale=I.fp16(1.0, "post_scale")))
    load.merge(source_dma(i, 64, 1, hint=0x21, cache=0xCE))
    load.update({0x0504: 0x100142 if final else 0x142, 0x0508: vector, 0x050C: 16,
                 **dict.fromkeys((0x0510, 0x0514, 0x0518), vector),
                 0x0530: 0x100140 if final else 0x140, 0x0538: 16})
    binary = geometry(WIDTH, C)
    binary.merge(I.COMMON.pack(task_type=F.TaskType.PE_EW_BINARY, patch_width=9, source_routing=1))
    binary[0x0034] = 0x10
    binary.merge(I.PE.pack(op=F.PEOp.ADD if final else F.PEOp.MUL, second_source=2))
    binary.merge(source_dma(i + 1, WIDTH * 16, 8, hint=0x41, cache=0x4E,
                            offset=(2 if final else 1) * SPAN, phase=1))
    binary.merge(dest_dma(i + 1, WIDTH * 16, 8, offset=0 if final else 2 * SPAN,
                          scratch=True, phase=0x44000000 if final else 0))
    binary.update({0x0504: 0x872, 0x0508: vector, 0x050C: 1024,
                   **dict.fromkeys((0x0510, 0x0514, 0x0518), plane),
                   0x0520: 16, 0x0530: 0x84A, 0x0534: vector + plane})
    operand = SURFACES["ln_bias" if final else "scale"]
    return (
        emit(i, load, {0x1110: operand}, command=4, drams=1, debug=0, engine=0x50001),
        emit(i + 1, binary, {0x1110: SCRATCH, 0x1508: SCRATCH}, command=0x73, drams=1),
    )


def projection(i, role, start, layout):
    """Read interleaved scratch; write a contiguous channel window of one signature output."""
    index = i + 23
    first, last = i == 0, i == len(WINDOWS) - 1
    dst = isa.TensorDesc.from_shape("f16", (1, layout.shape[0], 1, WIDTH))
    words = I.convolution(ROW, dst, index=index, ocg_size=4, coeff_stride=layout.stride,
                          coeff_base=layout.base, palette_bits=6, bias=layout.bias, armed=last,
                          streamed=True, result_base=C * 256, address=start * dst.channel, read_config=False)
    del words[F.Common.dout.addr], words[F.Common.kw.addr]
    words.put(F.Common.win, WIDTH)
    words.put(F.Common.hin, 1)
    words.put(F.L2.l2_src_channel_stride, I.l2_units(256))
    words.merge(source_dma(index, WIDTH * 16, 8, hint=0x41 if last else 0xE1,
                           cache=0x4E if last else 0xEE, phase=i))
    words.merge(dest_dma(index, dst.channel, 1, offset=start * dst.channel))
    words.merge(I.L2.pack(l2_src_type=F.L2Access.DMA_READ, l2_src_dma_format=F.TensorFormatMode.COMPRESSED,
                          l2_src_interleave=8, l2_src_alias_planar_src=first))
    for field in (F.L2.l2_src_row_stride, F.L2.l2_src_depth_stride, F.L2.l2_src_group_stride):
        words.put(field, I.l2_units(C * 256))
    slots = {F.KernelDMA.kernel_dma_src_base_lo.addr: KERNEL, 0x1110: SCRATCH, 0x1508: SURFACES[role]}
    return emit(index, words, slots, command=0x49 if start else 0xEA, engine=0x50001,
                log=0x22 if last else 0, debug=0xFFF868 if last else 0xFFF800)


ROW = isa.TensorDesc.from_shape("f16", (1, C, 1, WIDTH))
VECTOR = isa.TensorDesc.from_shape("f16", (1, C, 1, 1))
IO = tuple(hwx.TensorBinding(name, VECTOR if name in ("scale", "ln_bias") else ROW)
           for name in (*sorted(INPUTS), *sorted(OUTPUTS)))


@lru_cache(maxsize=1)
def layouts():
    blocks = []
    base = 0
    for role, _, count in WINDOWS:
        layout = hwx.CoefficientLayout((count, C, 1, 1), base, bias=role != "k", palette_bits=6,
                                       whole_row=True)
        blocks.append(layout)
        base += layout.size
    return tuple(blocks)


def program():
    groups = tuple(reversed(range(WIDTH // GROUP)))
    return isa.Program((
        transpose_input(WIDTH),
        *(mean_group(i, group, WIDTH) for i, group in enumerate(groups, 1)),
        *(variance_group(i, group, WIDTH, EPSILON) for i, group in enumerate(groups, 9)),
        *normalize_output(), *affine_stage(False), *affine_stage(True),
        *(projection(i, role, start, layout)
          for i, ((role, start, _), layout) in enumerate(zip(WINDOWS, layouts(), strict=True))),
    ))


@lru_cache(maxsize=1)
def bindings():
    stream = program()
    slots = hwx.base_slots(stream)
    surfaces = {flag: name for name, flag in SURFACES.items()}
    relocs = tuple(
        hwx.Reloc(word, surfaces[packet.flags])
        for _, word, packet in packet_slots(stream) if word in slots and packet.flags in surfaces
    )
    return relocs, hwx.coefficient_relocations(stream, {23 + i: i for i in range(len(WINDOWS))})


def image_for(fn, schedule, constants):
    """Emit from the lowered schedule using six blocks of the source tensor palettes."""
    params = {p.name: p for p in fn.params}
    expected = (*INPUTS, *(name for role in OUTPUTS for name in (f"w_{role}", f"b_{role}")), *OUTPUTS)
    if (fn.target.get_facts(WholeRowAttentionFacts) != FACTS
            or schedule.epsilon != EPSILON or fn.output_count != len(OUTPUTS)
            or set(params) != set(expected)):
        raise ValueError("whole-row attention needs the verified q/k/v schedule and epsilon")
    for name, param in params.items():
        weight = name.startswith("w_")
        bias = name.startswith("b_")
        shape = ((C, C, 1, 1) if weight else (C,) if bias else
                 (1, C, 1, 128) if name in ("scale", "ln_bias") else (1, C, 12, 128))
        if (tuple(map(expr.static_dim_value, param.type.shape)) != shape
                or param.type.dtype != (expr.DType.f16p6 if weight else expr.DType.f16)
                or bool(param.is_const) != (weight or bias)):
            raise ValueError(f"whole-row attention: unsupported parameter {name!r}")
    if constants is None:
        raise ValueError("whole-row attention requires the checkpoint's original six-bit indices")
    if set(constants) != {"q", "k", "v", "b_q", "b_k", "b_v"} or any(constants["b_k"]):
        raise ValueError("whole-row attention uses Q/V bias and no K bias")
    blocks = tuple(
        hwx.coefficients.PaletteWindow(layout, *constants[role], constants[f"b_{role}"] if layout.bias else b"", start)
        for (role, start, _), layout in zip(WINDOWS, layouts(), strict=True)
    )
    relocs, coeff_relocs = bindings()
    return hwx.Image(program(), IO, relocs, output_count=len(OUTPUTS), scratch_bytes=FACTS.scratch_planes * SPAN,
                     record_count=360, coefficients=blocks, coefficient_relocs=coeff_relocs, whole_row=True)


def validate(image):
    """Require the analyzed DMA stream, all three scratch slabs and exact coefficient spans."""
    relocs, coeff_relocs = bindings()
    if (image.io != IO or image.output_count != len(OUTPUTS) or image.record_count != 360
            or image.layout != "canonical" or image.packed_spatial is not None
            or image.text_constants or image.format_code not in (None, 0xEA)
            or image.scratch_bytes != FACTS.scratch_planes * SPAN or image.relocs != relocs
            or image.coefficient_relocs != coeff_relocs or image.program.to_bytes() != program().to_bytes()
            or tuple(block.layout for block in image.coefficients) != layouts()):
        raise ValueError("invalid whole-row attention program, DMA range, or coefficient layout")
    for block in image.coefficients:
        if not isinstance(block, hwx.coefficients.PaletteWindow):
            raise ValueError("whole-row attention requires validated palette windows")
        block.validate()
