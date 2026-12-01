"""Compose the verified H14 34, 85 and 88 TD spatial position programs."""

from dataclasses import replace
from itertools import accumulate

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields as F, intrinsic as I, position
from tilefoundry_apple.ane.isa.serialize import serialize

from . import header
from .hwx import Image, Reloc, TensorBinding, base_slots, coefficient_relocations
from .hwx.relocations import packet_slots


def ring_headers(left, final):
    """Replay the observed high-bit transitions for the four-slot W320 form."""
    full = position.INTERIOR.dram_word
    phase = full | (3 << 27)
    third = phase | (1 << 29) | (int(not left) << 30)
    fourth = (third & ~(3 << 26)) | (3 << 30)
    released = fourth & ~((1 if left else 3) << 28)
    half = (phase, phase, third, third & ~(3 << 26), fourth)
    return (full >> 1, full, full, *half, released, released | (1 << 26), full, *half,
            0 if final else 3 << 30)


def ring_planes(window, group):
    base, slot = window.middle.l2_extent, window.group.l2_extent
    phase = group % 4
    conv = base + phase * slot
    if group == 7:
        return conv, base + 4 * slot, (base + 5 * slot) % (2**21)
    if phase == 3:
        return conv, base, base + 4 * slot
    src2 = base + (phase + 1) * slot + 64
    return conv, src2, src2 + slot


def transpose_bypass(width, channels, stage):
    return I.splice(
        I.COMMON.pack(win=width, hin=1, cin=channels, wout=width, hout=1, cout=channels, num_groups=1,
                      unicast_en=1, unicast_cin=8, tile_height=1, source_routing=1, task_type=F.TaskType.NE,
                      shift_preferred=bool(stage), shift_minimum=stage == 1, shift_maximum=bool(stage),
                      active_nodes=4, output_transpose=1, fill_lower_nodes_first=1, node_id=1),
        I.NE.pack(op=F.NEOp.BYPASS, kernel_mode=1, ne_binary_point=I.NE_BINARY_POINT,
                  arg_output_select=I.NE_OUTPUT_SELECT, post_scale=I.fp16(1.0, "post_scale")),
    )


def tail_padding(window, zeros, pitch, start, position_base, first_index):
    """Transpose W220, append W36 in the same L2 slab, then transpose to signature D17."""
    channels = window.middle.channels
    plane = window.middle.l2_extent
    chunk = window.group.l2_extent
    target = plane + 8 * chunk
    padded = window.group.width + zeros
    transverse_pitch = channels * 2 + 16
    zeros_pitch = ((zeros * 2 + 15) // 16) * 16
    zero_base = (target + padded * transverse_pitch) % (2**21)
    l2, src, dst = I.L2, I.SRC_DMA, I.DST_DMA
    blocks = []
    for stage, (width, nc) in enumerate(((window.group.width, channels), (zeros, channels), (channels, padded))):
        index = first_index + stage
        words = transpose_bypass(width, nc, stage)
        slots = {}
        if stage == 0:
            words.merge(l2.pack(l2_src_alias_planar_rslt=1, l2_src_interleave=1,
                                l2_src_base_address=I.l2_units(plane),
                                l2_src_channel_stride=I.l2_units(window.group.l2_channel),
                                l2_result_dma_fmt=F.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=I.l2_units(target),
                                l2_result_channel_stride=I.l2_units(transverse_pitch)))
        elif stage == 1:
            row = I.l2_units(zeros_pitch * channels)
            words.merge(l2.pack(l2_src_type=F.L2Access.DMA_READ, l2_src_dma_format=F.TensorFormatMode.COMPRESSED,
                                l2_src_interleave=8, l2_src_base_address=I.l2_units(zero_base),
                                l2_src_channel_stride=I.l2_units(zeros_pitch), l2_src_row_stride=row,
                                l2_src_depth_stride=row, l2_src_group_stride=row,
                                l2_result_dma_fmt=F.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=I.l2_units((target + window.group.width * transverse_pitch) % (2**21)),
                                l2_result_channel_stride=I.l2_units(transverse_pitch)))
            words.merge(src.pack(tile_dma_src_hint=I.SOURCE_HINT, tile_dma_src_data_set_id=I.DATA_SET_ID,
                                 tile_dma_src_user_tag=index, tile_dma_src_cache_hint=I.SOURCE_CACHE_HINT,
                                 tile_dma_src_base_addr_lo=position_base, tile_dma_src_base_addr_hi=0,
                                 tile_dma_src_channel_stride=I.dram_units(zeros * 2 * 8),
                                 tile_dma_src_format_mode=F.TensorFormatMode.COMPRESSED,
                                 tile_dma_src_trunc=I.F16_TRUNC, tile_dma_src_memory_format=F.TensorMemoryFormat.TILED,
                                 tile_dma_src_interleave=8))
            slots[F.TileDMASrc.tile_dma_src_base_addr_lo.addr] = 0x104
        else:
            words.merge(l2.pack(l2_src_alias_conv_rslt=1, l2_src_interleave=1,
                                l2_src_base_address=I.l2_units(target),
                                l2_src_channel_stride=I.l2_units(transverse_pitch),
                                l2_result_type=F.L2Access.DMA_READ, l2_result_buffer_mode=1,
                                l2_result_dma_fmt=F.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=I.l2_units(zero_base)))
            words.merge(dst.pack(tile_dma_dst_enable=1, tile_dma_dst_hint=I.DEST_HINT,
                                 tile_dma_dst_data_set_id=I.DATA_SET_ID, tile_dma_dst_user_tag=index,
                                 tile_dma_dst_fifo_mode=1, tile_dma_dst_base_addr_lo=start * 2,
                                 tile_dma_dst_base_addr_hi=0, tile_dma_dst_channel_stride=I.dram_units(pitch),
                                 tile_dma_dst_format_mode=F.TensorFormatMode.COMPRESSED,
                                 tile_dma_dst_trunc=I.F16_TRUNC, tile_dma_dst_memory_format=F.TensorMemoryFormat.TILED,
                                 tile_dma_dst_zero_pad_first=1, tile_dma_dst_zero_pad_last=1, tile_dma_dst_interleave=1))
            slots[F.TileDMADst.tile_dma_dst_base_addr_lo.addr] = 0x110
        code = (3, 1, 9)[stage]
        mask = ((1 << 17) - 1) if stage == 0 else ((1 << 26) - 1)
        blocks.append((tuple(serialize(words, slots)), code, (~mask & 0xFFFFFFFF) | 31))
    return blocks


def packed_program(profile, layouts):
    """Encode the audited reverse spatial schedule and its physical L2 reuse."""
    dense, *blocks = layouts
    pitch = profile.output.channel
    previous = None
    instructions = []
    position_base = 0
    consumers = {}
    starts = tuple(accumulate((0, *(window.group.width for window in profile.windows))))
    for ordinal, index in enumerate(reversed(range(len(profile.windows)))):
        window = profile.windows[index]
        start = starts[index]
        produce_index = len(instructions)
        ring = ordinal == 1 or len(profile.windows) == 5 and ordinal == 4
        final = index == 0
        padded_tail = window is position.TAIL and profile.zero_tail
        source = isa.TensorDesc.from_shape("f16", window.source)
        consumers[produce_index] = 0
        offsets = ring_headers(window is position.FIRST, final) if ring else (
            window.dram_word >> 1, *(window.dram_word,) * 15, 0 if final else window.dram_word
        )
        src, dst, l2 = F.TileDMASrc, F.TileDMADst, F.L2
        words = position.producer(window, source, window.middle, dense.stride)
        words.put(src.tile_dma_src_user_tag, produce_index)
        words.put(src.tile_dma_src_base_addr_lo, index * source.channels * profile.input.channel)
        words.put(src.tile_dma_src_channel_stride, I.dram_units(profile.input.channel))
        if padded_tail:
            offsets = (offsets[0], *((1 << 28) - 1,) * 16)
        if ordinal:
            words.put(l2.l2_src_alias_conv_src, 0)
            words.put(l2.l2_src_alias_conv_rslt, 0)
            words.put(l2.l2_src_alias_planar_src, previous is not position.TAIL)
            words.put(l2.l2_src_alias_planar_rslt, 0)
            words.put(l2.l2_result_alias_src, 0)
            words.put(l2.l2_result_alias_rslt, 0)
            words.put(l2.l2_result_alias_planar_src, 0)
            words.put(l2.l2_result_alias_planar_rslt, ordinal == 2 or (not profile.zero_tail and previous is position.TAIL))
        for field in F.KernelDMA.kernel_dma_src_coeff_tag:
            words.put(field, produce_index)
        words.put(F.KernelDMA.kernel_dma_coeff_tag, produce_index + 1)
        instructions.append((tuple(serialize(words)), window.producer_code, offsets[0]))
        for group in range(8):
            ne = 2 * group + 1
            pe = ne + 1
            layout = blocks[group]
            consumers[produce_index + ne] = group + 1
            conv = position.convolution(window.middle, window.group, ne, layout.base, layout.sparse_lanes)
            for field in F.KernelDMA.kernel_dma_src_coeff_tag:
                conv.put(field, produce_index + ne)
            conv.put(F.KernelDMA.kernel_dma_coeff_tag, produce_index + ne + 1)
            if ring:
                conv.put(F.Common.l2_barrier, 0)
                conv.put(l2.l2_result_alias_planar_src, bool(group) or previous is position.FIRST)
                conv.put(l2.l2_result_address, I.l2_units(ring_planes(window, group)[0]))
            if padded_tail:
                conv.put(l2.l2_result_address, I.l2_units(window.middle.l2_extent + 8 * window.group.l2_extent))
                if not group:
                    conv.put(l2.l2_src_alias_conv_rslt, 0)
                    conv.put(l2.l2_src_dependent, 1)
            instructions.append((tuple(serialize(conv)), window.sparse_code, offsets[ne]))
            add = position.add(window.group, window.middle.l2_extent, pe, 8)
            add.put(src.tile_dma_src2_user_tag, produce_index + pe)
            add.put(dst.tile_dma_dst_user_tag, produce_index + pe)
            add.put(src.tile_dma_src2_base_addr_lo, position_base)
            add.put(dst.tile_dma_dst_channel_stride, I.dram_units(pitch))
            add.put(dst.tile_dma_dst_base_addr_lo, (7 - group) * 160 * pitch + start * 2)
            if pe == 16 and not final:
                del add[F.KernelDMA.kernel_dma_armed.addr]
            if ring:
                conv_base, src2_base, result_base = ring_planes(window, group)
                add.put(F.Common.patch_width, 9)
                add.put(l2.l2_src_dependent, 0)
                add.put(l2.l2_src_alias_conv_src, group == 7 or (group == 0 and profile.zero_tail and previous is position.TAIL))
                add.put(l2.l2_src_alias_conv_rslt, 1)
                add.put(l2.l2_src_alias_planar_rslt,
                        group in (1, 2, 5, 6, 7) or group == 0 and previous is not position.TAIL)
                add.put(l2.l2_src_base_address, I.l2_units(conv_base))
                add.put(l2.l2_src2_base_address, I.l2_units(src2_base))
                add.put(l2.l2_src2_channel_stride, I.l2_units(window.group.l2_channel))
                for field in (l2.l2_src2_row_stride, l2.l2_src2_depth_stride, l2.l2_src2_group_stride):
                    add.put(field, I.l2_units(window.group.l2_extent))
                add.put(l2.l2_result_address, I.l2_units(result_base))
            if padded_tail:
                slot = window.group.l2_extent
                staged_pos = window.middle.l2_extent + 8 * slot
                add.put(l2.l2_src_base_address, I.l2_units(staged_pos))
                add.put(l2.l2_src2_base_address, I.l2_units(staged_pos + slot + 64))
                add.put(l2.l2_result_address, I.l2_units(window.middle.l2_extent + (7 - group) * slot))
                add.put(l2.l2_result_channel_stride, I.l2_units(window.group.l2_channel))
                del add[l2.l2_result_type.addr]
                for reg in tuple(add):
                    if dst.base <= reg < dst.end:
                        del add[reg]
            instructions.append((position.packets(add, isa.RELOCATION_SLOTS), 1 if padded_tail else 2, offsets[pe]))
            position_base += window.position_bytes
        if padded_tail:
            instructions.extend(tail_padding(window, profile.zero_tail, pitch, start, position_base, len(instructions)))
            position_base += window.middle.channels * profile.zero_tail * source.element_bytes
        previous = window
    tasks = header.apply(isa.Program(tuple(isa.TD(packets, tid=i) for i, (packets, _, _) in enumerate(instructions))))
    output = []
    for task, (_, code, barrier) in zip(tasks.tds, instructions, strict=True):
        words = task.header | {0x04: code, 0x18: barrier}
        if profile.zero_tail and 17 <= task.tid <= 19:
            words[0x10] = 0
        output.append(replace(task, header=words))
    return isa.Program(tuple(output)), consumers


def signature_relocations(stream, source, output):
    """The packed image has one input and output, plus embedded position and zero data."""
    slots = base_slots(stream)
    accesses = {F.TileDMASrc.tile_dma_src_base_addr_lo.addr: source,
                F.TileDMADst.tile_dma_dst_base_addr_lo.addr: output}
    flags = {word: packet.flags for _, word, packet in packet_slots(stream) if packet.flags}
    return tuple(
        Reloc(word, accesses[addr])
        for word, (_, addr, _) in slots.items()
        if addr in accesses and flags[word] != position.TEXT_CONST_RELOCATION
    )


def compose(profile: position.PackedSpatial, windows: tuple[Image, ...]) -> Image:
    """Link normal scheduled-HIR window images without duplicating their coefficient section."""
    if profile not in position.PACKED_SPATIAL or len(windows) != len(profile.windows):
        raise ValueError("unknown packed spatial position schedule")
    first = windows[0]
    for image, shape in zip(windows, profile.windows, strict=True):
        expected = (isa.TensorDesc.from_shape("f16", shape.source),
                    isa.TensorDesc.from_shape("f16", (1, shape.middle.channels, 1, shape.group.width)))
        if (len(image.program.tds) != 17 or image.output_count != 1
                or tuple(slot.desc for slot in image.io) != expected
                or tuple(slot.name for slot in image.io) != tuple(slot.name for slot in first.io)
                or image.coefficients != first.coefficients):
            raise ValueError("packed spatial windows must share the verified signature and coefficients")
        image.to_bytes()
    blocks = [image.text_constants for image in reversed(windows)]
    if profile.zero_tail:
        blocks.insert(1, bytes(profile.output.channels * profile.zero_tail * profile.output.element_bytes))
    stream, consumers = packed_program(profile, tuple(c.layout for c in first.coefficients))
    source, output = (slot.name for slot in first.io)
    return Image(
        stream, (TensorBinding(source, profile.input), TensorBinding(output, profile.output)),
        signature_relocations(stream, source, output), record_count=profile.record_count,
        coefficients=first.coefficients, coefficient_relocs=coefficient_relocations(stream, consumers),
        text_constants=b"".join(blocks), packed_spatial=profile,
    )


def validate(image):
    """Validate the full packet, dependency and DMA contract for the audited packed profiles."""
    profile = image.packed_spatial
    if (profile not in position.PACKED_SPATIAL or image.output_count != 1
            or tuple(slot.desc for slot in image.io) != (profile.input, profile.output)
            or len(image.coefficients) != 9 or image.record_count != profile.record_count
            or image.format_code not in (None, 0x2B)):
        raise ValueError("packed spatial signature and coefficient count must match an audited profile")
    dense, *sparse = image.coefficients
    dense_layout = dense.layout
    if (dense_layout.shape != (1280, 128, 1, 3) or dense_layout.sparse_lanes
            or dense_layout.streamed or not dense_layout.lut):
        raise ValueError("packed spatial producer needs the verified dense 1×3 layout")
    if any(c.layout.shape != (160, 1280, 1, 3) or not c.layout.sparse_lanes
           or c.layout.sparse_stride_height != 2 or c.layout.lut != dense_layout.lut for c in sparse):
        raise ValueError("packed spatial continuation needs eight verified sparse layouts")
    offset = 0
    for coefficient in image.coefficients:
        coefficient.validate()
        layout = coefficient.layout
        if layout.base != offset or layout.palette_bits != 6 or not layout.bias:
            raise ValueError("packed spatial coefficient blocks must be consecutive p6 blocks with bias")
        offset += layout.size
    constants = image.text_constants
    extent = profile.output.channels * profile.output.width * profile.output.element_bytes
    zero_bytes = profile.output.channels * profile.zero_tail * profile.output.element_bytes
    zero_offset = 8 * profile.windows[-1].position_bytes
    if len(constants) != extent or any(constants[zero_offset:zero_offset + zero_bytes]):
        raise ValueError("packed spatial position DMA needs its complete constants and zero tail")
    stream, consumers = packed_program(profile, tuple(c.layout for c in image.coefficients))
    if stream.to_bytes() != image.program.to_bytes():
        raise ValueError("packed spatial program differs from the audited DMA and L2 schedule")
    source, output = (slot.name for slot in image.io)
    if (image.relocs != signature_relocations(stream, source, output)
            or image.coefficient_relocs != coefficient_relocations(stream, consumers)):
        raise ValueError("packed spatial DMA, position or kernel relocations do not match the stream")


