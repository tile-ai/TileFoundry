"""Link independently lowered position windows through the H14 L2 schedule."""

from dataclasses import replace
from itertools import accumulate

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields, intrinsic, window_rules
from tilefoundry_apple.ane.isa.serialize import (
    TEXT_CONST_RELOCATION,
    serialize,
    serialize_interleaved_source,
)

from . import header
from .hwx import Image, Reloc, TensorBinding, base_slots, coefficient_relocations
from .hwx.relocations import packet_slots
from .hwx.validation import validate as validate_image


def ring_headers(full, left, final):
    """Encode the dependency transitions of the verified four-slot rotation."""
    phase = full | (3 << 27)
    third = phase | (1 << 29) | (int(not left) << 30)
    fourth = (third & ~(3 << 26)) | (3 << 30)
    released = fourth & ~((1 if left else 3) << 28)
    half = (phase, phase, third, third & ~(3 << 26), fourth)
    return (full >> 1, full, full, *half, released, released | (1 << 26), full, *half,
            0 if final else 3 << 30)


def ring_planes(window, group, count):
    base, slot = window.middle.l2_extent, window.group.l2_extent
    phase = group % 4
    conv = base + phase * slot
    if group == count - 1:
        return conv, base + 4 * slot, (base + 5 * slot) % isa.dma.L2_CAPACITY
    if phase == 3:
        return conv, base, base + 4 * slot
    src2 = base + (phase + 1) * slot + 64
    return conv, src2, src2 + slot


def transpose_bypass(width, channels, stage):
    return intrinsic.splice(
        intrinsic.COMMON.pack(win=width, hin=1, cin=channels, wout=width, hout=1, cout=channels, num_groups=1,
                      unicast_en=1, unicast_cin=8, tile_height=1, source_routing=1, task_type=fields.TaskType.NE,
                      shift_preferred=bool(stage), shift_minimum=stage == 1, shift_maximum=bool(stage),
                      active_nodes=4, output_transpose=1, fill_lower_nodes_first=1, node_id=1),
        intrinsic.NE.pack(op=fields.NEOp.BYPASS, kernel_mode=1, ne_binary_point=intrinsic.NE_BINARY_POINT,
                  arg_output_select=intrinsic.NE_OUTPUT_SELECT, post_scale=intrinsic.fp16(1.0, "post_scale")),
    )


def tail_padding(window, count, zeros, pitch, start, position_base, first_index):
    """Transpose the terminal window, append zeros in L2 and transpose to the output."""
    channels = window.middle.channels
    plane = window.middle.l2_extent
    chunk = window.group.l2_extent
    target = plane + count * chunk
    padded = window.group.width + zeros
    transverse_pitch = channels * window.group.element_bytes + intrinsic.L2_UNIT
    zeros_pitch = isa.arith.align_up(zeros * window.group.element_bytes, intrinsic.L2_UNIT)
    zero_base = (target + padded * transverse_pitch) % isa.dma.L2_CAPACITY
    l2 = intrinsic.L2
    blocks = []
    for stage, (width, nc) in enumerate(((window.group.width, channels), (zeros, channels), (channels, padded))):
        index = first_index + stage
        words = transpose_bypass(width, nc, stage)
        slots = {}
        if stage == 0:
            words.merge(l2.pack(l2_src_alias_planar_rslt=1, l2_src_interleave=1,
                                l2_src_base_address=intrinsic.l2_units(plane),
                                l2_src_channel_stride=intrinsic.l2_units(window.group.l2_channel),
                                l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=intrinsic.l2_units(target),
                                l2_result_channel_stride=intrinsic.l2_units(transverse_pitch)))
        elif stage == 1:
            row = intrinsic.l2_units(zeros_pitch * channels)
            words.merge(l2.pack(l2_src_type=fields.L2Access.DMA_READ, l2_src_dma_format=fields.TensorFormatMode.COMPRESSED,
                                l2_src_interleave=window_rules.INTERLEAVE, l2_src_base_address=intrinsic.l2_units(zero_base),
                                l2_src_channel_stride=intrinsic.l2_units(zeros_pitch), l2_src_row_stride=row,
                                l2_src_depth_stride=row, l2_src_group_stride=row,
                                l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=intrinsic.l2_units((target + window.group.width * transverse_pitch) % isa.dma.L2_CAPACITY),
                                l2_result_channel_stride=intrinsic.l2_units(transverse_pitch)))
            words.merge(intrinsic.dma_source(zeros * window.group.element_bytes * window_rules.INTERLEAVE,
                                             tag=index, interleave=window_rules.INTERLEAVE, address=position_base))
            slots[fields.TileDMASrc.tile_dma_src_base_addr_lo.addr] = TEXT_CONST_RELOCATION
        else:
            words.merge(l2.pack(l2_src_alias_conv_rslt=1, l2_src_interleave=1,
                                l2_src_base_address=intrinsic.l2_units(target),
                                l2_src_channel_stride=intrinsic.l2_units(transverse_pitch),
                                l2_result_type=fields.L2Access.DMA_READ, l2_result_buffer_mode=1,
                                l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                                l2_result_address=intrinsic.l2_units(zero_base)))
            words.merge(intrinsic.dma_result(pitch, tag=index, interleave=1, address=start * window.group.element_bytes))
            slots[fields.TileDMADst.tile_dma_dst_base_addr_lo.addr] = isa.io_relocation(0)
        code = (3, 1, 9)[stage]
        mask = ((1 << 17) - 1) if stage == 0 else ((1 << 26) - 1)
        blocks.append((tuple(serialize(words, slots)), code, (~mask & 0xFFFFFFFF) | 31))
    return blocks


def retag_coefficients(words, index):
    kernel = fields.KernelDMA
    for field in kernel.kernel_dma_src_coeff_tag:
        words.put(field, index)
    words.put(kernel.kernel_dma_coeff_tag, index + 1)


def link_windows(profile, windows):
    """Rebase isolated instructions for the shared surfaces, L2 slots and constants."""
    pitch = profile.output.channel
    input_pitch = profile.input.channel
    src, dst, l2 = fields.TileDMASrc, fields.TileDMADst, fields.L2
    previous = None
    instructions = []
    position_base = 0
    consumers = {}
    starts = tuple(accumulate((0, *(window.group.width for window in profile.windows))))
    padding_start = padding_end = 0
    for ordinal, (window, descriptors) in enumerate(zip(reversed(profile.windows), reversed(windows), strict=True)):
        index = len(windows) - ordinal - 1
        count = len(descriptors) // 2
        start = starts[index]
        produce_index = len(instructions)
        # The verified reverse schedules rotate L2 after the first window and
        # then every three windows. Other overlaps have no dependency evidence.
        ring = ordinal % 3 == 1
        final = index == 0
        padded_tail = window.right and profile.zero_tail
        source = isa.TensorDesc.from_shape("f16", window.source)
        consumers[produce_index] = 0
        offsets = ring_headers(window.dram_word, bool(window.left), final) if ring else (
            window.dram_word >> 1, *(window.dram_word,) * (2 * count - 1), 0 if final else window.dram_word
        )
        words = intrinsic.splice(descriptors[0])
        words.put(src.tile_dma_src_user_tag, produce_index)
        words.put(src.tile_dma_src_base_addr_lo, index * source.channels * input_pitch)
        words.put(src.tile_dma_src_channel_stride, intrinsic.dram_units(input_pitch))
        if padded_tail:
            offsets = (offsets[0], *((1 << 28) - 1,) * (2 * count))
        if previous is not None:
            for field in (l2.l2_src_alias_conv_src, l2.l2_src_alias_conv_rslt, l2.l2_src_alias_planar_rslt,
                          l2.l2_result_alias_src, l2.l2_result_alias_rslt, l2.l2_result_alias_planar_src):
                words.put(field, 0)
            words.put(l2.l2_src_alias_planar_src, not previous.right)
            words.put(l2.l2_result_alias_planar_rslt, ordinal % 3 == 2 or (not profile.zero_tail and previous.right))
        retag_coefficients(words, produce_index)
        instructions.append((tuple(serialize(words)), window.producer_code, offsets[0]))
        for group in range(count):
            ne = 2 * group + 1
            pe = ne + 1
            consumers[produce_index + ne] = group + 1
            conv = intrinsic.splice(descriptors[ne])
            retag_coefficients(conv, produce_index + ne)
            if ring:
                conv.put(fields.Common.l2_barrier, 0)
                conv.put(l2.l2_result_alias_planar_src, bool(group) or previous.left)
                conv_base, src2_base, result_base = ring_planes(window, group, count)
                conv.put(l2.l2_result_address, intrinsic.l2_units(conv_base))
            if padded_tail:
                conv.put(l2.l2_result_address, intrinsic.l2_units(window.middle.l2_extent + count * window.group.l2_extent))
                if not group:
                    conv.put(l2.l2_src_alias_conv_rslt, 0)
                    conv.put(l2.l2_src_dependent, 1)
            instructions.append((tuple(serialize(conv)), window.sparse_code, offsets[ne]))
            add = intrinsic.splice(descriptors[pe])
            add.put(src.tile_dma_src2_user_tag, produce_index + pe)
            add.put(dst.tile_dma_dst_user_tag, produce_index + pe)
            add.put(src.tile_dma_src2_base_addr_lo, position_base)
            add.put(dst.tile_dma_dst_channel_stride, intrinsic.dram_units(pitch))
            add.put(dst.tile_dma_dst_base_addr_lo, (count - group - 1) * window.group.channels * pitch
                    + start * window.group.element_bytes)
            if group + 1 == count and not final:
                del add[fields.KernelDMA.kernel_dma_armed.addr]
            if ring:
                add.put(fields.Common.patch_width, 9)
                add.put(l2.l2_src_dependent, 0)
                add.put(l2.l2_src_alias_conv_src, group + 1 == count or (group == 0 and profile.zero_tail and previous.right))
                add.put(l2.l2_src_alias_conv_rslt, 1)
                add.put(l2.l2_src_alias_planar_rslt,
                        group + 1 == count or group % 4 in (1, 2) or group == 0 and not previous.right)
                add.put(l2.l2_src_base_address, intrinsic.l2_units(conv_base))
                add.put(l2.l2_src2_base_address, intrinsic.l2_units(src2_base))
                add.put(l2.l2_src2_channel_stride, intrinsic.l2_units(window.group.l2_channel))
                for field in (l2.l2_src2_row_stride, l2.l2_src2_depth_stride, l2.l2_src2_group_stride):
                    add.put(field, intrinsic.l2_units(window.group.l2_extent))
                add.put(l2.l2_result_address, intrinsic.l2_units(result_base))
            if padded_tail:
                slot = window.group.l2_extent
                staged_pos = window.middle.l2_extent + count * slot
                add.put(l2.l2_src_base_address, intrinsic.l2_units(staged_pos))
                add.put(l2.l2_src2_base_address, intrinsic.l2_units(staged_pos + slot + 64))
                add.put(l2.l2_result_address, intrinsic.l2_units(window.middle.l2_extent + (count - group - 1) * slot))
                add.put(l2.l2_result_channel_stride, intrinsic.l2_units(window.group.l2_channel))
                del add[l2.l2_result_type.addr]
                for reg in tuple(add):
                    if dst.base <= reg < dst.end:
                        del add[reg]
            instructions.append((serialize_interleaved_source(add, isa.RELOCATION_SLOTS), 1 if padded_tail else 2, offsets[pe]))
            position_base += window.position_bytes
        if padded_tail:
            padding_start = len(instructions)
            instructions.extend(tail_padding(window, count, profile.zero_tail, pitch, start, position_base, padding_start))
            padding_end = len(instructions)
            position_base += window.middle.channels * profile.zero_tail * source.element_bytes
        previous = window
    tasks = header.apply(isa.Program(tuple(isa.TD(packets, tid=i) for i, (packets, _, _) in enumerate(instructions))))
    output = []
    for task, (_, code, barrier) in zip(tasks.tds, instructions, strict=True):
        words = task.header | {0x04: code, 0x18: barrier}
        if padding_start <= task.tid < padding_end:
            words[0x10] = 0
        output.append(replace(task, header=words))
    return isa.Program(tuple(output)), consumers


def signature_relocations(stream, source, output):
    """The packed image has one input and output, plus embedded position and zero data."""
    slots = base_slots(stream)
    accesses = {fields.TileDMASrc.tile_dma_src_base_addr_lo.addr: source,
                fields.TileDMADst.tile_dma_dst_base_addr_lo.addr: output}
    flags = {word: packet.flags for _, word, packet in packet_slots(stream) if packet.flags}
    return tuple(
        Reloc(word, accesses[addr])
        for word, (_, addr, _) in slots.items()
        if addr in accesses and flags[word] != TEXT_CONST_RELOCATION
    )


def compose(profile: window_rules.PackedSpatial, windows: tuple[Image, ...]) -> Image:
    """Link normal scheduled-HIR window images without duplicating their coefficient section."""
    if profile not in window_rules.PACKED_SPATIAL or len(windows) != len(profile.windows):
        raise ValueError("unknown packed spatial position schedule")
    first = windows[0]
    groups = len(first.coefficients) - 1
    for image, shape in zip(windows, profile.windows, strict=True):
        expected = (isa.TensorDesc.from_shape("f16", shape.source),
                    isa.TensorDesc.from_shape("f16", (1, shape.middle.channels, 1, shape.group.width)))
        if (len(image.program.tds) != 2 * groups + 1 or image.output_count != 1
                or tuple(slot.desc for slot in image.io) != expected
                or tuple(slot.name for slot in image.io) != tuple(slot.name for slot in first.io)
                or image.coefficients != first.coefficients):
            raise ValueError("packed spatial windows must share the verified signature and coefficients")
        validate_image(image)
    blocks = [image.text_constants for image in reversed(windows)]
    if profile.zero_tail:
        blocks.insert(1, bytes(profile.output.channels * profile.zero_tail * profile.output.element_bytes))
    words = tuple(tuple({addr: value for packet in td.packets for addr, value in packet.writes}
                        for td in image.program.tds) for image in windows)
    stream, consumers = link_windows(profile, words)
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
    if (profile not in window_rules.PACKED_SPATIAL or image.output_count != 1
            or tuple(slot.desc for slot in image.io) != (profile.input, profile.output)
            or len(image.coefficients) != 1 + profile.channels // profile.windows[0].group.channels or image.record_count != profile.record_count
            or image.format_code not in (None, 0x2B)):
        raise ValueError("packed spatial signature and coefficient count must match an audited profile")
    dense, *sparse = image.coefficients
    dense_layout = dense.layout
    if (dense_layout.shape != (profile.channels, profile.windows[0].source[1], 1, 3) or dense_layout.sparse_lanes
            or dense_layout.streamed or not dense_layout.lut):
        raise ValueError("packed spatial producer needs the verified dense 1×3 layout")
    if any(c.layout.shape != (profile.windows[0].group.channels, profile.channels, 1, 3) or not c.layout.sparse_lanes
           or c.layout.sparse_stride_height != 2 or c.layout.lut != dense_layout.lut for c in sparse):
        raise ValueError("packed spatial continuation needs one verified sparse layout per channel group")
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
    zero_offset = len(sparse) * profile.windows[-1].position_bytes
    if len(constants) != extent or any(constants[zero_offset:zero_offset + zero_bytes]):
        raise ValueError("packed spatial position DMA needs its complete constants and zero tail")
    def isolated(window):
        source = isa.TensorDesc.from_shape("f16", window.source)
        yield intrinsic.sparse_chain_first(source, window.middle, coeff_stride=dense_layout.stride)
        for group, coefficient in enumerate(sparse):
            index = 2 * group + 1
            layout = coefficient.layout
            yield intrinsic.sparse_chain_last(
                window.middle, window.group, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
                stride=(2, 2), padding=(0, window.left), index=index, to_dram=False,
            )
            yield intrinsic.add_interleaved(window.group, window.middle.l2_extent, index + 1, len(sparse))

    stream, consumers = link_windows(profile, tuple(tuple(isolated(window)) for window in profile.windows))
    if stream.to_bytes() != image.program.to_bytes():
        raise ValueError("packed spatial program differs from the audited DMA and L2 schedule")
    source, output = (slot.name for slot in image.io)
    if (image.relocs != signature_relocations(stream, source, output)
            or image.coefficient_relocs != coefficient_relocations(stream, consumers)):
        raise ValueError("packed spatial DMA, position or kernel relocations do not match the stream")


