"""The checks an HWX image passes before it is laid out: metadata, I/O, descriptors, bindings."""

from collections.abc import Mapping

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import intrinsic, row_rules, window_rules
from tilefoundry_apple.ane.isa.serialize import TEXT_CONST_RELOCATION

from .bindings import BINDING_ROLE_OUTPUT
from .records import NAME_BYTES, PROCEDURE_BYTES
from .relocations import DMA_BASES, base_slots, packet_slots

DST = isa.TileDMADst.tile_dma_dst_base_addr_lo.addr


def is_u32(value: object) -> bool:
    """Whether *value* is an int that fits an unsigned 32-bit field."""
    return type(value) is int and 0 <= value < 2**32


def field_value(values: Mapping[int, int], field: isa.BitField) -> int:
    """Read *field* from register words, an unwritten register reading zero."""
    return field.get(values.get(field.addr, 0))


def validate(image: "Image") -> None:
    """Reject invalid procedure metadata, empty programs and incompatible I/O.

    Packed profiles validate their PE patch and bounded L2 wrap in the spatial validator.
    """
    if not image.procedure or not image.procedure.isascii() or not image.procedure.isprintable():
        raise ValueError(f"invalid procedure name {image.procedure!r}")
    if not is_u32(image.record_count):
        raise ValueError(f"record count {image.record_count!r} is not a u32")
    if image.format_code is not None and not is_u32(image.format_code):
        raise ValueError(f"format code {image.format_code!r} is not a u32")
    if not is_u32(image.scratch_bytes):
        raise ValueError(f"scratch size {image.scratch_bytes!r} is not a u32")
    if image.scratch_bytes and not image.whole_row:
        raise ValueError("nonzero scratch_bytes mapping is not decoded yet")
    if len(image.procedure) >= PROCEDURE_BYTES:
        raise ValueError("procedure name overlaps the binding record symbol region")
    names = [item.name for item in image.io]
    for name in names:
        if len(name) >= NAME_BYTES:
            raise ValueError(f"I/O symbol {name!r} needs a NUL terminator in the {NAME_BYTES}-byte buffer reference")
    if len(set(names)) != len(names):
        raise ValueError("I/O names must be distinct")
    if not image.program.tds:
        raise ValueError("image text must contain a descriptor")
    for item in image.io:
        item.validate(image.layout)
    if image.whole_row:
        require_whole_row(image, base_slots(image.program))
        return
    outputs = {item.name for item in image.bindings() if item.role == BINDING_ROLE_OUTPUT}
    slots = base_slots(image.program)
    for reloc in image.relocs:
        slot = slots.get(reloc.word_offset)
        if slot is not None and slot[1] == DST and reloc.symbol not in outputs:
            raise ValueError(f"GMEM intermediate {reloc.symbol!r} mapping is not decoded yet")
    if image.packed_spatial is not None:
        require_packed(image, slots)
        return
    for td in image.program.tds:
        td.validate()
    if image.text_constants:
        require_position(image)
    isa.dma.check_continuations(td.values() for td in image.program.tds)
    require_relocated(image, slots)


def require_relocated(image: "Image", slots: Mapping[int, tuple[int, int, int]]) -> None:
    """Reject a program with a base address that no relocation binds to a buffer.

    The loader maps only the buffers this container declares. A DMA whose
    base stays at its placeholder reads or writes outside every mapping,
    which the engine's address translation reports as a fatal fault.
    """
    keys = [(index, addr) for index, addr, _ in slots.values()]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate base register in a descriptor")
    kernel = isa.KernelDMA
    accesses = {}
    for index, td in enumerate(image.program.tds):
        values = td.values()
        for enabled, base in (
            (kernel.kernel_dma_src_enable, kernel.kernel_dma_src_base_lo),
            (kernel.nonlinear_lut_enable, kernel.kernel_dma_lut_base),
        ):
            if field_value(values, enabled) and (index, base.addr) not in keys:
                raise ValueError("enabled coefficient reader has no relocated base")
        for transfer in isa.dma.transfers(values):
            accesses[index, transfer.register] = transfer
            if (index, transfer.register) not in keys:
                raise ValueError(f"enabled {transfer.name} DMA has no base word")
    require_dma_bindings(image, slots, accesses)
    require_coefficient_bindings(image, slots)


def require_dma_bindings(
    image: "Image", slots: Mapping[int, tuple[int, int, int]], accesses: Mapping
) -> None:
    """Bind each DMA base once, to the signature buffer whose window its transfer moves in range."""
    dma = {word for word, (_, addr, _) in slots.items() if addr in DMA_BASES}
    flags = {first: packet.flags for _, first, packet in packet_slots(image.program)}
    for word in tuple(dma):
        index, register, addend = slots[word]
        if flags[word] != TEXT_CONST_RELOCATION:
            continue
        transfer = accesses.get((index, register))
        if (register != isa.TileDMASrc.tile_dma_src2_base_addr_lo.addr or transfer is None or not image.text_constants
                or addend + transfer.end > len(image.text_constants)):
            raise ValueError("position DMA range leaves the mapped text constants")
        dma.remove(word)
    bound = [reloc.word_offset for reloc in image.relocs]
    if len(bound) != len(set(bound)):
        raise ValueError("duplicate DMA binding")
    if dma - set(bound):
        raise ValueError("DMA base is bound to no I/O buffer")
    if set(bound) - dma:
        raise ValueError("DMA binding does not address a DMA slot")
    buffers = {item.name: item for item in image.io}
    bindings = image.bindings()
    segments = [item.name for item in bindings]
    outputs = {item.name for item in bindings if item.role == BINDING_ROLE_OUTPUT}
    for reloc in image.relocs:
        if reloc.symbol not in buffers:
            raise ValueError(f"unknown I/O symbol {reloc.symbol!r}")
        index, register, addend = slots[reloc.word_offset]
        transfer = accesses.get((index, register))
        if transfer is None:
            raise ValueError(f"DMA base {register:#x} has no enabled transfer")
        if (register == DST) != (reloc.symbol in outputs):
            raise ValueError(f"{transfer.name} DMA symbol-to-signature mapping is not decoded yet")
        if flags[reloc.word_offset] != isa.io_relocation(segments.index(reloc.symbol)):
            raise ValueError(f"{transfer.name} DMA relocation flags do not name {reloc.symbol!r}")
        desc = buffers[reloc.symbol].desc
        desc.validate_feature()
        if not desc.is_canonical:
            raise ValueError("declared DMA tensor layout is not decoded yet")
        if any(extent > whole for extent, whole in
               zip((transfer.channels, transfer.height, transfer.width), desc.shape[1:])):
            raise ValueError(f"{transfer.name} DMA geometry leaves TensorDesc {reloc.symbol!r}")
        if (transfer.row, transfer.channel) != (desc.row, desc.channel):
            raise ValueError(f"{transfer.name} DMA strides contradict TensorDesc {reloc.symbol!r}")
        end = addend + transfer.end
        if addend < 0 or end > desc.storage_bytes:
            raise ValueError(f"{transfer.name} DMA range [{addend}, {end}) exceeds "
                             f"TensorDesc {reloc.symbol!r} storage_bytes {desc.storage_bytes}")


def require_coefficient_bindings(image: "Image", slots: Mapping[int, tuple[int, int, int]]) -> None:
    """Bind each coefficient slot once, to a consecutive block whose range its reads stay in."""
    end = 0
    for coefficient in image.coefficients:
        coefficient.validate()
        if coefficient.layout.base != end:
            raise ValueError("coefficient blocks must be consecutive in first-use order")
        end += coefficient.layout.size
    expected = {word for word, (_, addr, _) in slots.items() if addr in isa.COEFFICIENT_RELOCATIONS}
    bound = [reloc.word_offset for reloc in image.coefficient_relocs]
    if len(bound) != len(set(bound)):
        raise ValueError("duplicate coefficient binding")
    if expected != set(bound):
        raise ValueError("coefficient base is bound to no coefficient section or slot")
    flags = {first: packet.flags for _, first, packet in packet_slots(image.program) if packet.flags}
    segment = isa.io_relocation(len(image.io))
    if any(flags.get(word, segment) != segment for word in bound):
        raise ValueError("coefficient relocation flags do not name the kernel segment")
    first_uses = tuple(dict.fromkeys(reloc.coefficient for reloc in sorted(
        image.coefficient_relocs, key=lambda item: item.word_offset
    )))
    if first_uses != tuple(range(len(image.coefficients))):
        raise ValueError("coefficient blocks do not match first consumption order")
    kernel = isa.KernelDMA
    for reloc in image.coefficient_relocs:
        if type(reloc.coefficient) is not int or not 0 <= reloc.coefficient < len(image.coefficients):
            raise ValueError("coefficient binding names a missing block")
        layout = image.coefficients[reloc.coefficient].layout
        td_index, register, addend = slots[reloc.word_offset]
        values = image.program.tds[td_index].values()
        if register == kernel.kernel_dma_src_base_lo.addr:
            if addend != layout.base:
                raise ValueError("coefficient base disagrees with its planned block")
            if (field_value(values, isa.Common.task_type) == isa.TaskType.NE
                    and field_value(values, isa.NE.op) == isa.NEOp.CONV):
                bits = layout.palette_bits
                if (field_value(values, isa.NE.kernel_palettized) != bool(bits)
                        or field_value(values, isa.NE.kernel_palette_bits)
                        != (bits or (8 if layout.sparse_lanes else 0))
                        or field_value(values, isa.NE.kernel_format)
                        != (isa.KernelFormat.FP16 if bits or layout.sparse_lanes else 0)
                        or field_value(values, isa.NE.kernel_sparse_fmt) != bool(layout.sparse_lanes)
                        or field_value(values, kernel.kernel_sparse_fmt) != bool(layout.sparse_lanes)):
                    raise ValueError("kernel palette format disagrees with its coefficient layout")
            isa.dma.check_coefficient_lanes(layout.lanes, sum(
                field_value(values, field) for field in kernel.kernel_dma_src_coeff_dma_en
            ))
            if (field_value(values, isa.NE.nonlinear_mode) == isa.NENonlinear.LUT) != bool(layout.lut):
                raise ValueError("lookup-table mode disagrees with its coefficient lanes")
            if field_value(values, isa.NE.ne_bias) != layout.bias:
                raise ValueError("bias mode disagrees with its coefficient lanes")
            if layout.sparse_lanes:
                if image.packed_spatial is not None:
                    continue  # The packed emitter checks the coefficient window at each use.
                if image.text_constants:
                    if td_index != 2 * reloc.coefficient - 1:
                        raise ValueError("position convolution uses the wrong coefficient block")
                else:
                    require_sparse(image, layout, values, td_index)
                continue
            if layout.streamed:
                require_streamed(layout, values, td_index, len(image.program.tds))
            for enabled, offset, size in zip(
                kernel.kernel_dma_src_coeff_dma_en,
                kernel.kernel_dma_src_coeff_base_offset,
                kernel.kernel_dma_src_coeff_mem_buffer_size,
            ):
                if not field_value(values, enabled):
                    continue
                start = field_value(values, offset) * 64
                length = field_value(values, size) * 64 or 64
                if start % layout.stride or length != layout.stride or start + length > layout.size:
                    raise ValueError("coefficient DMA range leaves its planned block")
        elif register == kernel.kernel_dma_lut_base.addr and layout.lut:
            length = field_value(values, kernel.nonlinear_lut_size) * 64
            if not length or not layout.base <= addend < addend + length <= layout.base + layout.size:
                raise ValueError("lookup table range leaves its planned block")
        else:
            raise ValueError(f"coefficient register {register:#x} read range is not decoded yet")


def require_whole_row(image, slots) -> None:
    """Check signature, hidden slab bounds and coefficient bindings for a whole row."""
    row = row_rules.row_desc()
    profile = row_rules.ROW
    vector = isa.TensorDesc.from_shape("f16", (1, row.channels, 1, 1))
    inputs, outputs = image.io[:-image.output_count], image.io[-image.output_count:]
    spans = profile.projection_windows * len(outputs)
    if (len(inputs) != 3 or len(outputs) != 3 or len(image.program.tds) != profile.descriptors
            or sum(b.desc == row for b in inputs) != 1
            or any(b.desc not in (row, vector) for b in inputs) or any(b.desc != row for b in outputs)
            or image.record_count != row_rules.RECORD_COUNT or image.layout != "canonical"
            or image.packed_spatial is not None or image.text_constants or image.format_code not in (None, 0xEA)
            or image.scratch_bytes != profile.scratch_planes * row.storage_bytes
            or len(image.coefficients) != len(spans)
            or any(not block.layout.whole_row or block.layout.shape != (count, row.channels, 1, 1)
                   or block.layout.bias != (i < 2 * len(profile.projection_windows))
                   for i, (block, count) in enumerate(zip(image.coefficients, spans, strict=True)))):
        raise ValueError("image does not match the verified whole-row signature and coefficient layout")
    flags = {word: packet.flags for _, word, packet in packet_slots(image.program) if packet.flags}
    external = {reloc.word_offset: reloc.symbol for reloc in image.relocs}
    if len(external) != len(image.relocs):
        raise ValueError("duplicate whole-row signature binding")
    bindings = {item.name: (index, item) for index, item in enumerate(image.bindings())}
    src2 = isa.TileDMASrc.tile_dma_src2_base_addr_lo.addr
    for word, (index, register, address) in slots.items():
        if register not in DMA_BASES:
            continue
        values = image.program.tds[index].values()
        common = isa.Common
        if register == DST:
            dims = common.cout, common.hout, common.wout
        else:
            dims = common.cin, common.hin, common.win
        channels, height, width = (field_value(values, field) for field in dims)
        extent = channels * height * width * row.element_bytes
        if flags.get(word) == row_rules.SCRATCH_RELOCATION:
            last = address + extent - 1
            if (word in external or extent <= 0 or not 0 <= address <= last < image.scratch_bytes
                    or address // row.storage_bytes != last // row.storage_bytes):
                raise ValueError("whole-row DMA leaves its hidden scratch slab")
            continue
        if register == src2 or word not in external or external[word] not in bindings:
            raise ValueError("whole-row DMA has an unbound signature surface")
        slot, binding = bindings[external.pop(word)]
        if register == DST:
            channel, remainder = divmod(address, binding.desc.channel)
            fits = not remainder and width == row.width and channel + channels <= row.channels
        else:
            fits = address == 0 and (channels, height, width) == binding.desc.shape[1:]
        if (not fits or flags.get(word) != isa.io_relocation(slot)
                or (register == DST) != (binding.role == BINDING_ROLE_OUTPUT)):
            raise ValueError("whole-row DMA leaves its signature surface")
    if external:
        raise ValueError("whole-row relocations name unused slots")
    require_coefficient_bindings(image, slots)


def require_packed(image, slots) -> None:
    """Validate the packed signature and the external and embedded DMA spans."""
    profile = image.packed_spatial
    src, dst = isa.TileDMASrc, isa.TileDMADst
    if (profile not in window_rules.PACKED_SPATIAL or image.output_count != 1
            or tuple(slot.desc for slot in image.io) != (profile.input, profile.output)
            or len(image.program.tds) != profile.tasks or image.record_count != profile.record_count
            or image.format_code not in (None, 0x2B)):
        raise ValueError("packed spatial signature must match a verified profile")
    offsets = {first: packet.flags for _, first, packet in packet_slots(image.program) if packet.flags}
    names = {binding.name: (index, binding.desc) for index, binding in enumerate(image.bindings())}
    relocs = {reloc.word_offset: reloc.symbol for reloc in image.relocs}
    if len(relocs) != len(image.relocs):
        raise ValueError("duplicate packed DMA binding")
    const_end = 0
    for word, (index, register, start) in slots.items():
        if register not in DMA_BASES:
            continue
        flags = offsets.get(word)
        values = image.program.tds[index].values()
        if flags == TEXT_CONST_RELOCATION:
            if register not in (src.tile_dma_src2_base_addr_lo.addr, src.tile_dma_src_base_addr_lo.addr):
                raise ValueError("invalid packed text source")
            channels = field_value(values, isa.Common.cin)
            width = field_value(values, isa.Common.win)
            size = channels * width * profile.input.element_bytes
            if start != const_end or start + size > len(image.text_constants):
                raise ValueError("packed text DMA range leaves its constants")
            if register == src.tile_dma_src_base_addr_lo.addr and any(image.text_constants[start:start + size]):
                raise ValueError("packed tail constant must be zero")
            const_end += size
            continue
        if word not in relocs or relocs[word] not in names:
            raise ValueError("packed DMA has no signature binding")
        slot, desc = names[relocs.pop(word)]
        if register == src.tile_dma_src_base_addr_lo.addr:
            pitch = src.tile_dma_src_channel_stride
            channels, width = (field_value(values, field) for field in (isa.Common.cin, isa.Common.win))
        elif register == dst.tile_dma_dst_base_addr_lo.addr:
            pitch = dst.tile_dma_dst_channel_stride
            channels, width = (field_value(values, field) for field in (isa.Common.cout, isa.Common.wout))
            if field_value(values, isa.Common.output_transpose):
                channels, width = width, channels
        else:
            raise ValueError("unexpected packed signature register")
        end = start + (channels - 1) * desc.channel + width * desc.element_bytes
        if (flags != isa.io_relocation(slot) or field_value(values, pitch) != intrinsic.dram_units(desc.channel)
                or start < 0 or end > desc.storage_bytes):
            raise ValueError("packed DMA range leaves its signature binding")
    if relocs or const_end != len(image.text_constants):
        raise ValueError("packed program has unused bindings or constant bytes")
    require_coefficient_bindings(image, slots)


def require_position(image) -> None:
    """Constrain embedded constants to byte-verified mixed-engine chains."""
    count = len(image.program.tds) // 2
    if (len(image.program.tds) != 2 * count + 1 or len(image.coefficients) != count + 1
            or len(image.io) != 2 or image.output_count != 1):
        raise ValueError("text constants need a verified position chain")
    src, dst = (binding.desc for binding in image.io)
    window = window_rules.for_source(src.shape, count)
    if window is None or len(image.text_constants) != count * window.position_bytes:
        raise ValueError("text constants need a verified position chain")
    middle, group = window.middle, window.group
    if dst.shape != (1, count * group.channels, 1, group.width):
        raise ValueError("position chain source and result must match its verified bindings")
    if any(any(td.header.get(addr) != word for addr, word in
               window_rules.header_fields(index, 2 * count + 1, window).items())
           for index, td in enumerate(image.program.tds)):
        raise ValueError("position chain requires its verified TD headers")
    first, *windows = (coefficient.layout for coefficient in image.coefficients)
    if (first.shape != (middle.channels, src.channels, 1, 3) or first.sparse_lanes or first.streamed
            or first.palette_bits != 6 or not first.bias or not first.lut):
        raise ValueError("position chain needs its dense 1×3 producer")
    producer = intrinsic.sparse_chain_first(src, middle, coeff_stride=first.stride)
    require_sparse_words(image.program.tds[0], producer)
    for index, layout in enumerate(windows, start=1):
        if (layout.shape != (group.channels, middle.channels, 1, 3)
                or not layout.sparse_lanes or layout.sparse_stride_height != 2 or layout.lut != first.lut
                or layout.palette_bits != 6 or not layout.bias):
            raise ValueError("position convolution needs matching sparse window coefficients")
        require_sparse_words(image.program.tds[2 * index - 1], intrinsic.sparse_chain_last(
            middle, group, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
            stride=(2, 2), padding=(0, window.left), index=2 * index - 1, to_dram=False,
        ))
        require_sparse_words(image.program.tds[2 * index], intrinsic.add_interleaved(group, middle.l2_extent, 2 * index, count))


def require_sparse(image, layout, values: Mapping[int, int], index: int) -> None:
    """Require the proven sparse route, lane flags and exact DMA spans."""
    src, dst = (binding.desc for binding in image.io)
    count = len(image.program.tds)
    stride = (layout.sparse_stride_height, 2)
    padding = (0, field_value(values, isa.Common.pad_left))
    if count == 1 and layout.shape == (dst.channels, src.channels, 1, 3):
        require_sparse_words(image.program.tds[0], intrinsic.convolution(
            src, dst, index=0, ocg_size=isa.rules.convolution_groups(dst.channels),
            kernel_width=3, stride=stride, padding=padding, sparse_lanes=layout.sparse_lanes,
            palette_bits=layout.palette_bits, bias=layout.bias,
            nonlinear=isa.NENonlinear.LUT if layout.lut else isa.NENonlinear.NONE, source_dma=True,
        ))
        return
    if not (0 < index < count == len(image.coefficients) and layout.palette_bits == 6
            and layout.bias and layout.lut):
        raise ValueError("sparse coefficient routing requires a direct transfer or a dense p6 NE producer")
    producer = image.coefficients[0].layout
    profile = window_rules.INTERIOR
    wide = stride == (2, 2)
    mid = profile.middle if wide else src
    channels = layout.shape[0]
    windows = count - 1
    source_matches = src.shape == profile.source if wide else src.shape[1:] == isa.dma.SHORT_SPARSE_ROW
    window_counts = (1, max(profile.counts)) if wide else (1,)
    if (windows not in window_counts or not source_matches
            or padding != (0, profile.left if wide else 1) or dst.channels != windows * channels
            or producer.shape != (mid.channels, src.channels, 1, 3)
            or layout.shape != (channels, mid.channels, 1, 3)):
        raise ValueError("sparse continuation requires complete channel windows matching the dense producer")
    if producer.sparse_lanes or not producer.bias or producer.palette_bits != 6 or producer.lut != layout.lut:
        raise ValueError("the sparse continuation needs a dense p6 producer with bias and GELU")
    if index == 1:
        require_sparse_words(image.program.tds[0], intrinsic.sparse_chain_first(src, mid, coeff_stride=producer.stride))
    window = dst if channels == dst.channels else isa.TensorDesc.from_shape("f16", (1, channels, *dst.shape[2:]))
    require_sparse_words(image.program.tds[index], intrinsic.sparse_chain_last(
        mid, window, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes, stride=stride, padding=padding,
        index=index, address=(count - index - 1) * channels * dst.channel, armed=index + 1 == count,
    ))


def require_sparse_words(td: isa.TD, words: Mapping[int, int]) -> None:
    if {addr: word for packet in td.packets for addr, word in packet.writes} != words:
        raise ValueError("sparse coefficients require the validated TD registers")


def require_streamed(layout, values: Mapping[int, int], index: int, task_count: int) -> None:
    """Require the proved six-bit forms and full, consecutive coefficient DMA lanes."""
    common, l2, ne = isa.Common, isa.L2, isa.NE
    task = isa.dma.geometry(values)
    out, inputs, _, _ = layout.shape
    direct = bool(task and task[-1].register)
    contracting = inputs > out
    expanding = inputs < out
    expected_mode = isa.NENonlinear.LUT if layout.lut else isa.NENonlinear.NONE
    fields = (
        (common.task_type, isa.TaskType.NE), (ne.op, isa.NEOp.CONV),
        (common.cin, inputs), (common.cout, out),
        (common.win, 128), (common.wout, 128), (common.hin, 1), (common.hout, 1),
        (common.kw, 1), (common.kh, 1), (common.sx, 1), (common.sy, 1),
        (common.pad_top, 0), (common.pad_left, 0), (common.num_groups, 0),
        (common.unicast_en, 0), (common.ne_ocg_size, 4),
        (common.shift_maximum, 0), (common.l2_barrier, contracting),
        (ne.nonlinear_mode, expected_mode), (ne.post_scale, intrinsic.fp16(1.0, "post_scale")),
        (l2.l2_src_type, isa.L2Access.L2_READ),
        (l2.l2_src_alias_conv_rslt, contracting),
        (l2.l2_src_alias_planar_rslt, not contracting),
    )
    if (not task or any(field_value(values, field) != expected for field, expected in fields)
            or (layout.lut and not expanding)
            or (direct and (contracting or task[-1].channel % task[-1].row
                            or (task[-1].channel != task[-1].row and (expanding or not layout.bias))
                            or (expanding and not layout.bias)))
            or (not direct and (not layout.bias or (expanding and not layout.lut)))):
        raise ValueError("streamed coefficient convolution geometry or routing is not decoded yet")
    kernel = isa.KernelDMA
    expected = intrinsic.coefficient_dma(out, inputs, index=index, stride=layout.stride,
                                         armed=direct and index + 1 == task_count)
    for addr in range(kernel.kernel_dma_src_enable.addr, kernel.nonlinear_lut_size.addr + 8, 4):
        if addr not in (kernel.kernel_dma_src_base_lo.addr, kernel.kernel_dma_src_base_hi.addr):
            if values.get(addr, 0) != expected.get(addr, 0):
                raise ValueError(f"streamed coefficient DMA word {addr:#x} disagrees with the lane layout")


__all__ = ["require_relocated", "validate"]
