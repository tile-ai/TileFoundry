"""The checks an HWX image passes before it is laid out: metadata, I/O, descriptors, bindings."""

from collections.abc import Mapping

from tilefoundry_apple.ane import isa

from .bindings import BINDING_ROLE_OUTPUT
from .records import NAME_BYTES, PROCEDURE_BYTES
from .relocations import DMA_BASES, base_slots, packet_slots

DST = isa.TileDMADst.tile_dma_dst_base_addr_lo.addr
SCRATCH_EXT = 0x10C


def is_u32(value: object) -> bool:
    """Whether *value* is an int that fits an unsigned 32-bit field."""
    return type(value) is int and 0 <= value < 2**32


def field_value(values: Mapping[int, int], field: isa.BitField) -> int:
    """Read *field* from register words, an unwritten register reading zero."""
    return field.get(values.get(field.addr, 0))


def validate(image: "Image") -> None:
    """Reject invalid procedure metadata, empty programs and incompatible I/O."""
    if not image.procedure or not image.procedure.isascii() or not image.procedure.isprintable():
        raise ValueError(f"invalid procedure name {image.procedure!r}")
    if not is_u32(image.record_count):
        raise ValueError(f"record count {image.record_count!r} is not a u32")
    if image.format_code is not None and not is_u32(image.format_code):
        raise ValueError(f"format code {image.format_code!r} is not a u32")
    if len(image.procedure) >= PROCEDURE_BYTES:
        raise ValueError("procedure name overlaps the binding record symbol region")
    names = [item.name for item in image.io]
    for name in names:
        if len(name) >= NAME_BYTES:
            raise ValueError(f"I/O symbol {name!r} needs a NUL terminator in the {NAME_BYTES}-byte buffer reference")
    if len(set(names)) != len(names):
        raise ValueError("I/O names must be distinct")
    for plane in image.scratch:
        if (not plane.name or plane.name in names or type(plane.base) is not int
                or type(plane.size) is not int or plane.base < 0 or plane.size <= 0
                or plane.base % isa.SURFACE_ROW_ALIGN or plane.size % isa.SURFACE_ROW_ALIGN):
            raise ValueError("scratch planes need distinct names and nonempty 64-byte aligned ranges")
        names.append(plane.name)
    planes = sorted(image.scratch, key=lambda plane: plane.base)
    if any(left.base + left.size > right.base for left, right in zip(planes, planes[1:])):
        raise ValueError("scratch plane allocations overlap")
    if (type(image.scratch_logical_bytes) is not int
            or not (bool(planes) <= image.scratch_logical_bytes <= image.scratch_bytes < 2**64)):
        raise ValueError("logical scratch size must fit the allocated scratch section")
    if not image.program.tds:
        raise ValueError("image text must contain a descriptor")
    for item in image.io:
        item.validate(image.layout)
    slots = base_slots(image.program)
    tids = set()
    for td in image.program.tds:
        if td.tid in tids or td.dependency is not None and td.dependency not in tids:
            raise ValueError("task IDs must be distinct and dependencies must name an earlier task")
        td.validate()
        tids.add(td.tid)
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
    bound = [reloc.word_offset for reloc in image.relocs]
    if len(bound) != len(set(bound)):
        raise ValueError("duplicate DMA binding")
    if dma - set(bound):
        raise ValueError("DMA base is bound to no I/O buffer")
    if set(bound) - dma:
        raise ValueError("DMA binding does not address a DMA slot")
    buffers = {item.name: item for item in image.io}
    scratch = {plane.name: plane for plane in image.scratch}
    bindings = image.bindings()
    segments = [item.name for item in bindings]
    outputs = {item.name for item in bindings if item.role == BINDING_ROLE_OUTPUT}
    writers, readers = {}, {}
    for reloc in image.relocs:
        index, register, addend = slots[reloc.word_offset]
        transfer = accesses.get((index, register))
        if transfer is not None:
            accessed = (reloc.symbol, addend, addend + transfer.end)
            if register == DST:
                writers[index] = accessed
            else:
                readers.setdefault(index, []).append(accessed)
    for reloc in image.relocs:
        index, register, addend = slots[reloc.word_offset]
        transfer = accesses.get((index, register))
        if transfer is None:
            raise ValueError(f"DMA base {register:#x} has no enabled transfer")
        src = isa.TileDMASrc
        values = image.program.tds[index].values()
        raw_binding = register == src.tile_dma_src_base_addr_lo.addr and field_value(values, src.tile_dma_src_raw_mode)
        if raw_binding:
            producer = index - 1 - field_value(values, src.tile_dma_src_raw_distance)
            symbol, start, stop = writers.get(producer, (None, 0, 0))
            if (raw_binding != 1 or reloc.symbol != symbol
                    or not start <= addend or addend + transfer.end > stop):
                raise ValueError("source DMA RAW does not name a preceding write covering its range")
        dst = isa.TileDMADst
        if register == DST and (war := field_value(values, dst.tile_dma_dst_war_reader)):
            reader = index - 1 - field_value(values, dst.tile_dma_dst_war_distance)
            if war != 1 or not any(symbol == reloc.symbol and low < addend + transfer.end and addend < high
                                  for symbol, low, high in readers.get(reader, ())):
                raise ValueError("result DMA WAR does not name a supported overlapping DRAM read")
        if (plane := scratch.get(reloc.symbol)) is not None:
            end = addend + transfer.end
            if (flags[reloc.word_offset] != SCRATCH_EXT or addend % isa.SURFACE_ROW_ALIGN
                    or not plane.base <= addend < end <= plane.base + plane.size):
                raise ValueError(f"{transfer.name} DMA leaves scratch plane {plane.name!r}")
            continue
        if reloc.symbol not in buffers:
            raise ValueError(f"unknown DMA binding {reloc.symbol!r}")
        if (register == DST or bool(raw_binding)) != (reloc.symbol in outputs):
            raise ValueError(f"{transfer.name} DMA direction disagrees with the role of {reloc.symbol!r}")
        if flags[reloc.word_offset] != isa.io_relocation(segments.index(reloc.symbol)):
            raise ValueError(f"{transfer.name} DMA relocation flags do not name {reloc.symbol!r}")
        desc = buffers[reloc.symbol].desc
        desc.validate_feature()
        if any(extent > whole for extent, whole in
               zip((transfer.channels, transfer.height, transfer.width), desc.shape[1:])):
            raise ValueError(f"{transfer.name} DMA geometry leaves TensorDesc {reloc.symbol!r}")
        if (transfer.height > 1 and transfer.row != desc.row
                or transfer.channels > 1 and transfer.channel != desc.channel):
            raise ValueError(f"{transfer.name} DMA strides contradict TensorDesc {reloc.symbol!r}")
        end = addend + transfer.end
        if addend % isa.SURFACE_ROW_ALIGN or end > desc.storage_bytes:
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
                common = isa.Common
                geometry = (common.cout, common.cin, common.kh, common.kw)
                if tuple(field_value(values, field) for field in geometry) != layout.shape:
                    raise ValueError("sparse coefficient shape disagrees with the convolution")
            lanes = tuple(
                (field_value(values, offset) * 64, field_value(values, size) * 64 or 64)
                for enabled, offset, size in zip(
                    kernel.kernel_dma_src_coeff_dma_en,
                    kernel.kernel_dma_src_coeff_base_offset,
                    kernel.kernel_dma_src_coeff_mem_buffer_size,
                )
                if field_value(values, enabled)
            )
            if lanes != tuple(zip(layout.lane_offsets, layout.sparse_lanes or (layout.stride,) * layout.lanes)):
                raise ValueError("coefficient DMA lanes do not match their planned block")
        elif register == kernel.kernel_dma_lut_base.addr and layout.lut:
            length = field_value(values, kernel.nonlinear_lut_size) * 64
            if not length or not layout.base <= addend < addend + length <= layout.base + layout.size:
                raise ValueError("lookup table range leaves its planned block")
        else:
            raise ValueError(f"coefficient register {register:#x} read range is not decoded yet")


__all__ = ["field_value", "require_relocated", "validate"]
