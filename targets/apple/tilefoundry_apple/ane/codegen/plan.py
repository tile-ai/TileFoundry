"""Encode the native SDK's weight inputs, packing rules and image patch locations."""

import json
from math import prod

from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa

from . import hwx
from .hwx import coefficients, macho, relocations, validation


def initializer(values) -> str:
    return "{" + ", ".join(map(str, values)) + "}"


def field(record: macho.Record, name: str) -> int:
    return next(item.offset for item in record.fields if item.name == name)


class Tables:
    """Render named C++ constant arrays for the SDK."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.definitions: list[str] = []

    def array(self, type_name: str, suffix: str, elements) -> tuple[str, int]:
        """Declare a nonempty array and return its pointer and extent."""
        elements = tuple(elements)
        if not elements:
            return "nullptr", 0
        name = f"{self.symbol}_{suffix}"
        rows = ",\n  ".join(map(str, elements))
        self.definitions.append(f"static const {type_name} {name}[] = {{\n  {rows},\n}};")
        return name, len(elements)

    def nests(self, suffix: str, nests) -> tuple[str, int]:
        """Declare the axes and nests of a fixed-stride copy plan."""
        rows = []
        for index, nest in enumerate(nests):
            axes = self.array("AnePackingAxis", f"{suffix}_axes_{index}", (
                initializer((axis.extent, axis.source_step, axis.destination_bit_step))
                for axis in nest.axes
            ))
            rows.append(initializer((*axes, nest.source, nest.destination_bit)))
        return self.array("AnePackingNest", suffix, rows)


def block_rows(tables, ctx, image, inputs):
    """Describe each block's input windows and its fixed or sparse copy order."""
    for index, ((weight, bias, _, _, _), layout) in enumerate(ctx.coefficients.items()):
        def window(item, size):
            if item is None:
                return initializer((0, 0, 0))
            return initializer((inputs[item.constant.name], item.offset, size))

        prefix = f"block_{index}"
        weight_bytes = layout.lanes * layout.lane_bytes
        weight_shape = tuple(map(expr.static_dim_value, weight.constant.type.shape))
        palette = window(weight, weight_bytes) if layout.palette_bits else window(None, 0)
        sparse = bool(layout.sparse_lanes)
        if sparse and layout.palette_bits and weight.shape != weight_shape:
            palette = initializer((inputs[weight.constant.name], 0, 2 * prod(weight_shape)))
        lut = tables.array("uint8_t", f"{prefix}_lut", layout.lut)
        weight_nests = tables.nests(f"{prefix}_weights", () if sparse else layout.packing())
        bias_nests = tables.nests(f"{prefix}_bias", () if sparse else layout.packing(bias=True))
        passes = tables.array("AneSparsePass", f"{prefix}_passes", (
            initializer(item) for item in layout.sparse_passes()
        ) if sparse else ())
        columns = layout.shape[3]
        phases = tables.array("size_t", f"{prefix}_columns", (
            *range(0, columns, 2), *range(1, columns, 2),
        ) if sparse else ())
        limit = sparse_lane_limit(ctx, image, index) if sparse else 0
        yield initializer((
            window(weight, weight_bytes), window(bias, layout.lanes * layout.bias_bytes), palette, *lut,
            layout.palette_bytes, layout.palette_bits, layout.lanes, 0 if sparse else layout.stride,
            *weight_nests, *bias_nests, *passes, layout.shape[1], *phases, limit,
        ))


def sparse_lane_limit(ctx, image, index: int) -> int:
    """Record the tightest limit of the block's sparse convolution consumers."""
    offsets = tuple(ctx.coefficients)
    if any(
        validation.field_value(image.program.tds[td].values(), isa.Common.wout) > coefficients.MAX_LARGE_SPARSE_LANE_POSITIONS
        for key, td in ctx.weight_uses if offsets[index] == key
    ):
        return coefficients.LANE_MEMORY
    return isa.KernelDMA.kernel_dma_src_coeff_mem_buffer_size[0].mask


def patch_rows(image: hwx.Image, text_offset: int, symbol_offset: int, kernel_address: int):
    """Locate each weight-dependent TD and symbol field in the emitted prefix."""
    kernel = isa.KernelDMA
    lane_fields = {
        spec.addr: (kind, lane)
        for kind, group in (("lane_offset", kernel.kernel_dma_src_coeff_base_offset),
                            ("lane_size", kernel.kernel_dma_src_coeff_mem_buffer_size))
        for lane, spec in enumerate(group)
    }
    slots = hwx.base_slots(image.program)
    consumers = {}
    for reloc in image.coefficient_relocs:
        td, address, addend = slots[reloc.word_offset]
        block = reloc.coefficient
        layout = image.coefficients[block].layout
        yield (text_offset + 4 * reloc.word_offset, isa.COEFFICIENT_RELOCATIONS[address],
               "block_base", block, 0, addend - layout.base)
        if layout.sparse_lanes:
            consumers[td] = block
    for td, first, packet in relocations.packet_slots(image.program):
        if td not in consumers:
            continue
        for index, (address, _) in enumerate(packet.writes):
            if address in lane_fields:
                kind, lane = lane_fields[address]
                yield (text_offset + 4 * (first + index), 4, kind, consumers[td], lane, 0)

    lanes = [(block, lane) for block, item in enumerate(image.coefficients)
             for lane in range(item.layout.lanes)]
    lanes.sort(key=lambda item: item[1] != 0)
    first_symbol = symbol_offset + len(image.io) * macho.SYMBOL.size
    for index, (block, lane) in enumerate(lanes):
        offset = first_symbol + index * macho.SYMBOL.size + field(macho.SYMBOL, "value")
        yield (offset, 8, "lane_address", block, lane, kernel_address)


def image_fields(payload: bytes):
    """Find the HWX fields and template positions the SDK can change."""
    ranges = {}
    mapped_offsets = []
    mapped_widths = []
    cursor = macho.HEADER.size
    for _ in range(macho.HEADER.unpack(payload)["command_count"]):
        command = macho.COMMAND.unpack(payload, cursor)
        end = cursor + command["size"]
        if command["command"] == macho.LC_SEGMENT_64:
            segment = macho.SEGMENT.unpack(payload, cursor)
            name = segment["name"].rstrip(b"\0")
            if segment["offset"]:
                mapped_offsets.append(cursor + field(macho.SEGMENT, "offset"))
                mapped_widths.append(8)
            for index in range(segment["section_count"]):
                start = cursor + macho.SEGMENT.size + index * macho.SECTION.size
                if macho.SECTION.unpack(payload, start)["offset"]:
                    mapped_offsets.append(start + field(macho.SECTION, "offset"))
                    mapped_widths.append(4)
            ranges[name] = (cursor, end)
        elif command["command"] in (0x08, macho.LC_SYMTAB):
            ranges[command["command"]] = (cursor, end)
        cursor = end
    return ranges, mapped_offsets, mapped_widths


def image_plan(tables: Tables, image: hwx.Image, payload: bytes) -> tuple:
    """Emit the image offsets and patches for each dynamic field."""
    sparse = any(block.layout.sparse_lanes for block in image.coefficients)
    ranges, offsets, widths = image_fields(payload)
    kernel = ranges[b"__KERN_0"][0]
    kernel_section = kernel + macho.SEGMENT.size
    segment = macho.SEGMENT.unpack(payload, kernel)
    minimum = (1 if sparse else 2) * macho.PAGE
    basic = (
        kernel_section + field(macho.SECTION, "size"), kernel + field(macho.SEGMENT, "offset"),
        kernel + field(macho.SEGMENT, "vm_size"), kernel + field(macho.SEGMENT, "file_size"),
        minimum, macho.PAGE,
    )
    if not sparse:
        return ("nullptr", 0, initializer((*basic, *(0,) * 11, "nullptr", "nullptr", 0)))
    text_header = ranges[b"__TEXT"][0] + macho.SEGMENT.size
    text = macho.SECTION.unpack(payload, text_header)
    symbols = ranges[macho.LC_SYMTAB][0]
    symbol_offset = macho.SYMTAB.unpack(payload, symbols)["symbol_offset"]
    banner, command_end = ranges[0x08]
    digits = payload.index(b"--kernels=", banner, command_end) + len(b"--kernels=")
    metadata_end = text["reloc_offset"] + text["reloc_count"] * macho.RELOCATION.size
    patches = tables.array("AneCoefficientPatch", "patches", (
        initializer((off, width, f"AnePatchValue::{kind}", block, lane, addend))
        for off, width, kind, block, lane, addend in patch_rows(
            image, text["offset"], symbol_offset, segment["address"]
        )
    ))
    mapped, count = tables.array("size_t", "mapped_offsets", offsets)
    mapped_widths, _ = tables.array("uint8_t", "mapped_widths", widths)
    return (*patches, initializer((
        *basic, text["offset"], metadata_end, banner, digits, payload.index(b"\n", digits),
        payload.index(b"\0", digits) + 1, command_end, field(macho.HEADER, "command_size"),
        symbols + field(macho.SYMTAB, "symbol_offset"), symbols + field(macho.SYMTAB, "string_offset"),
        text_header + field(macho.SECTION, "reloc_offset"), mapped, mapped_widths, count,
    )))


def emit(symbol: str, ctx, image: hwx.Image, payload: bytes) -> tuple[str, str]:
    """Render the C++ table definitions and the plan pointer used by the launcher."""
    if not ctx.coefficients:
        return "", "nullptr"
    tables = Tables(symbol)
    inputs = {}
    rows = []
    for weight, bias, *_ in ctx.coefficients:
        for item in (weight, bias):
            if item is None or item.constant.name in inputs:
                continue
            name = item.constant.name
            inputs[name] = len(rows)
            shape = tuple(map(expr.static_dim_value, item.constant.type.shape))
            pointer, rank = tables.array("int64_t", f"shape_{len(rows)}", shape)
            rows.append(initializer((json.dumps(name), pointer, rank, 2 * prod(shape))))
    weights = tables.array("AneWeight", "weights", rows)
    blocks = tables.array("AneCoefficientBlock", "blocks", block_rows(tables, ctx, image, inputs))
    layout = image_plan(tables, image, payload)
    name = f"{symbol}_plan"
    tables.definitions.append(
        f"static const AneCoefficientPlan {name} = {initializer((1, *weights, *blocks, *layout))};"
    )
    return "\n".join(tables.definitions) + "\n", f"&{name}"


__all__ = ["emit"]
