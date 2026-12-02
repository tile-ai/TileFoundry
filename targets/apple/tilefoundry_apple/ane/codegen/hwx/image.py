"""H14 HWX image: a descriptor program, its I/O bindings and coefficients, laid out as bytes."""

from dataclasses import dataclass, replace

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import arith

from .bindings import BINDING_ROLE_INPUT, BINDING_ROLE_OUTPUT, TensorBinding
from .coefficients import COEFF_LANE_ALIGN, Coefficient, coefficient_section
from .macho import (
    COMMAND,
    HEADER,
    LC_SEGMENT_64,
    PAGE,
    PAGEZERO,
    SECTION,
    SEGMENT,
    SYMBOL,
    SYMTAB,
    VM_BASE,
    Section,
    Segment,
    first_page,
    load_command,
    symbol_table,
)
from .records import DEFAULT_RECORD_COUNT, TOOL_NAME, commands, symbols
from .relocations import CoefficientReloc, Reloc, relocation_table
from .validation import validate

TEXT_CONST_SIZE = 0x4000
TEXT_CONST_ALIGN = 0x40
KERNEL_SEGMENT = b"__KERN_0"


@dataclass(frozen=True)
class ScratchPlane:
    """One scheduled plane within the network's hidden DRAM allocation."""

    name: str
    base: int
    size: int


@dataclass(frozen=True)
class Image:
    """A complete H14 container assembled from a descriptor program and its bindings."""

    program: isa.Program
    io: tuple[TensorBinding, ...]
    relocs: tuple[Reloc, ...]
    procedure: str = "main"
    output_count: int = 1
    record_count: int = DEFAULT_RECORD_COUNT
    format_code: int | None = None
    kernel_symbol: str = "coeff"
    kernel_digest: str | tuple[str, ...] | None = None
    coefficients: tuple[Coefficient, ...] = ()
    coefficient_relocs: tuple[CoefficientReloc, ...] = ()
    tool: str = TOOL_NAME
    version: str = "1.0"
    layout: str = "canonical"
    compiler_banner: str | None = None
    source_info: str | None = None
    scratch: tuple[ScratchPlane, ...] = ()
    scratch_logical_bytes: int = 0
    text_constants: bytes = b""

    @property
    def scratch_bytes(self) -> int:
        """Size of the section covering all scheduled scratch planes."""
        return max((plane.base + plane.size for plane in self.scratch), default=0)

    def bindings(self) -> tuple[TensorBinding, ...]:
        """Assign VM addresses in the container's binding order."""
        count = self.output_count
        if type(count) is not int or not 0 <= count <= len(self.io):
            raise ValueError(f"output count {count!r} does not fit {len(self.io)} I/O buffers")
        split = len(self.io) - count
        inputs, outputs = self.io[:split], self.io[split:]
        binding_list: list[TensorBinding] = []
        address = VM_BASE + arith.align_up(self.scratch_bytes, PAGE)
        for role, group in ((BINDING_ROLE_OUTPUT, outputs), (BINDING_ROLE_INPUT, inputs)):
            for item in group:
                binding_list.append(replace(item, role=role))
        placed = []
        for item in sorted(binding_list, key=lambda binding: binding.name):
            placed.append(replace(item, address=address))
            address += item.size
        return tuple(placed)

    def to_bytes(self, *, skeleton: bool = False) -> bytes:
        """Validate the image, then lay out and encode the container.

        Virtual memory holds the surfaces from ``VM_BASE``, the text reservation and the
        coefficients. The text reservation holds the stream and the const section, in whole
        pages. The file holds the header, load commands, symbols, strings and relocations,
        then the text and kernel reservations from the first page that clears them, so a
        mapped segment's file offset is its address plus one slide. The kernel reservation
        is kept even without coefficients, and its section is the last one.
        """
        validate(self)
        bindings = self.bindings()
        text = self.program.to_bytes()
        kernel = (bytes(sum(block.layout.size for block in self.coefficients))
                  if skeleton else coefficient_section(self.coefficients))
        scratch_span = arith.align_up(self.scratch_bytes, PAGE)
        text_address = VM_BASE + scratch_span + sum(binding.size for binding in bindings)
        const_address = text_address + arith.align_up(len(text), TEXT_CONST_ALIGN)
        const_size = len(self.text_constants) or TEXT_CONST_SIZE
        const_offset = const_address - text_address
        text_span = arith.align_up(const_offset + const_size, PAGE)
        kernel_address = text_address + text_span
        sparse = any(coefficient.layout.sparse_lanes for coefficient in self.coefficients)
        minimum = PAGE if sparse else 2 * PAGE
        kernel_span = max(minimum, arith.align_up(len(kernel), PAGE))
        text_segment = Segment(b"__TEXT", text_address, text_span, 5, (
            Section(b"__text", text_address, len(text), PAGE, 0x28, len(self.coefficient_relocs)),
            Section(b"__const", const_address, const_size, TEXT_CONST_ALIGN, 0x26),
        ), mapped=True)
        kernel_segment = Segment(KERNEL_SEGMENT, kernel_address, kernel_span, 1, (
            Section(b"__kern_0", kernel_address, len(kernel), COEFF_LANE_ALIGN, 0x26),
        ), mapped=True)
        hidden = (Segment(b"__DATA", VM_BASE, scratch_span, 3, (
            Section(b"__bss", VM_BASE, self.scratch_bytes, TEXT_CONST_ALIGN, 0x25),
        )),) if scratch_span else ()
        segments = (PAGEZERO, *hidden, *(binding.segment() for binding in bindings), text_segment)
        segments += (kernel_segment,) if kernel else ()
        kernel_section = sum(len(segment.sections) for segment in segments)
        records = commands(
            self, bindings, text, kernel, text_address, const_address, kernel_address
        )
        names, strings = symbol_table(symbols(self, bindings, kernel_address, kernel_section))
        relocations = relocation_table(self.program, self.coefficient_relocs, kernel_section)
        command_size = sum(segment.command_size for segment in segments)
        command_size += sum(map(len, records)) + SYMTAB.size
        symbol_offset = HEADER.size + command_size
        string_offset = symbol_offset + len(names)
        string_end = string_offset + len(strings)
        relocation_offset = arith.align_up(string_end, 8) if sparse else string_end
        text_offset = first_page(relocation_offset + len(relocations), len(bindings))
        slide = text_offset - text_address
        metadata = b"".join((
            HEADER.pack(command_count=len(segments) + len(records) + 1, command_size=command_size),
            *(segment.command(slide, relocation_offset) for segment in segments),
            *records,
            load_command(
                SYMTAB, symbol_offset=symbol_offset, symbol_count=len(names) // SYMBOL.size,
                string_offset=string_offset, string_size=len(strings),
            ),
            names,
            strings,
            bytes(relocation_offset - string_end),
            relocations,
        ))
        return (
            metadata.ljust(text_offset, b"\0")
            + (text.ljust(const_offset, b"\0") + self.text_constants).ljust(text_span, b"\0")
            + kernel.ljust(kernel_span, b"\0")
        )


def coefficient_range(payload: bytes) -> tuple[int, int]:
    """Locate the coefficient section's file offset and exact byte length."""
    cursor = HEADER.size
    for _ in range(HEADER.unpack(payload)["command_count"]):
        command = COMMAND.unpack(payload, cursor)
        if command["command"] == LC_SEGMENT_64:
            segment = SEGMENT.unpack(payload, cursor)
            if segment["name"].rstrip(b"\0") == KERNEL_SEGMENT:
                section = SECTION.unpack(payload, cursor + SEGMENT.size)
                start, size = section["offset"], section["size"]
                if (segment["section_count"] != 1 or section["name"].rstrip(b"\0") != b"__kern_0"
                        or not start or not size or start != segment["offset"]
                        or size > segment["file_size"] or start + size > len(payload)):
                    raise ValueError("invalid image coefficient section")
                return start, size
        cursor += command["size"]
    raise ValueError("image has no coefficient segment")


def coefficient_offset(payload: bytes) -> int:
    return coefficient_range(payload)[0]


__all__ = ["Image", "ScratchPlane", "coefficient_offset", "coefficient_range"]
