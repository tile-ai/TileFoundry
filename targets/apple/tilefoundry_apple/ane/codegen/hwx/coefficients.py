"""H14 coefficient layouts and lane packing shared by every container consumer."""

import struct
from dataclasses import dataclass
from itertools import accumulate, product

from tilefoundry_apple.ane.ir.tir.ne import nonlinear
from tilefoundry_apple.ane.isa import arith, intrinsic, rules

MAX_COEFF_LANES = 16
COEFF_LANE_ALIGN = 64
LANE_PASS_OUTPUTS = 1 << rules.OCG_MAX
LANE_MEMORY = 0x10000
PALETTE_BITS = (4, 6, 8)


@dataclass(frozen=True)
class PackingAxis:
    """A loop extent with a source byte stride and a destination bit stride."""

    extent: int
    source_step: int
    destination_bit_step: int


@dataclass(frozen=True)
class PackingNest:
    """Packing axes and the source byte and destination bit of the first iteration."""

    axes: tuple[PackingAxis, ...]
    source: int
    destination_bit: int


@dataclass(frozen=True)
class CoefficientLayout:
    """One OIHW tensor's byte range within the coefficient section.

    Each lane holds the optional lookup table and palette, then its passes. A lane computes
    at most ``LANE_PASS_OUTPUTS`` outputs a pass: each pass gives every lane an equal share
    of the next ``lanes * LANE_PASS_OUTPUTS`` channels, the last pass what remains. A pass
    holds one fp16 bias word per output when the convolution adds a bias, then its weights.
    A depthwise layout gives output ``slot * lanes + lane`` to slot ``slot`` of lane
    ``lane``, each slot its bias word, if any, then its kernel. A palette, padded to 64
    bytes, holds the window's distinct values in ascending order; weights are packed indices.
    """

    shape: tuple[int, int, int, int]
    base: int = 0
    lut: bytes = b""
    bias: bool = False
    depthwise: bool = False
    palette_bits: int = 0
    sparse_lanes: tuple[int, ...] = ()
    sparse_stride_height: int = 1
    sparse_codebook: bytes = b""
    whole_row: bool = False

    def __post_init__(self) -> None:
        if len(self.shape) != 4 or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("coefficient shape must have four positive static extents")
        if type(self.base) is not int or self.base < 0 or self.base % COEFF_LANE_ALIGN:
            raise ValueError("coefficient base must be a nonnegative 64-byte offset")
        if self.depthwise and self.shape[1] != 1:
            raise ValueError("depthwise coefficients take one input channel per output channel")
        if self.shape[0] % self.lanes:
            raise ValueError(
                f"output channels {self.shape[0]} do not split into {self.lanes} lanes"
            )
        if self.lut and len(self.lut) != intrinsic.NE_LUT_BYTES:
            raise ValueError(f"lookup table must hold {intrinsic.NE_LUT_BYTES} bytes")
        taps = self.shape[1] * self.shape[2] * self.shape[3]
        if self.palette_bits and (
            self.palette_bits not in PALETTE_BITS or self.depthwise
            or any(outputs * taps * self.palette_bits % 8 for _, outputs in self.passes)
        ):
            raise ValueError(
                f"a {self.palette_bits}-bit palette over {self.shape} coefficients"
                f"{' of a depthwise convolution' if self.depthwise else ''} is not decoded yet"
            )
        if self.streamed and not (
            self.palette_bits == 6 and not self.depthwise and self.shape[2:] == (1, 1)
            and (self.shape[:2], self.bias, self.lut) in (
                ((5120, 1280), True, nonlinear.TABLES[nonlinear.Nonlinear.GELU]),
                ((5120, 1280), True, b""),
                ((1280, 5120), True, b""),
                ((1280, 1280), True, b""),
                ((1280, 1280), False, b""),
            )
        ):
            raise ValueError(
                f"coefficient lane of {self.stride} bytes above {LANE_MEMORY} is not decoded yet"
            )
        if self.whole_row and (self.shape not in ((256, 1280, 1, 1), (1024, 1280, 1, 1))
                              or self.palette_bits != 6 or self.lut or self.depthwise or self.sparse_lanes):
            raise ValueError("whole-row coefficients require the verified p6 projection windows")
        if (not self.bias and not self.depthwise and not self.streamed and not self.whole_row
                and sum(count for count, _ in self.passes) > 1):
            raise ValueError("coefficients of more than one pass without a bias are not decoded yet")

    @property
    def streamed(self) -> bool:
        """Whether the lane exceeds the legacy coefficient layout limit."""
        return self.stride > LANE_MEMORY

    @property
    def lanes(self) -> int:
        """The number of output-channel lanes."""
        return min(MAX_COEFF_LANES, self.shape[0])

    @property
    def lane_bytes(self) -> int:
        """Unpadded weight bytes consumed by one lane."""
        outputs, inputs, kh, kw = self.shape
        return outputs // self.lanes * inputs * kh * kw * 2

    @property
    def stored_bytes(self) -> int:
        """The bytes one lane stores its weights in: fp16 values, or palette indices."""
        return self.lane_bytes * (self.palette_bits or 16) // 16

    @property
    def palette_bytes(self) -> int:
        """The bytes of one lane's palette of ``2**palette_bits`` fp16 values, padded."""
        return arith.align_up(2 << self.palette_bits, COEFF_LANE_ALIGN) if self.palette_bits else 0

    @property
    def stride(self) -> int:
        """The aligned byte stride between consecutive lanes."""
        return arith.align_up(
            len(self.lut) + self.palette_bytes + self.bias_bytes + self.stored_bytes, COEFF_LANE_ALIGN
        )

    @property
    def size(self) -> int:
        """The complete padded byte range of this tensor."""
        return sum(self.sparse_lanes) if self.sparse_lanes else self.lanes * self.stride

    @property
    def lane_offsets(self) -> tuple[int, ...]:
        """Byte positions relative to the first lane of the block."""
        return tuple(accumulate(self.sparse_lanes[:-1], initial=0)) if self.sparse_lanes else tuple(
            lane * self.stride for lane in range(self.lanes)
        )

    @property
    def bias_bytes(self) -> int:
        """The bias bytes of one lane: one fp16 word per lane output, or none."""
        return self.shape[0] // self.lanes * 2 if self.bias else 0

    @property
    def slot_bytes(self) -> int:
        """The bytes of one depthwise slot: its bias word, if any, and its kernel."""
        return (self.bias + self.shape[2] * self.shape[3]) * 2

    @property
    def passes(self) -> tuple[tuple[int, int], ...]:
        """Runs of equal passes in output order, as ``(passes, outputs per lane)``."""
        full, rest = divmod(self.shape[0] // self.lanes, LANE_PASS_OUTPUTS)
        return tuple(run for run in ((full, LANE_PASS_OUTPUTS), (1, rest)) if all(run))

    def depthwise_axes(self, bias: bool) -> tuple[PackingAxis, ...]:
        """Loop rules in lane, slot, kernel row, kernel column order, or lane, slot for the bias."""
        _, _, kh, kw = self.shape
        per_lane = self.shape[0] // self.lanes
        if bias:
            return (
                PackingAxis(self.lanes, 2, self.stride * 8),
                PackingAxis(per_lane, self.lanes * 2, self.slot_bytes * 8),
            )
        return (
            PackingAxis(self.lanes, kh * kw * 2, self.stride * 8),
            PackingAxis(per_lane, self.lanes * kh * kw * 2, self.slot_bytes * 8),
            PackingAxis(kh, kw * 2, kw * 16),
            PackingAxis(kw, 2, 16),
        )

    def packing(self, bias: bool = False) -> tuple[PackingNest, ...]:
        """The weights' or bias words' loop nests, one per run of equal passes.

        A weight nest runs pass, lane, input, kernel row, kernel column and pass output; a
        bias nest runs pass, lane and pass output. A depthwise layout has one nest of its
        ``depthwise_axes``; a layout without a bias has no bias nest.
        """
        if bias and not self.bias:
            return ()
        if self.depthwise:
            first = len(self.lut) if bias else len(self.lut) + 2 * self.bias
            return (PackingNest(self.depthwise_axes(bias), 0, first * 8),)
        _, inputs, kh, kw = self.shape
        taps = inputs * kh * kw
        span = 1 if bias else taps
        bits = self.palette_bits or 16
        nests, first, offset = [], 0, (len(self.lut) + self.palette_bytes) * 8
        for count, outputs in self.passes:
            block = outputs * (taps * bits + 16 * self.bias)
            axes = (
                PackingAxis(count, self.lanes * outputs * span * 2, block),
                PackingAxis(self.lanes, outputs * span * 2, self.stride * 8),
            )
            if bias:
                nests.append(
                    PackingNest((*axes, PackingAxis(outputs, 2, 16)), first * 2, offset)
                )
            else:
                kernel = (
                    PackingAxis(inputs, kh * kw * 2, kh * kw * outputs * bits),
                    PackingAxis(kh, kw * 2, kw * outputs * bits),
                    PackingAxis(kw, 2, outputs * bits),
                    PackingAxis(outputs, taps * 2, bits),
                )
                nests.append(
                    PackingNest(
                        (*axes, *kernel), first * taps * 2, offset + outputs * 16 * self.bias
                    )
                )
            first += count * self.lanes * outputs
            offset += count * block
        return tuple(nests)

    def writer_body(self, bias: bool = False, offset: int = 0) -> str:
        """Generate constant-bound C++ loops from the same nests as offline packing.

        The loops read the window that starts *offset* bytes into the source tensor. A
        palette's weights first collect the window's distinct values in ascending order,
        refusing more than ``2**palette_bits``, copy them to every lane and store indices.
        """
        indexed = self.palette_bits and not bias
        lines = []
        if indexed:
            lines += [
                "  {",
                "  auto order = [](unsigned v) { return v & 0x8000u ? ~v & 0xFFFFu : v | 0x8000u; };",
                f"  uint16_t palette[{1 << self.palette_bits}] = {{0}};",
                "  size_t count = 0;",
                f"  for (size_t i = 0; i < {self.lanes * self.lane_bytes // 2}; ++i) {{",
                "    uint16_t value;",
                f"    std::memcpy(&value, source + {offset} + 2 * i, 2);",
                "    size_t at = 0;",
                "    while (at < count && palette[at] != value) ++at;",
                "    if (at < count) continue;",
                f"    if (count == {1 << self.palette_bits}) return ANE_BAD_ARGUMENT;",
                "    for (at = count++; at > 0 && order(palette[at - 1]) > order(value); --at)",
                "      palette[at] = palette[at - 1];",
                "    palette[at] = value;",
                "  }",
                f"  for (size_t lane = 0; lane < {self.lanes}; ++lane)",
                f"    std::memcpy(coefficients + {self.base + len(self.lut)} + lane * {self.stride}, "
                "palette, 2 * count);",
            ]
        for nest in self.packing(bias):
            for index, axis in enumerate(nest.axes):
                lines.append(
                    f"  for (size_t i{index} = 0; i{index} < {axis.extent}; ++i{index}) {{"
                )
            source = " + ".join(
                f"i{index} * {axis.source_step}" for index, axis in enumerate(nest.axes)
            )
            destination = " + ".join(
                f"i{index} * {axis.destination_bit_step}" for index, axis in enumerate(nest.axes)
            )
            if indexed:
                lines += [
                    "    uint16_t value;",
                    f"    std::memcpy(&value, source + {offset + nest.source} + {source}, 2);",
                    "    unsigned at = 0;",
                    "    while (palette[at] != value) ++at;",
                    f"    size_t bit = {nest.destination_bit} + {destination};",
                    "    unsigned shift = bit % 8;",
                    f"    uint8_t *byte = coefficients + {self.base} + bit / 8;",
                    f"    unsigned mask = {(1 << self.palette_bits) - 1}u << shift;",
                    "    unsigned packed = at << shift;",
                    "    byte[0] = static_cast<uint8_t>((byte[0] & ~mask) | packed);",
                ]
                if self.palette_bits == 6:
                    lines += [
                        "    if (shift + 6 > 8)",
                        "      byte[1] = static_cast<uint8_t>((byte[1] & ~(mask >> 8)) | (packed >> 8));",
                    ]
            else:
                lines.append(
                    f"    std::memcpy(coefficients + {self.base + nest.destination_bit // 8} "
                    f"+ ({destination}) / 8, "
                    f"source + {offset + nest.source} + {source}, 2);"
                )
            lines.extend("  }" for _ in nest.axes)
        if indexed:
            lines.append("  }")
        return "\n".join(lines)


@dataclass(frozen=True)
class Coefficient:
    """Weight and bias values bound to the same layout used by emission, symbols and relocations."""

    layout: CoefficientLayout
    values: bytes
    bias: bytes = b""

    def validate(self) -> None:
        """Require a complete tensor and, for a layout with a bias, a complete bias."""
        if len(self.values) != self.layout.lanes * self.layout.lane_bytes:
            raise ValueError("coefficient bytes do not match the declared shape")
        if len(self.bias) != self.layout.lanes * self.layout.bias_bytes:
            raise ValueError("bias bytes do not match the layout's output channels")

    def pack(self) -> bytes:
        """Reorder little-endian fp16 values into aligned lane streams led by the table and bias.

        A palette layout leads each lane's passes with ``palette`` of the values and stores
        each weight as its index there.
        """
        self.validate()
        layout = self.layout
        if layout.sparse_lanes:
            lanes = self.pack_sparse()
            if tuple(map(len, lanes)) != layout.sparse_lanes:
                raise ValueError("sparse coefficient bytes disagree with the planned lane lengths")
            return b"".join(lanes)
        bits = layout.palette_bits
        table = palette(self.values, bits) if bits else ()
        index_by_value = {value: index for index, value in enumerate(table)}
        head = layout.lut + struct.pack(f"<{len(table)}H", *table)
        out = bytearray(layout.size)
        for lane in range(layout.lanes):
            out[lane * layout.stride : lane * layout.stride + len(head)] = head
        for values, bias in ((self.values, False), (self.bias, True)):
            for nest in layout.packing(bias):
                for indices in product(*(range(axis.extent) for axis in nest.axes)):
                    source = nest.source + sum(
                        index * axis.source_step
                        for index, axis in zip(indices, nest.axes, strict=True)
                    )
                    destination = nest.destination_bit + sum(
                        index * axis.destination_bit_step
                        for index, axis in zip(indices, nest.axes, strict=True)
                    )
                    if bits and not bias:
                        value = int.from_bytes(values[source : source + 2], "little")
                        write_index(out, destination, index_by_value[value], bits)
                    else:
                        byte = destination // 8
                        out[byte : byte + 2] = values[source : source + 2]
        return bytes(out)

    def pack_sparse(self) -> tuple[bytes, ...]:
        """Pack the sparse lane streams before the layout knows their lengths."""
        self.validate()
        bits = self.layout.palette_bits
        codebook = self.layout.sparse_codebook
        if bits and not codebook:
            codebook = palette_data(self.values, bits)
        return sparse_stride2_lanes(self.layout.shape, self.values, bias=self.bias,
                                    lut=self.layout.lut, codebook=codebook,
                                    stride_height=self.layout.sparse_stride_height)


@dataclass(frozen=True)
class PaletteWindow:
    """Pack one output window, preserving the source tensor's full p6 codebook."""

    layout: CoefficientLayout
    codebook: bytes
    indices: bytes
    bias: bytes
    start: int

    def validate(self) -> None:
        out, cin, _, _ = self.layout.shape
        if (not self.layout.whole_row or (self.start, out) not in ((0, 1024), (1024, 256))
                or len(self.codebook) != 128 or len(self.indices) != 1280 * cin
                or len(self.bias) != (2560 if self.layout.bias else 0)
                or max(self.indices) > 63):
            raise ValueError("invalid whole-row p6 codebook, indices, or bias")

    def pack(self) -> bytes:
        """Write 16 lanes with their codebook followed by successive 16-channel passes."""
        import numpy as np

        self.validate()
        out, cin, _, _ = self.layout.shape
        steps = np.arange(6, dtype=np.uint8)
        values = np.frombuffer(self.indices, dtype=np.uint8).reshape(1280, cin)
        weights = values[self.start : self.start + out].reshape(-1, 16, 16, cin)
        lanes = np.packbits((weights.transpose(1, 0, 3, 2)[..., None] >> steps) & 1,
                            bitorder="little").reshape(16, out // 256, -1)
        biases = np.frombuffer(self.bias, dtype="<u2")[self.start : self.start + out] if self.bias else None
        if biases is not None:
            biases = biases.reshape(-1, 16, 16).transpose(1, 0, 2)
        data = []
        for lane in range(16):
            contents = bytearray(self.codebook)
            for step, weights in enumerate(lanes[lane]):
                if biases is not None:
                    contents.extend(biases[lane, step].tobytes())
                contents.extend(weights.tobytes())
            data.append(bytes(contents).ljust(self.layout.stride, b"\0"))
        return b"".join(data)


def sparse_stride2_lanes(
    shape: tuple[int, int, int, int],
    values: bytes,
    *,
    bias: bytes = b"",
    lut: bytes = b"",
    codebook: bytes = b"",
    stride_height: int = 1,
) -> tuple[bytes, ...]:
    """Pack H1 FP16 or p6 stride-two coefficients, returning each lane's actual length.

    With a codebook, its source order defines the six-bit indices. Each pass
    prefixes its bias and a 24-bit payload byte count. The payload interleaves
    16-slot presence masks with nonzero coefficients and rounds only at the
    end of the pass. The returned lanes already include their 64-byte padding.
    """
    outputs, inputs, kh, kw = shape
    lanes = min(outputs, MAX_COEFF_LANES)
    if (lanes < 1 or inputs <= 0 or outputs % lanes or kh != 1 or kw not in (1, 3)
            or stride_height not in (1, 2)):
        raise ValueError("sparse stride-two coefficient geometry is not decoded yet")
    if len(values) != 2 * outputs * inputs * kw or len(bias) not in (0, 2 * outputs):
        raise ValueError("sparse coefficient bytes do not match the weight or bias shape")
    if len(lut) not in (0, intrinsic.NE_LUT_BYTES) or len(codebook) not in (0, 2 * (1 << 6)):
        raise ValueError("sparse convolution needs a 128-byte LUT or six-bit codebook when present")
    weights = struct.unpack(f"<{outputs * inputs * kw}H", values)
    indices = {}
    for i, (word,) in enumerate(struct.iter_unpack("<H", codebook)):
        indices.setdefault(word, i)
    value_bits = 6 if codebook else 16
    phases = (*range(0, kw, 2), *range(1, kw, 2))
    per_lane = outputs // lanes
    packed_lanes = []
    for lane in range(lanes):
        packed = bytearray(lut + codebook)
        for first in range(0, per_lane, LANE_PASS_OUTPUTS):
            count = min(LANE_PASS_OUTPUTS, per_lane - first)
            output = first * lanes + lane * count
            if bias:
                packed.extend(bias[2 * output : 2 * (output + count)])
            width = max(8, max(count, 2) * (1 << (kw - 1).bit_length()) * stride_height)
            slots = [0] * (inputs * width)
            for channel in range(inputs):
                for phase, column in enumerate(phases):
                    for position in range(count):
                        source = ((output + position) * inputs + channel) * kw + column
                        slots[channel * width + phase * max(count, 2) + position] = weights[source]

            payload, pending, pending_bits = bytearray(), 0, 0
            for start in range(0, len(slots), 16):
                mask, record, record_bits = 0, 0, 16
                for slot, word in enumerate(slots[start : start + 16]):
                    if word & 0x7FFF:
                        mask |= 1 << slot
                        value = indices.get(word) if codebook else word
                        if value is None:
                            raise ValueError(f"fp16 coefficient {word:#06x} is absent from the codebook")
                        record |= value << record_bits
                        record_bits += value_bits
                pending |= (mask | record) << pending_bits
                pending_bits += record_bits
                whole_bytes = pending_bits // 8
                payload.extend((pending & ((1 << (8 * whole_bytes)) - 1)).to_bytes(whole_bytes, "little"))
                pending >>= 8 * whole_bytes
                pending_bits %= 8
            if pending_bits:
                payload.append(pending)
            packed.extend(len(payload).to_bytes(3, "little"))
            packed.extend(payload)
        packed.extend(bytes(-len(packed) % COEFF_LANE_ALIGN))
        packed_lanes.append(bytes(packed))
    return tuple(packed_lanes)


def write_index(out: bytearray, bit_offset: int, index: int, bits: int) -> None:
    """Write one index into unused bits in a zero-initialized lane stream."""
    byte, shift = divmod(bit_offset, 8)
    packed = index << shift
    out[byte] |= packed & 0xFF
    if shift + bits > 8:
        out[byte + 1] |= packed >> 8


def palette_data(values: bytes, bits: int) -> bytes:
    """Serialize the distinct fp16 values and pad the allocated palette."""
    table = palette(values, bits)
    return struct.pack(f"<{len(table)}H", *table).ljust(arith.align_up(2 << bits, COEFF_LANE_ALIGN), b"\0")


def palette(values: bytes, bits: int) -> tuple[int, ...]:
    """The distinct fp16 bit patterns of *values* in ascending order, -0 before +0.

    More than ``2**bits`` of them is an error: the weights do not fit the palette.
    """
    patterns = sorted(
        set(struct.unpack(f"<{len(values) // 2}H", values)),
        key=lambda value: ~value & 0xFFFF if value & 0x8000 else value | 0x8000,
    )
    if len(patterns) > 1 << bits:
        raise ValueError(f"{len(patterns)} distinct weights do not fit a {bits}-bit palette")
    return tuple(patterns)


def coefficient_section(coefficients: tuple[Coefficient | PaletteWindow, ...]) -> bytes:
    """Pack the blocks back to back; each block's planned base is its offset in the section."""
    return b"".join(coefficient.pack() for coefficient in coefficients)


__all__ = [
    "COEFF_LANE_ALIGN", "Coefficient", "CoefficientLayout", "coefficient_section", "sparse_stride2_lanes",
]
