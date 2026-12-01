"""H14 coefficient layouts and lane packing shared by every container consumer."""

import struct
from dataclasses import dataclass
from enum import Enum
from itertools import accumulate

import numpy as np

from tilefoundry_apple.ane.ir.tir.ne import nonlinear
from tilefoundry_apple.ane.isa import arith, intrinsic, rules

MAX_COEFF_LANES = 16
COEFF_LANE_ALIGN = 64
LANE_PASS_OUTPUTS = 1 << rules.OCG_MAX
LANE_MEMORY = 0x10000
STREAMED_LANE_LIMIT = 308_096
PALETTE_BITS = (4, 6, 8)


class Encoding(Enum):
    DENSE = "dense"
    PALETTE = "palette"
    SPARSE = "sparse"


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
    sparse_stride_height: int = 0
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
        outputs, inputs, _, _ = self.shape
        if self.streamed and not (
            self.stride <= STREAMED_LANE_LIMIT and self.palette_bits == 6 and self.shape[2:] == (1, 1)
            and self.lanes == MAX_COEFF_LANES and max(outputs, inputs) in (
                min(outputs, inputs), 4 * min(outputs, inputs),
            )
            and self.lut in (b"", nonlinear.TABLES[nonlinear.Nonlinear.GELU])
        ):
            raise ValueError(
                f"coefficient lane of {self.stride} bytes above {LANE_MEMORY} is not decoded yet"
            )
        if self.whole_row and (
            self.palette_bits != 6 or self.shape[2:] != (1, 1) or self.lut
            or self.lanes != MAX_COEFF_LANES or self.shape[0] % (self.lanes * LANE_PASS_OUTPUTS)
            or self.sparse_stride_height or self.sparse_lanes or self.streamed
        ):
            raise ValueError("whole-row coefficients require p6 pointwise windows of complete lane passes")
        if (not self.bias and not self.depthwise and not self.streamed and not self.whole_row
                and sum(count for count, _ in self.passes) > 1):
            raise ValueError("coefficients of more than one pass without a bias are not decoded yet")

    @property
    def encoding(self) -> Encoding:
        if self.sparse_stride_height:
            return Encoding.SPARSE
        return Encoding.PALETTE if self.palette_bits else Encoding.DENSE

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

    def validate_bytes(self, weights: bytes, bias: bytes, *, indexed: bool = False) -> None:
        if len(weights) * (2 if indexed else 1) != self.lanes * self.lane_bytes:
            raise ValueError("coefficient bytes do not match the declared shape")
        if len(bias) != self.lanes * self.bias_bytes:
            raise ValueError("bias bytes do not match the layout's output channels")

    def pack_lanes(
        self, weights: bytes, bias: bytes = b"", *, codebook: bytes = b""
    ) -> tuple[bytes, ...]:
        """Pack complete lanes from fp16 weights or preindexed weights with their codebook.

        The weight axes of each non-sparse pass are contiguous in destination order.
        """
        self.validate_bytes(weights, bias, indexed=bool(codebook))
        if self.encoding == Encoding.SPARSE:
            return self._pack_sparse(weights, bias)
        bits = self.palette_bits
        if codebook:
            if not bits or len(codebook) != self.palette_bytes or max(weights) >= 1 << bits:
                raise ValueError("invalid coefficient codebook or indices")
            values = np.frombuffer(weights, dtype=np.uint8).astype("<u2")
        else:
            values = np.frombuffer(weights, dtype="<u2")
            if bits:
                table = palette(weights, bits)
                codebook = struct.pack(f"<{len(table)}H", *table)
                indices = np.zeros(1 << 16, dtype="<u2")
                indices[list(table)] = range(len(table))
                values = indices[values]
        head = self.lut + codebook
        data = bytearray(self.size)
        for offset in self.lane_offsets:
            data[offset : offset + len(head)] = head
        for source, biased in ((values, False), (bias, True)):
            width = 16 if biased else bits or 16
            for nest in self.packing(biased):
                shape = tuple(axis.extent for axis in nest.axes)
                words = np.ndarray(shape, "<u2", source, nest.source,
                                   strides=tuple(axis.source_step for axis in nest.axes))
                strides = tuple(axis.destination_bit_step for axis in nest.axes)
                if width == 16:
                    target = np.ndarray(shape, "<u2", data, nest.destination_bit // 8,
                                        strides=tuple(step // 8 for step in strides))
                    target[...] = words
                else:
                    shifts = np.arange(width, dtype=np.uint16)
                    bits_by_pass = ((words[..., None] >> shifts) & 1).reshape(*shape[:2], -1)
                    packed = np.packbits(bits_by_pass, axis=-1, bitorder="little")
                    target = np.ndarray(packed.shape, np.uint8, data, nest.destination_bit // 8,
                                        strides=(*(step // 8 for step in strides[:2]), 1))
                    target[...] = packed
        return tuple(bytes(data[offset : offset + self.stride]) for offset in self.lane_offsets)

    def _pack_sparse(self, values: bytes, bias: bytes) -> tuple[bytes, ...]:
        """Pack each pass's 16-slot presence masks and values before sizing aligned lanes."""
        outputs, inputs, kh, kw = self.shape
        lanes = self.lanes
        if (kh != 1 or kw not in (1, 3) or self.sparse_stride_height not in (1, 2)
                or self.palette_bits not in (0, 6) or self.depthwise):
            raise ValueError("sparse stride-two coefficient geometry is not decoded yet")
        codebook = self.sparse_codebook or (palette_data(values, self.palette_bits) if self.palette_bits else b"")
        if len(codebook) != self.palette_bytes:
            raise ValueError("sparse convolution needs a complete six-bit codebook when present")
        weights = struct.unpack(f"<{len(values) // 2}H", values)
        indices = {}
        for i, (word,) in enumerate(struct.iter_unpack("<H", codebook)):
            indices.setdefault(word, i)
        value_bits = self.palette_bits or 16
        phases = (*range(0, kw, 2), *range(1, kw, 2))
        per_lane = outputs // lanes
        packed_lanes = []
        for lane in range(lanes):
            packed = bytearray(self.lut + codebook)
            for first in range(0, per_lane, LANE_PASS_OUTPUTS):
                count = min(LANE_PASS_OUTPUTS, per_lane - first)
                output = first * lanes + lane * count
                if bias:
                    packed.extend(bias[2 * output : 2 * (output + count)])
                width = max(8, max(count, 2) * (1 << (kw - 1).bit_length()) * self.sparse_stride_height)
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


@dataclass(frozen=True)
class Coefficient:
    """Values bound to a layout used by emission, symbols and relocations."""

    layout: CoefficientLayout
    values: bytes
    bias: bytes = b""

    def validate(self) -> None:
        self.layout.validate_bytes(self.values, self.bias)

    def pack(self) -> bytes:
        lanes = self.layout.pack_lanes(self.values, self.bias)
        if self.layout.sparse_lanes and tuple(map(len, lanes)) != self.layout.sparse_lanes:
            raise ValueError("sparse coefficient bytes disagree with the planned lane lengths")
        return b"".join(lanes)

    def pack_sparse(self) -> tuple[bytes, ...]:
        """Plan the lane lengths before constructing the coefficient block."""
        return self.layout.pack_lanes(self.values, self.bias)


@dataclass(frozen=True)
class PaletteWindow:
    """Adapt a shared preindexed tensor to the layout of one output window."""

    layout: CoefficientLayout
    codebook: bytes
    indices: bytes
    bias: bytes
    start: int

    def validate(self) -> None:
        out, cin, _, _ = self.layout.shape
        if not self.layout.whole_row:
            raise ValueError("preindexed projection windows require a whole-row layout")
        pass_channels = self.layout.lanes * LANE_PASS_OUTPUTS
        pass_bytes = (self.layout.stored_bytes + self.layout.bias_bytes) // (out // pass_channels)
        capacity = (LANE_MEMORY - self.layout.palette_bytes) // pass_bytes * pass_channels
        if (self.start < 0 or self.start % capacity or out != min(capacity, cin - self.start)
                or len(self.codebook) != self.layout.palette_bytes or len(self.indices) != cin * cin
                or len(self.bias) != (2 * cin if self.layout.bias else 0)
                or max(self.indices) >= 1 << self.layout.palette_bits):
            raise ValueError("invalid whole-row p6 codebook, indices, or bias")

    def pack(self) -> bytes:
        self.validate()
        out, cin, _, _ = self.layout.shape
        end = self.start + out
        return b"".join(self.layout.pack_lanes(
            self.indices[self.start * cin : end * cin], self.bias[2 * self.start : 2 * end],
            codebook=self.codebook,
        ))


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
    "COEFF_LANE_ALIGN", "Coefficient", "CoefficientLayout", "Encoding", "coefficient_section",
]
