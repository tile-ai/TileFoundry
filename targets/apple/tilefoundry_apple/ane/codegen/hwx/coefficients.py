"""H14 coefficient layouts and lane packing shared by every container consumer."""

from dataclasses import dataclass
from itertools import product

from tilefoundry_apple.ane.isa import arith, intrinsic, rules

MAX_COEFF_LANES = 16
COEFF_LANE_ALIGN = 64
LUT_WEIGHT_BYTES = 0x80
LANE_PASS_OUTPUTS = 1 << rules.OCG_MAX
LANE_MEMORY = 0x10000


@dataclass(frozen=True)
class PackingAxis:
    """A loop extent and its source/destination byte strides for one packing axis."""

    extent: int
    source_step: int
    destination_step: int


@dataclass(frozen=True)
class PackingNest:
    """Packing axes and the source and destination bytes their first iteration copies."""

    axes: tuple[PackingAxis, ...]
    source: int
    destination: int


@dataclass(frozen=True)
class CoefficientLayout:
    """One OIHW tensor's byte range within the coefficient section.

    Each lane holds the optional lookup table, then its passes. A lane computes at most
    ``LANE_PASS_OUTPUTS`` output channels in a pass: each pass gives every lane an equal
    share of the next ``lanes * LANE_PASS_OUTPUTS`` channels, the last pass what remains.
    A pass holds one fp16 bias word per output when the convolution adds a bias, then
    its weights. A depthwise layout gives output channel ``slot * lanes + lane`` to slot
    ``slot`` of lane ``lane``, and each slot holds its bias word, if any, directly before
    its kernel.
    """

    shape: tuple[int, int, int, int]
    base: int = 0
    lut: bytes = b""
    bias: bool = False
    depthwise: bool = False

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
        if self.lut and self.lane_bytes > LUT_WEIGHT_BYTES:
            raise ValueError(
                f"lookup-table lane over {LUT_WEIGHT_BYTES} weight bytes is not decoded yet"
            )
        if self.lut and self.bias:
            raise ValueError("lookup-table lane with a bias is not decoded yet")
        if self.stride > LANE_MEMORY:
            raise ValueError(
                f"coefficient lane of {self.stride} bytes above {LANE_MEMORY} is not decoded yet"
            )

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
    def stride(self) -> int:
        """The aligned byte stride between consecutive lanes."""
        return arith.align_up(len(self.lut) + self.bias_bytes + self.lane_bytes, COEFF_LANE_ALIGN)

    @property
    def size(self) -> int:
        """The complete padded byte range of this tensor."""
        return self.lanes * self.stride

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
                PackingAxis(self.lanes, 2, self.stride),
                PackingAxis(per_lane, self.lanes * 2, self.slot_bytes),
            )
        return (
            PackingAxis(self.lanes, kh * kw * 2, self.stride),
            PackingAxis(per_lane, self.lanes * kh * kw * 2, self.slot_bytes),
            PackingAxis(kh, kw * 2, kw * 2),
            PackingAxis(kw, 2, 2),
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
            return (PackingNest(self.depthwise_axes(bias), 0, first),)
        _, inputs, kh, kw = self.shape
        taps = inputs * kh * kw
        span = 1 if bias else taps
        nests, first, offset = [], 0, len(self.lut)
        for count, outputs in self.passes:
            block = outputs * (taps + self.bias) * 2
            axes = (
                PackingAxis(count, self.lanes * outputs * span * 2, block),
                PackingAxis(self.lanes, outputs * span * 2, self.stride),
            )
            if bias:
                nests.append(
                    PackingNest((*axes, PackingAxis(outputs, 2, 2)), first * 2, offset)
                )
            else:
                kernel = (
                    PackingAxis(inputs, kh * kw * 2, kh * kw * outputs * 2),
                    PackingAxis(kh, kw * 2, kw * outputs * 2),
                    PackingAxis(kw, 2, outputs * 2),
                    PackingAxis(outputs, taps * 2, 2),
                )
                nests.append(
                    PackingNest(
                        (*axes, *kernel), first * taps * 2, offset + outputs * 2 * self.bias
                    )
                )
            first += count * self.lanes * outputs
            offset += count * block
        return tuple(nests)

    def writer_body(self, bias: bool = False) -> str:
        """Generate constant-bound C++ loops from the same nests as offline packing."""
        lines = []
        for nest in self.packing(bias):
            for index, axis in enumerate(nest.axes):
                lines.append(
                    f"  for (size_t i{index} = 0; i{index} < {axis.extent}; ++i{index}) {{"
                )
            source = " + ".join(
                f"i{index} * {axis.source_step}" for index, axis in enumerate(nest.axes)
            )
            destination = " + ".join(
                f"i{index} * {axis.destination_step}" for index, axis in enumerate(nest.axes)
            )
            lines.append(
                f"    std::memcpy(coefficients + {self.base + nest.destination} + {destination}, "
                f"source + {nest.source} + {source}, 2);"
            )
            lines.extend("  }" for _ in nest.axes)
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
        """Reorder little-endian fp16 values into aligned lane streams led by the table and bias."""
        self.validate()
        layout = self.layout
        out = bytearray(layout.size)
        for lane in range(layout.lanes):
            out[lane * layout.stride : lane * layout.stride + len(layout.lut)] = layout.lut
        for values, bias in ((self.values, False), (self.bias, True)):
            for nest in layout.packing(bias):
                for indices in product(*(range(axis.extent) for axis in nest.axes)):
                    source = nest.source + sum(
                        index * axis.source_step
                        for index, axis in zip(indices, nest.axes, strict=True)
                    )
                    destination = nest.destination + sum(
                        index * axis.destination_step
                        for index, axis in zip(indices, nest.axes, strict=True)
                    )
                    out[destination : destination + 2] = values[source : source + 2]
        return bytes(out)


def coefficient_section(coefficients: tuple[Coefficient, ...]) -> bytes:
    """Pack the blocks back to back; each block's planned base is its offset in the section."""
    return b"".join(coefficient.pack() for coefficient in coefficients)


__all__ = [
    "COEFF_LANE_ALIGN", "Coefficient", "CoefficientLayout", "coefficient_section",
]
