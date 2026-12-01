"""Verified H14 geometry and controls for sparse channel and position windows."""

from dataclasses import dataclass

from .tensor_desc import TensorDesc

INTERLEAVE = 8
WINDOW_COUNTS = (2, 8)


@dataclass(frozen=True)
class SpatialWindow:
    """One of the verified interior or edge widths of an isolated frontend window."""

    source: tuple[int, ...]
    middle: TensorDesc
    group: TensorDesc
    left: int
    right: int
    source_l2_pitch: int
    producer_code: int
    sparse_code: int
    dram_word: int
    counts: tuple[int, ...] = (8,)

    @classmethod
    def control(cls, inputs, channels, group, width, left, right, pitch, producer, sparse, drams, counts=(8,)):
        # Two 1×3 kernels, the second with horizontal stride two. The right
        # edge was measured with one trailing sample beyond the last center.
        middle = 2 * width + 1 - left
        source = (1, inputs, 1, middle + 2 - left - right)
        return cls(source, TensorDesc.from_shape("f16", (1, channels, 1, middle)),
                   TensorDesc.from_shape("f16", (1, group, 1, width)),
                   left, right, pitch, producer, sparse, drams, counts)

    @property
    def position_bytes(self) -> int:
        return self.group.width * self.group.channels * self.group.element_bytes


# H14 position controls. The command and dependency words were verified
# for these widths and padding combinations. Other widths need device evidence
# for those words and the L2 source pitch.
INTERIOR, FIRST, TAIL = SPATIAL_WINDOWS = tuple(
    SpatialWindow.control(128, 1280, 160, *control)
    for control in (
        (320, 0, 0, 320, 0x2B, 0x1B, 0x07FFFFFF, WINDOW_COUNTS),
        (320, 1, 0, 336, 0x24, 0x1B, 0x07FFFFFF),
        (220, 0, 1, 320, 0x1D, 0x12, 0x0007FFFF),
    )
)

@dataclass(frozen=True)
class PackedSpatial:
    """A device-verified composition of spatial windows with one input/output binding."""

    windows: tuple[SpatialWindow, ...]
    zero_tail: int
    record_count: int

    @property
    def input(self) -> TensorDesc:
        _, channels, _, width = max((window.source for window in self.windows), key=lambda shape: shape[-1])
        return TensorDesc.from_shape("f16", (1, len(self.windows) * channels, 1, width))

    @property
    def channels(self) -> int:
        return self.windows[0].middle.channels

    @property
    def output(self) -> TensorDesc:
        width = sum(window.group.width for window in self.windows) + self.zero_tail
        return TensorDesc.from_shape("f16", (1, self.channels, 1, width))

    @property
    def tasks(self) -> int:
        return sum(1 + 2 * (self.channels // window.group.channels) for window in self.windows) + (3 if self.zero_tail else 0)


_EDGE_WINDOWS = (FIRST, *(INTERIOR,) * 3, TAIL)
PACKED_SPATIAL = (
    PackedSpatial((INTERIOR, INTERIOR), 0, 482),
    PackedSpatial(_EDGE_WINDOWS, 0, 1196),
    PackedSpatial(_EDGE_WINDOWS, 36, 1199),
)


def for_source(shape, count):
    return next((window for window in SPATIAL_WINDOWS if shape == window.source and count in window.counts), None)


def header_fields(index: int, count: int, window: SpatialWindow) -> dict[int, int]:
    """Return the engine and dependency header words for an alternating chain."""
    return {
        0x04: window.producer_code if index == 0 else window.sparse_code if index % 2 else 2,
        0x18: window.dram_word >> 1 if index == 0 else 0 if index + 1 == count else window.dram_word,
    }
