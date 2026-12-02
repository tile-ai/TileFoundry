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


def ring_headers(full, left, final):
    """Encode the dependency transitions of the verified four-slot rotation."""
    phase = full | (3 << 27)
    third = phase | (1 << 29) | (int(not left) << 30)
    fourth = (third & ~(3 << 26)) | (3 << 30)
    released = fourth & ~((1 if left else 3) << 28)
    half = (phase, phase, third, third & ~(3 << 26), fourth)
    return (full >> 1, full, full, *half, released, released | (1 << 26), full, *half,
            0 if final else 3 << 30)



def packed_position(placement, task, length):
    """Resolve a scheduled window and group against the observed reverse traversal."""
    if len(placement) != 4 or any(type(value) is not int for value in placement):
        raise ValueError("packed window requires four integer coordinates")
    count, zeros, index, group = placement
    profile = next((item for item in PACKED_SPATIAL if (len(item.windows), item.zero_tail) == (count, zeros)), None)
    if profile is None or length != profile.tasks or not 0 <= index < count:
        raise ValueError("unknown packed spatial schedule")
    window = profile.windows[index]
    groups = window.middle.channels // window.group.channels
    if not -1 <= group < groups:
        raise ValueError("packed spatial group leaves the window")
    ordinal = count - index - 1
    padded = bool(zeros and window.right)
    base = ordinal * (2 * groups + 1) + (3 if zeros and ordinal else 0)
    if task not in ((base,) if group < 0 else (base + 2 * group + 1, base + 2 * group + 2)):
        raise ValueError("packed position instructions must follow the verified traversal")
    return profile, window, groups, ordinal, padded


def packed_dependency(window, ordinal, final, padded, local):
    full = window.dram_word
    if local == 0:
        return full >> 1
    if padded:
        return (1 << 28) - 1
    if ordinal % 3 == 1:
        return ring_headers(full, bool(window.left), final)[local]
    return 0 if final and local == 2 * max(window.counts) else full


def packed_bases(window, group, count, capacity):
    """The L2 circular slot addresses for a packed convolution and ADD group."""
    base, slot = window.middle.l2_extent, window.group.l2_extent
    phase = group % 4
    conv = base + phase * slot
    if group == count - 1:
        return conv, base + 4 * slot, (base + 5 * slot) % capacity
    if phase == 3:
        return conv, base, base + 4 * slot
    src2 = base + (phase + 1) * slot + 64
    return conv, src2, src2 + slot
