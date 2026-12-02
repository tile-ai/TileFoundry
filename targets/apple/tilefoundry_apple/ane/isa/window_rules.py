"""Verified H14 geometry and controls for sparse channel and position windows."""

from dataclasses import dataclass

from .tensor_desc import TensorDesc

INTERLEAVE = 8
WINDOW_COUNTS = (2, 8)
SHORT_SPARSE_ROW = (32, 1, 66)
PADDING_HEADERS = (
    (3, 0xFFFE001F),
    (1, 0xFC00001F),
    (9, 0xFC00001F),
)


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

SPARSE_PRODUCERS = {
    "short": ((1, *SHORT_SPARSE_ROW), (1, *SHORT_SPARSE_ROW), (0, 1)),
    "wide": (INTERIOR.source, INTERIOR.middle.shape, (0, INTERIOR.left)),
}
SPARSE_TASK_COUNTS = {"direct": (1,), "short": (2,), "wide": (2, 9)}


def sparse_header(profile, index, count):
    if profile == "wide":
        return {0x04: 0x2B if index == 0 else 0x1B, 0x18: 0 if index + 1 == count else 0x03FFFFFF}
    return {0x18: 1} if profile == "short" and index == 0 else {}


@dataclass(frozen=True)
class PackedSpatial:
    """A verified spatial schedule with one input and one output binding."""

    windows: tuple[SpatialWindow, ...]
    zero_tail: int
    record_count: int
    channel_groups: int = 8

    @property
    def input(self) -> TensorDesc:
        _, channels, _, width = max((window.source for window in self.windows), key=lambda shape: shape[-1])
        return TensorDesc.from_shape("f16", (1, len(self.windows) * channels, 1, width))

    @property
    def channels(self) -> int:
        return self.windows[0].group.channels * self.channel_groups

    @property
    def output(self) -> TensorDesc:
        width = sum(window.group.width for window in self.windows) + self.zero_tail
        return TensorDesc.from_shape("f16", (1, self.channels, 1, width))

    @property
    def tasks(self) -> int:
        return len(self.windows) * (1 + 2 * self.channel_groups) + (3 if self.zero_tail else 0)


_EDGE_WINDOWS = (FIRST, *(INTERIOR,) * 3, TAIL)
PACKED_SPATIAL = (
    PackedSpatial((INTERIOR, INTERIOR), 0, 482),
    PackedSpatial(_EDGE_WINDOWS, 0, 1196),
    PackedSpatial(_EDGE_WINDOWS, 36, 1199),
)


def isolated(window, groups=8):
    return PackedSpatial((window,), 0, 14 * (1 + 2 * groups) + 6, groups)


POSITION_SCHEDULES = {
    "interior_two_groups": isolated(INTERIOR, 2),
    "interior": isolated(INTERIOR),
    "first": isolated(FIRST),
    "tail": isolated(TAIL),
    **dict(zip(("packed_pair", "packed_five", "packed_five_padding"), PACKED_SPATIAL, strict=True)),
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



def position(placement, stage, task, length):
    """Resolve a scheduled window and group against the observed reverse traversal."""
    if len(placement) != 3 or type(placement[0]) is not str or any(type(value) is not int for value in placement[1:]):
        raise ValueError("position window needs a schedule name and two integer coordinates")
    name, index, group = placement
    profile = POSITION_SCHEDULES.get(name)
    if profile is None or length != profile.tasks or not 0 <= index < len(profile.windows):
        raise ValueError("unknown packed spatial schedule")
    window = profile.windows[index]
    groups = profile.channel_groups
    if not -1 <= group < groups or (group == -1) != (stage == 0):
        raise ValueError("packed spatial group leaves the window")
    ordinal = len(profile.windows) - index - 1
    padded = bool(profile.zero_tail and window.right)
    base = ordinal * (2 * groups + 1) + (3 if profile.zero_tail and ordinal else 0)
    if task != base + (0 if stage == 0 else 2 * group + stage):
        raise ValueError("packed position instructions must follow the verified traversal")
    return profile, window, groups, ordinal, padded, task - base


def packed_dependency(window, ordinal, final, padded, local, count):
    full = window.dram_word
    if local == 0:
        return full >> 1
    if padded:
        return (1 << 28) - 1
    if ordinal % 3 == 1:
        return ring_headers(full, bool(window.left), final)[local]
    return 0 if final and local == 2 * count else full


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
