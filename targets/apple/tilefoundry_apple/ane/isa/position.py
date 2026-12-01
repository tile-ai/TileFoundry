"""The verified H14 W320 NE-to-PE position-add controls."""

from array import array
from dataclasses import dataclass

from . import fields as F, intrinsic as I
from .serialize import Packet, serialize
from .tensor_desc import Engine, TensorDesc

INTERLEAVE = 8
TEXT_CONST_RELOCATION = 0x104
WINDOW_COUNTS = (2, 8)
SRC2 = F.TileDMASrc.tile_dma_src2_base_addr_lo.addr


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
MIDDLE, GROUP, TAIL_GROUP = INTERIOR.middle, INTERIOR.group, TAIL.group
WINDOW_SHAPE = GROUP.shape
CHANNELS, WIDTH = GROUP.channels, GROUP.width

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


def producer(window, src, dst, stride):
    """Read mel and preserve the conv1 result for the sparse convolution."""
    if (src.shape, dst.shape) != (window.source, window.middle.shape):
        raise ValueError("position producer geometry does not match its verified spatial window")
    if window is INTERIOR:
        return I.sparse_chain_first(src, dst, coeff_stride=stride)
    words = I.splice(
        I.load(src, l2_base=dst.l2_extent),
        I.convolution(src, dst, index=0, ocg_size=4, coeff_stride=stride, kernel_width=3,
                      padding=(0, window.left), palette_bits=6, bias=True, nonlinear=F.NENonlinear.LUT,
                      to_dram=False, streamed=True, read_config=False),
    )
    for field in (F.Common.din, F.Common.common_in_fmt, F.Common.dout, F.L2.l2_result_row_stride):
        del words[field.addr]
    pitch = window.source_l2_pitch
    words.put(F.L2.l2_src_channel_stride, I.l2_units(pitch))
    for field in (F.L2.l2_src_row_stride, F.L2.l2_src_depth_stride, F.L2.l2_src_group_stride):
        words.put(field, I.l2_units(pitch * src.channels))
    return words


def convolution(mid, dst, index, coefficient_base, lanes):
    """Leave a W320 sparse convolution window in L2 for its PE consumer."""
    words = I.splice(
        I.load_chained(mid, Engine.NEURAL, producer=Engine.NEURAL),
        I.convolution(
            mid, dst, index=index, ocg_size=4, coeff_base=coefficient_base, kernel_width=3,
            stride=(2, 2), padding=(0, int(mid.shape == FIRST.middle.shape)),
            palette_bits=6, bias=True, nonlinear=F.NENonlinear.LUT,
            result_base=mid.l2_extent, to_dram=False, read_config=False, sparse_lanes=lanes,
        ),
    )
    for field in (F.Common.din, F.Common.dout, F.L2.l2_src_base_address, F.L2.l2_src_row_stride,
                  F.L2.l2_result_row_stride):
        del words[field.addr]
    if index > 1:
        del words[F.L2.l2_src_type.addr]
        words.put(F.L2.l2_result_alias_planar_src, 1)
    words.put(F.Common.l2_barrier, 1)
    return words


def add(group, base, index, count):
    """Add the interleaved constant to one NE result and store its channel window."""
    if not any(group == window.group and count in window.counts for window in SPATIAL_WINDOWS) or not (
        0 < index <= 2 * count and index % 2 == 0
    ):
        raise ValueError("position ADD needs a verified channel window")
    c, l2, pe, src, dst = I.COMMON, I.L2, I.PE, I.SRC_DMA, I.DST_DMA
    width = group.width
    dma_pitch = width * group.element_bytes * INTERLEAVE
    position_offset = (index // 2 - 1) * group.channels * width * group.element_bytes
    output_offset = (count - index // 2) * group.channels * group.channel
    src2 = base + group.l2_extent + 64
    compact = count == 8 or index < 2 * count
    patch = 7 if compact else 9
    local_pitch = 256 if compact else group.l2_channel
    local_plane = local_pitch * group.channels
    output = I.store(group, result_base=src2 + local_plane, address=output_offset, fresh=False, declare=False)
    del output[l2.l2_src_type.addr]
    words = I.splice(
        c.pack(win=width, hin=1, cin=group.channels, cout=group.channels, wout=width, hout=1, tile_height=1,
               patch_width=patch, source_routing=2, task_type=F.TaskType.PE_EW_BINARY, node_id=0),
        l2.pack(l2_src_type=F.L2Access.L2_READ, l2_src_second_stream=1, l2_src_dependent=1,
                l2_src_dma_format=F.TensorFormatMode.COMPRESSED, l2_src_interleave=INTERLEAVE,
                l2_src_alias_planar_rslt=int(not compact), l2_src_base_address=I.l2_units(base),
                l2_src_channel_stride=I.l2_units(group.l2_channel),
                l2_src2_base_address=I.l2_units(src2), l2_src2_channel_stride=I.l2_units(local_pitch),
                l2_src2_row_stride=I.l2_units(local_plane), l2_src2_depth_stride=I.l2_units(local_plane),
                l2_src2_group_stride=I.l2_units(local_plane)),
        src.pack(tile_dma_src_hint=I.SOURCE_HINT, tile_dma_src2_hint=I.SECOND_SOURCE_HINT,
                 tile_dma_src2_data_set_id=I.DATA_SET_ID, tile_dma_src2_user_tag=index,
                 tile_dma_src2_cache_hint=I.SOURCE_CACHE_HINT,
                 tile_dma_src2_base_addr_lo=position_offset, tile_dma_src2_base_addr_hi=0,
                 tile_dma_src2_channel_stride=I.dram_units(dma_pitch),
                 tile_dma_src2_format_mode=F.TensorFormatMode.COMPRESSED, tile_dma_src2_trunc=I.F16_TRUNC,
                 tile_dma_src2_memory_format=F.TensorMemoryFormat.TILED, tile_dma_src2_interleave=INTERLEAVE),
        pe.pack(second_source=2),
        output,
    )
    del words[c.common_out_fmt.addr]
    words.put(dst.tile_dma_dst_user_tag, index)
    if index == 2 * count:
        words.put(F.KernelDMA.kernel_dma_armed, 1)
    return words


def packets(config, relocations):
    """Group the four regular src2 DMA writes into the verified single MASK."""
    src = F.TileDMASrc
    writes = tuple((addr, config[addr]) for addr in (
        src.tile_dma_src_hint.addr, src.tile_dma_src2_hint.addr,
        src.tile_dma_src2_cache_hint.addr, src.tile_dma_src2_channel_stride.addr,
    ))
    encoded = list(serialize(config, relocations | {src.tile_dma_src2_base_addr_lo.addr: TEXT_CONST_RELOCATION}))
    first = next(index for index, packet in enumerate(encoded) if packet.writes[0][0] == writes[0][0])
    if encoded[first].writes + encoded[first + 1].writes != writes:
        raise ValueError("unexpected position DMA packets")
    encoded[first:first + 2] = [Packet("mask", writes)]
    return tuple(encoded)


def header_fields(index: int, count: int, window: SpatialWindow) -> dict[int, int]:
    """Return the engine and dependency header words for an alternating chain."""
    return {
        0x04: window.producer_code if index == 0 else window.sparse_code if index % 2 else 2,
        0x18: window.dram_word >> 1 if index == 0 else 0 if index + 1 == count else window.dram_word,
    }


def interleave(data: bytes, window: SpatialWindow, lanes: int = INTERLEAVE) -> bytes:
    """Pack an fp16 position plane with *lanes* channels per spatial lane."""
    if lanes <= 0 or window.group.channels % lanes or len(data) != window.position_bytes:
        raise ValueError("position bytes must fill one channel window")
    width = window.group.width
    words = memoryview(data).cast("H")
    packed = array("H", [0]) * len(words)
    for group in range(0, len(words), width * lanes):
        for lane in range(lanes):
            source = group + lane * width
            packed[group + lane:group + width * lanes:lanes] = array("H", words[source:source + width])
    return packed.tobytes()
