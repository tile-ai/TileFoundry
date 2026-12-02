"""Decode verified tile transfers and their register-only memory relationships."""

from collections.abc import Mapping
from dataclasses import dataclass

from . import fields
from .arith import align_up
from .tensor_desc import L2_ROW_ALIGN, SURFACE_ROW_ALIGN

L2_CAPACITY = 2 * 1024 * 1024
PADDED_CONV = ((3, 3, 1, 1, 1, 1), (1, 3, 1, 1, 0, 1))


def value(image: Mapping[int, int], field: fields.BitField) -> int:
    """Read a field from an effective register image."""
    return field.get(image.get(field.addr, 0))


def width_sum_groups(image: Mapping[int, int]) -> int:
    """Each hardware group names one original row of a width reduction."""
    common = fields.Common
    if value(image, common.task_type) != fields.TaskType.PE_EW_REDUCE_UNARY:
        return 0
    groups = value(image, common.num_groups)
    if groups <= 1:
        return 0
    if (value(image, common.unicast_cin) != 1 or value(image, common.unicast_en)
            or value(image, common.hin) != 1 or value(image, common.hout) != 1
            or value(image, common.tile_height) != 1):
        raise ValueError("grouped width sum needs one declared row per group")
    return groups


@dataclass(frozen=True)
class Transfer:
    """One fp16 feature map; a nonzero register identifies an active DRAM transfer."""

    name: str
    register: int
    channels: int
    height: int
    width: int
    row: int
    channel: int

    @property
    def end(self) -> int:
        """Exclusive end of the aligned DMA footprint relative to its base."""
        return ((self.channels - 1) * self.channel + (self.height - 1) * self.row
                + align_up(self.width * 2, SURFACE_ROW_ALIGN))


@dataclass(frozen=True)
class L2Span:
    """The staging interval and physical pitches of one task operand."""

    name: str
    start: int
    end: int
    row: int
    channel: int


def geometry(image: Mapping[int, int]) -> tuple[Transfer, ...]:
    """Decode active readers and writers, refusing modes with undetermined footprints.

    A descriptor without DMA that programs L2 pitches keeps its source and result in L2;
    the common block gives their geometry. A one-row reduction may lay its results along
    one L2 row; a resident binary may apply a one-channel second source to every channel.
    A zero-padded convolution or pool encodes its top and left padding, its source DMA
    reads the unpadded map and its result geometry implies equal bottom and right
    padding. ``PADDED_CONV`` lists the decoded padded convolution windows: kernel,
    stride and padding as (kh, kw, sy, sx, top, left).
    """
    common, l2 = fields.Common, fields.L2
    access = value(image, l2.l2_src_type)
    second = value(image, l2.l2_src2_type)
    enabled = value(image, fields.TileDMADst.tile_dma_dst_enable)
    pitched = any(value(image, field) for field in (l2.l2_src_channel_stride, l2.l2_src_row_stride,
                                                   l2.l2_result_channel_stride, l2.l2_result_row_stride))
    if not (access or second or enabled or pitched):
        return ()
    task = value(image, common.task_type)
    result_access = value(image, l2.l2_result_type)
    continuation = access == fields.L2Access.L2_READ or result_access == fields.L2Access.L2_READ
    binary = task == fields.TaskType.PE_EW_BINARY
    resident_binary = binary and access == fields.L2Access.L2_READ and not second
    pool = task == fields.TaskType.PE_POOL_UNARY
    reduce = task == fields.TaskType.PE_EW_REDUCE_UNARY
    if continuation:
        if (access not in (fields.L2Access.DMA_READ, fields.L2Access.L2_READ)
                or result_access not in (fields.L2Access.DMA_READ, fields.L2Access.L2_READ)
                or enabled != (result_access == fields.L2Access.DMA_READ)
                or task not in (fields.TaskType.PE_EW_UNARY, fields.TaskType.NE)
                and not resident_binary and not pool and not reduce):
            raise ValueError("L2 continuation access mapping is not decoded yet")
    elif access != fields.L2Access.DMA_READ or not enabled:
        raise ValueError("tile DMA access mapping is not decoded yet")
    along_row = value(image, common.pe_output_cto_w)
    broadcast = value(image, common.pe_src2_broadcast)
    for field, admitted in (
        (common.pe_src1_transpose, False), (common.pe_src2_transpose, False),
        (common.pe_output_cto_w, reduce and result_access == fields.L2Access.L2_READ
         and value(image, common.hin) == 1),
        (common.pe_src2_broadcast, resident_binary),
        (common.small_source_mode, False), (l2.l2_src_dependent, False),
    ):
        if value(image, field) and not admitted:
            raise ValueError(f"tile DMA mode at {field.addr:#x}[{field.hi}:{field.lo}] is not decoded yet")
    if (result_access == fields.L2Access.DMA_READ and not value(image, l2.l2_result_buffer_mode)
            or result_access == fields.L2Access.L2_READ and value(image, l2.l2_result_buffer_mode)):
        raise ValueError("L2 result DMA mapping is not decoded yet")
    if task not in (fields.TaskType.NE, fields.TaskType.PE_POOL_UNARY,
                    fields.TaskType.PE_EW_UNARY, fields.TaskType.PE_EW_BINARY,
                    fields.TaskType.PE_EW_REDUCE_UNARY):
        raise ValueError(f"task_type {task} DMA geometry is not decoded yet")
    if second != (fields.L2Access.DMA_READ if binary and not resident_binary else fields.L2Access.L2_READ):
        raise ValueError("second-stream task mapping is not decoded yet")
    if value(image, common.source_routing) != (3 if second else 1):
        raise ValueError("source_routing DMA mapping is not decoded yet")
    if binary and value(image, fields.PE.second_source) not in (2, 3):
        raise ValueError("PE second_source DMA mapping is not decoded yet")
    for field in (common.din, common.dout):
        if value(image, field) != 1:
            raise ValueError("tile DMA depth other than one is not decoded yet")
    for field in (common.common_in_fmt, common.common_src2_in_fmt, common.common_out_fmt):
        if value(image, field) != 2:
            raise ValueError("tile DMA common format is not decoded yet")
    source = tuple(value(image, field) for field in (common.cin, common.hin, common.win))
    result = tuple(value(image, field) for field in (common.cout, common.hout, common.wout))
    if min(*source, *result) <= 0:
        raise ValueError("tile DMA geometry must have positive channel, height and width")
    tile = value(image, common.tile_height)
    if not 1 <= tile <= result[1]:
        raise ValueError(f"tile_height {tile} must be within [1, {result[1]}]")
    windowed = pool or task == fields.TaskType.NE and any(value(image, field) > 1 for field in (common.kh, common.kw))
    if continuation and (tile != result[1] if windowed else tile != source[1] or source[1:] != result[1:]):
        raise ValueError("partial or unequal L2 continuation geometry is not decoded yet")
    transpose = value(image, common.output_transpose)
    if not transpose and value(image, common.fill_lower_nodes_first):
        raise ValueError("fill_lower_nodes_first DMA mapping is not decoded yet")
    if transpose:
        if (task != fields.TaskType.NE or value(image, fields.NE.op) != fields.NEOp.BYPASS
                or source != result):
            raise ValueError("output transpose DMA mapping is not decoded yet")
        result = (result[1], result[2], result[0]) if swapped_pitches(image) else (result[2], result[1], result[0])
    elif task in (fields.TaskType.PE_EW_UNARY, fields.TaskType.PE_EW_BINARY,
                  fields.TaskType.PE_EW_REDUCE_UNARY) and source != result:
        raise ValueError("elementwise and reduction declared output geometry must equal input")
    if task == fields.TaskType.PE_EW_REDUCE_UNARY:
        result = (1, 1, result[0]) if along_row else (result[0], 1, 1)
        groups = width_sum_groups(image)
        if groups:
            if not enabled or access != fields.L2Access.L2_READ or along_row:
                raise ValueError("grouped width sum needs an L2 source and a DMA result")
            source = (source[0], groups, source[2])
            result = (result[0], groups, 1)
    if task in (fields.TaskType.PE_POOL_UNARY, fields.TaskType.NE):
        neural_op = value(image, fields.NE.op)
        if task == fields.TaskType.NE and neural_op not in (fields.NEOp.CONV, fields.NEOp.BYPASS):
            raise ValueError("neural operation DMA geometry is not decoded yet")
        if task == fields.TaskType.NE and neural_op == fields.NEOp.BYPASS:
            if (value(image, common.num_groups) != 1 or not value(image, common.unicast_en)
                    or not transpose and value(image, common.unicast_cin) != 1):
                raise ValueError("bypass unicast DMA mapping is not decoded yet")
        if task == fields.TaskType.PE_POOL_UNARY and source[0] != result[0]:
            raise ValueError("pool output channels must equal input channels")
        if task == fields.TaskType.PE_POOL_UNARY or neural_op == fields.NEOp.CONV:
            if (value(image, common.out_offset_x), value(image, common.out_offset_y)) != (1, 1):
                raise ValueError("kernel output offset DMA mapping is not decoded yet")
            kw, kh, sx, sy = (value(image, f) for f in (common.kw, common.kh, common.sx, common.sy))
            top, left = value(image, common.pad_top), value(image, common.pad_left)
            sparse = (task == fields.TaskType.NE and neural_op == fields.NEOp.CONV
                      and (kh, kw, sy, sx, top) == (1, 3, 1, 2, 0)
                      and source[1] == result[1] == 1
                      and access == fields.L2Access.DMA_READ and enabled and left in (0, 1)
                      and value(image, fields.NE.kernel_sparse_fmt)
                      and value(image, fields.KernelDMA.kernel_sparse_fmt))
            if task == fields.TaskType.NE and ((sy, sx) != (1, 1) or value(image, fields.NE.kernel_sparse_fmt)
                                              or value(image, fields.KernelDMA.kernel_sparse_fmt)) and not sparse:
                raise ValueError("NE stride or sparse DMA geometry outside the direct single-row form is not decoded yet")
            if (top or left) and task != fields.TaskType.PE_POOL_UNARY and (
                not sparse
                and (task != fields.TaskType.NE or (kh, kw, sy, sx, top, left) not in PADDED_CONV)
            ):
                raise ValueError("padded DMA footprint is not decoded yet")
            if min(kw, kh, sx, sy) <= 0:
                raise ValueError("kernel window and strides must be positive")
            output_widths = window_counts(source[2], kw, sx, left)
            if result[1] not in window_counts(source[1], kh, sy, top) or result[2] not in output_widths:
                raise ValueError("output geometry contradicts the kernel window, strides and padding")
        elif not transpose and source != result:
            raise ValueError("bypass output geometry must equal input")
    decoded = [
        decode(image, "src", source) if access == fields.L2Access.DMA_READ else staged("src", source),
        decode(image, "dst", result) if enabled else staged("dst", result),
    ]
    if binary:
        second_shape = (1, *source[1:]) if broadcast else source
        decoded.insert(1, decode(image, "src2", second_shape) if second else staged("src2", second_shape))
    return tuple(decoded)


def swapped_pitches(image: Mapping[int, int]) -> bool:
    """Whether a transposing pass writes its result with its row and channel pitches exchanged.

    A pass that turns (channel, height, width) into (width, height, channel) writes the
    height axis with the row pitch and the width axis with the channel pitch; one that
    turns it into (height, width, channel) writes them with the pitches the other way
    round. A DRAM result then has its row pitch above its channel pitch; an L2 result
    has its channel pitch above its row pitch.
    """
    if not value(image, fields.Common.output_transpose):
        return False
    dst, l2 = fields.TileDMADst, fields.L2
    if value(image, dst.tile_dma_dst_enable):
        return value(image, dst.tile_dma_dst_row_stride) > value(image, dst.tile_dma_dst_channel_stride)
    return value(image, l2.l2_result_row_stride) < value(image, l2.l2_result_channel_stride)


def window_counts(size: int, kernel: int, stride: int, pad: int) -> tuple[int, ...]:
    """The window counts a task may declare along one axis.

    The count of whole windows, or one more when a last partial window starts inside
    the map; the declared result size alone selects it.
    """
    span = size + 2 * pad - kernel
    whole = span // stride + 1
    return (whole, whole + 1) if span % stride and whole * stride < size + pad else (whole,)


def staged(name: str, shape: tuple[int, int, int]) -> Transfer:
    """Describe an L2-only feature map without declaring any DRAM access."""
    channels, height, width = shape
    row = align_up(width * 2, SURFACE_ROW_ALIGN)
    return Transfer(name, 0, channels, height, width, row, height * row)


def transfers(image: Mapping[int, int]) -> tuple[Transfer, ...]:
    """Return only enabled DRAM transfers after validating the complete geometry."""
    return tuple(transfer for transfer in geometry(image) if transfer.register)


def decode(image: Mapping[int, int], name: str, shape: tuple[int, int, int]) -> Transfer:
    """Decode the verified tiled fp16 format and check non-overlapping DMA strides."""
    block = fields.TileDMADst if name == "dst" else fields.TileDMASrc
    prefix = f"tile_dma_{name}_"
    for suffix, expected in (("format_mode", 1), ("trunc", 3), ("shift", 0),
                             ("memory_format", 2), ("offset_ch", 0), ("interleave", 1),
                             ("cmp_vec", 0)):
        field = block.fields[prefix + suffix]
        if value(image, field) != expected:
            raise ValueError(f"{prefix}{suffix}={value(image, field)} is not decoded yet")
    if name == "dst":
        for suffix in ("zero_pad_first", "zero_pad_last", "fifo_mode"):
            if value(image, block.fields[prefix + suffix]) != 1:
                raise ValueError(f"{prefix}{suffix} mode is not decoded yet")
    grouped = name == "dst" and bool(width_sum_groups(image))
    if name != "src2":
        for suffix in ("depth_stride", "group_stride"):
            if grouped and suffix == "group_stride":
                continue
            if value(image, block.fields[prefix + suffix]):
                raise ValueError(f"{prefix}{suffix} mapping is not decoded yet")
    channels, height, width = shape
    row = value(image, block.fields[prefix + "row_stride"]) * SURFACE_ROW_ALIGN
    if grouped:
        if row:
            raise ValueError("grouped width sum DMA encodes its row pitch as the group pitch")
        row = value(image, fields.TileDMADst.tile_dma_dst_group_stride) * SURFACE_ROW_ALIGN
        if not row:
            raise ValueError("grouped width sum needs a positive group pitch")
    if not row and min(shape) == 1:
        row = align_up(width * 2, SURFACE_ROW_ALIGN)
    channel = value(image, block.fields[prefix + "channel_stride"]) * SURFACE_ROW_ALIGN
    if name == "dst" and swapped_pitches(image):
        row, channel = channel, row
    if row < align_up(width * 2, SURFACE_ROW_ALIGN):
        raise ValueError(f"{prefix}row_stride {row} does not cover width {width} fp16 elements")
    if channels > 1 and channel < height * row:
        raise ValueError(f"{prefix}channel_stride {channel} does not cover a {height * row} byte plane")
    return Transfer(name, block.fields[prefix + "base_addr_lo"].addr,
                    channels, height, width, row, channel)


def check_l2(image: Mapping[int, int], decoded: tuple[Transfer, ...]) -> tuple[L2Span, ...]:
    """Check staged pitches and disjoint live intervals within L2 capacity.

    A staged channel spans its 16-byte aligned row and a staged row spans every channel,
    so any row stride that covers that depth is valid. A DMA result that leaves its row
    stride zero occupies the depth, or one source row for a reduction. A planar unary
    that reads its source by DMA and keeps its result in L2 may write the result over
    exactly the interval its source lands in. A result laid along one row programs no
    pitches, and a broadcast second source no channel pitch.
    """
    if not decoded:
        return ()
    common, l2 = fields.Common, fields.L2
    task = value(image, common.task_type)
    tile = value(image, common.tile_height)
    along_row = value(image, common.pe_output_cto_w)
    broadcast = value(image, common.pe_src2_broadcast)
    source_rows = tile
    grouped = width_sum_groups(image)
    if task == fields.TaskType.PE_POOL_UNARY or task == fields.TaskType.NE and value(image, common.kh) > 1:
        source_rows = (tile - 1) * value(image, common.sy) + value(image, common.kh)
    intervals = []
    source_row = 0
    for transfer in decoded:
        name = "result" if transfer.name == "dst" else transfer.name
        prefix = f"l2_{name}_"
        base_field = l2.l2_result_address if name == "result" else l2.fields[prefix + "base_address"]
        base = value(image, base_field) * L2_ROW_ALIGN
        rows = min(grouped or (tile if name == "result" else source_rows), transfer.height)
        packed_channel = align_up(transfer.width * 2, L2_ROW_ALIGN)
        exchanged = name == "result" and swapped_pitches(image)
        pitch = {"row_stride": "channel_stride", "channel_stride": "row_stride"} if exchanged else {}
        channel_field = l2.fields[prefix + pitch.get("channel_stride", "channel_stride")]
        channel = value(image, channel_field) * L2_ROW_ALIGN
        implicit_channel = name == "result" and (transfer.register or along_row) or name == "src2" and broadcast
        if implicit_channel and not channel:
            channel = packed_channel
        if channel < packed_channel:
            raise ValueError(f"{prefix}channel stride {channel} does not cover {packed_channel} bytes")
        depth = transfer.channels * channel
        row_field = l2.fields[prefix + pitch.get("row_stride", "row_stride")]
        row = value(image, row_field) * L2_ROW_ALIGN
        if grouped:
            if row:
                raise ValueError("grouped width sum L2 row pitches are implicit in the group")
            row = (value(image, l2.l2_src_group_stride) * L2_ROW_ALIGN
                   if name == "src" else depth)
        if exchanged:
            rows = transfer.height
        if name == "result" and not row and transfer.register:
            row = source_row if task == fields.TaskType.PE_EW_REDUCE_UNARY else depth
        if name == "result" and along_row:
            if row:
                raise ValueError("a result laid along one row programs no row pitch")
            row = depth
        if row < depth:
            raise ValueError(f"{prefix}row_stride {row} does not cover the {depth} byte staged depth")
        for suffix in ("depth_stride", "group_stride"):
            actual = value(image, l2.fields[prefix + suffix]) * L2_ROW_ALIGN
            if actual and actual < depth:
                raise ValueError(f"{prefix}{suffix} {actual} does not cover {depth} bytes")
        for suffix, expected in (("interleave", 1), ("compression", 0),
                                 ("dma_format", 1)):
            if name == "src" and not transfer.register and suffix == "dma_format":
                expected = 0
            if name != "src2" and value(image, l2.fields[prefix + suffix]) != expected:
                raise ValueError(f"{prefix}{suffix} mode is not decoded yet")
        if name == "src":
            source_row = row
        end = base + rows * row
        if end > L2_CAPACITY:
            raise ValueError(f"L2 {name} range [{base}, {end}) exceeds capacity {L2_CAPACITY}")
        intervals.append(L2Span(name, base, end, row, channel))
    in_place = task == fields.TaskType.PE_EW_UNARY and decoded[0].register and not decoded[-1].register
    for index, span in enumerate(intervals):
        for peer in intervals[:index]:
            same_layout = (span.start, span.end, span.row, span.channel) == (
                peer.start, peer.end, peer.row, peer.channel
            )
            if span.start < peer.end and peer.start < span.end and not (in_place and same_layout):
                raise ValueError(f"L2 {peer.name} and {span.name} ranges overlap")
    return tuple(intervals)


def tiled(live, span: L2Span, source: Transfer) -> bool:
    """Whether unmodified results give the source [low, high) its geometry.

    One result of the source's interval and shape does; so do one-row results of its width
    that follow each other without a gap from low to high, their channels adding up to its
    own, as Apple's attention writes four results into the channel windows of one L2 map.
    """
    shape = (source.channels, source.height, source.width)
    low, high = span.start, span.end
    if any((peer.start, peer.end, peer.row, peer.channel, other_shape)
           == (low, high, span.row, span.channel, shape) for peer, other_shape in live):
        return True
    if source.height != 1 or span.row != source.channels * span.channel:
        return False
    pieces = sorted(((peer, other_shape[0]) for peer, other_shape in live
                     if low <= peer.start and peer.end <= high and other_shape[1:] == shape[1:]),
                    key=lambda item: item[0].start)
    end, channels = low, 0
    for peer, count in pieces:
        if peer.start != end or peer.channel != span.channel or peer.row != count * span.channel:
            return False
        end, channels = peer.end, channels + count
    return end == high and channels == source.channels


def check_continuations(images) -> None:
    """Require each L2 reader to match an unmodified earlier result buffer.

    A direct continuation requires equal intervals, shapes and pitches;
    one-row results may also tile the reader's channels.
    """
    live = []
    for image in images:
        decoded = geometry(image)
        intervals = check_l2(image, decoded)
        if not intervals:
            continue
        result = decoded[-1]
        if value(image, fields.L2.l2_src_type) == fields.L2Access.L2_READ:
            for source, span in zip(decoded[:-1], intervals):
                if not source.register and not tiled(live, span, source):
                    raise ValueError("L2 source requires a matching unmodified preceding result")
        writes = [interval for transfer, interval in zip(decoded, intervals)
                  if transfer.register or transfer is result]
        for span in writes:
            live = [(peer, shape) for peer, shape in live if peer.end <= span.start or span.end <= peer.start]
        if value(image, fields.L2.l2_result_type) == fields.L2Access.L2_READ:
            live.append((intervals[-1], (result.channels, result.height, result.width)))


def check_coefficient_lanes(lanes: int, enabled_slots: int) -> None:
    """Require equal packed-lane and enabled-slot counts in a coefficient stream."""
    if lanes != enabled_slots:
        raise ValueError(f"coefficient lane count {lanes} with {enabled_slots} DMA slots is not decoded yet")


__all__ = [
    "L2_CAPACITY", "Transfer", "check_coefficient_lanes", "check_continuations", "check_l2", "geometry", "transfers",
    "window_counts",
]
