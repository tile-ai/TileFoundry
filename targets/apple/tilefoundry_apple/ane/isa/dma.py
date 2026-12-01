"""Decode verified tile transfers and their register-only memory relationships."""

from collections.abc import Mapping
from dataclasses import dataclass

from . import fields, position
from .arith import align_up

L2_CAPACITY = 2 * 1024 * 1024
PADDED_CONV = (3, 3, 1, 1, 1, 1)
WIDE_SPARSE_SOURCE = 0x120


def value(image: Mapping[int, int], field: fields.BitField) -> int:
    """Read a field from an effective register image."""
    return field.get(image.get(field.addr, 0))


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
        """Exclusive end of the effective elements relative to the DMA base."""
        return (self.channels - 1) * self.channel + (self.height - 1) * self.row + self.width * 2


def geometry(image: Mapping[int, int]) -> tuple[Transfer, ...]:
    """Decode active readers and writers, refusing modes with undetermined footprints.

    A descriptor without DMA that programs L2 pitches keeps its source and result in L2;
    the common block gives their geometry. A one-row reduction may lay its results along
    one L2 row; a resident binary may apply a one-channel second source to every channel.
    A zero-padded convolution or pool encodes its top and left padding, its source DMA
    reads the unpadded map and its result geometry implies equal bottom and right
    padding. ``PADDED_CONV`` is the one decoded padded convolution window: kernel,
    stride and padding as (kh, kw, sy, sx, top, left).
    """
    image = sparse_source_config(image)
    common, l2 = fields.Common, fields.L2
    planar = position_route(image)
    if planar is not None:
        group = planar.group
        shape = group.shape[1:]
        pitch = group.width * group.element_bytes * position.INTERLEAVE
        return (
            staged("src", shape),
            Transfer("src2", position.SRC2, position.CHANNELS // position.INTERLEAVE,
                     1, group.width * position.INTERLEAVE, pitch, pitch),
            decode(image, "dst", shape),
        )
    access = value(image, l2.l2_src_type)
    second = value(image, l2.l2_src_second_stream)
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
    if second != (binary and not resident_binary):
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
            short = ((kh, kw, sy, sx, top) == (1, 3, 1, 2, 0)
                     and left in (0, 1) and source == (32, 1, 66) and result == (32, 1, 32 + left)
                     and (not continuation or access == fields.L2Access.L2_READ and enabled and left == 1))
            wide = ((kh, kw, sy, sx, top) == (1, 3, 2, 2, 0) and access == fields.L2Access.L2_READ
                    and (enabled and (source, result, left) == (
                        position.MIDDLE.shape[1:], position.WINDOW_SHAPE[1:], 0
                    ) or resident_sparse(image) and any(
                        (source, result, left) == (window.middle.shape[1:], window.group.shape[1:], window.left)
                        for window in position.SPATIAL_WINDOWS
                    )))
            sparse = (task == fields.TaskType.NE and neural_op == fields.NEOp.CONV and (short or wide)
                      and value(image, fields.NE.kernel_sparse_fmt)
                      and value(image, fields.KernelDMA.kernel_sparse_fmt))
            if task == fields.TaskType.NE and ((sy, sx) != (1, 1) or value(image, fields.NE.kernel_sparse_fmt)
                                              or value(image, fields.KernelDMA.kernel_sparse_fmt)) and not sparse:
                raise ValueError("NE stride or sparse DMA geometry outside the verified direct and continuation rows is not decoded yet")
            if (top or left) and task != fields.TaskType.PE_POOL_UNARY and (
                not sparse and not short_sparse_producer(image) and not wide_sparse_producer(image)
                and (task != fields.TaskType.NE or (kh, kw, sy, sx, top, left) != PADDED_CONV)
            ):
                raise ValueError("padded DMA footprint is not decoded yet")
            if min(kw, kh, sx, sy) <= 0:
                raise ValueError("kernel window and strides must be positive")
            output_widths = (result[2],) if wide_sparse_producer(image) else (
                window_counts(source[2], kw, sx, left)
            )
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
    row = align_up(width * 2, 64)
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
    if name != "src2":
        for suffix in ("depth_stride", "group_stride"):
            if value(image, block.fields[prefix + suffix]):
                raise ValueError(f"{prefix}{suffix} mapping is not decoded yet")
    channels, height, width = shape
    row = value(image, block.fields[prefix + "row_stride"]) * 64
    if not row and min(shape) == 1:
        row = align_up(width * 2, 64)
    channel = value(image, block.fields[prefix + "channel_stride"]) * 64
    if name == "dst" and swapped_pitches(image):
        row, channel = channel, row
    if row < width * 2:
        raise ValueError(f"{prefix}row_stride {row} does not cover width {width} fp16 elements")
    if channel < height * row:
        raise ValueError(f"{prefix}channel_stride {channel} does not cover a {height * row} byte plane")
    return Transfer(name, block.fields[prefix + "base_addr_lo"].addr,
                    channels, height, width, row, channel)


def short_sparse_producer(image: Mapping[int, int]) -> bool:
    """Identify the verified dense producer of a 32-channel short sparse continuation."""
    c, l2, ne = fields.Common, fields.L2, fields.NE
    return all(value(image, field) == expected for field, expected in (
        (c.task_type, fields.TaskType.NE), (ne.op, fields.NEOp.CONV),
        (c.cin, 32), (c.cout, 32), (c.win, 66), (c.wout, 66), (c.hin, 1), (c.hout, 1),
        (c.kw, 3), (c.kh, 1), (c.sx, 1), (c.sy, 1), (c.pad_top, 0), (c.pad_left, 1),
        (ne.kernel_palettized, 1), (ne.kernel_palette_bits, 6), (ne.ne_bias, 1),
        (ne.nonlinear_mode, fields.NENonlinear.LUT),
        (l2.l2_src_type, fields.L2Access.DMA_READ), (l2.l2_result_type, fields.L2Access.L2_READ),
    ))


def wide_sparse_producer(image: Mapping[int, int]) -> bool:
    """Identify the dense producer with the verified interior or first-window source pitch."""
    c, l2, ne = fields.Common, fields.L2, fields.NE
    geometry = tuple(value(image, field) for field in (c.win, c.wout, c.pad_left, l2.l2_src_channel_stride))
    if not any(geometry == (window.source[-1], window.middle.width, window.left, window.source_l2_pitch // 16)
               for window in position.SPATIAL_WINDOWS):
        return False
    return all(value(image, field) == expected for field, expected in (
        (c.task_type, fields.TaskType.NE), (ne.op, fields.NEOp.CONV),
        (c.cin, 128), (c.cout, 1280), (c.hin, 1), (c.hout, 1),
        (c.kw, 3), (c.kh, 1), (c.sx, 1), (c.sy, 1), (c.pad_top, 0),
        (ne.kernel_palettized, 1), (ne.kernel_palette_bits, 6), (ne.ne_bias, 1),
        (ne.nonlinear_mode, fields.NENonlinear.LUT),
        (l2.l2_src_type, fields.L2Access.DMA_READ), (l2.l2_result_type, fields.L2Access.L2_READ),
    ))


def sparse_source_config(image: Mapping[int, int]) -> Mapping[int, int]:
    """Resolve the omitted source word in the verified W641 channel windows.

    Container validation separately requires the exact preceding source configuration
    and the eight ordered windows before any program using this form can be emitted.
    """
    c, l2, ne = fields.Common, fields.L2, fields.NE
    source = l2.l2_src_type.addr
    shape = tuple(value(image, field) for field in (c.win, c.wout, c.pad_left))
    if (source in image or not any(shape == (window.middle.width, window.group.width, window.left)
                                   for window in position.SPATIAL_WINDOWS)
            or not (shape == (641, 320, 0) and value(image, fields.TileDMADst.tile_dma_dst_enable)
                    or resident_sparse(image))
            or not all(value(image, field) == expected for field, expected in (
        (c.task_type, fields.TaskType.NE), (ne.op, fields.NEOp.CONV),
        (c.cin, 1280), (c.cout, 160), (c.hin, 1), (c.hout, 1),
        (c.kw, 3), (c.kh, 1), (c.sx, 2), (c.sy, 2), (c.pad_top, 0),
        (ne.kernel_palettized, 1), (ne.kernel_palette_bits, 6), (ne.ne_bias, 1),
        (ne.nonlinear_mode, fields.NENonlinear.LUT), (ne.kernel_sparse_fmt, 1),
        (fields.KernelDMA.kernel_sparse_fmt, 1),
    ))):
        return image
    return {**image, source: WIDE_SPARSE_SOURCE}


def resident_sparse(image: Mapping[int, int]) -> bool:
    l2, c = fields.L2, fields.Common
    return (value(image, fields.KernelDMA.kernel_sparse_fmt) == 1
            and value(image, c.l2_barrier) == 1
            and value(image, l2.l2_result_type) == fields.L2Access.L2_READ
            and any((value(image, l2.l2_result_channel_stride) * 16,
                     value(image, l2.l2_result_address) * 16) == (window.group.l2_channel, window.middle.l2_extent)
                    for window in position.SPATIAL_WINDOWS))


def position_route(image: Mapping[int, int]) -> position.SpatialWindow | None:
    """Verify the fixed mixed L2/DRAM PE transfer before decoding its footprint."""
    c, dst = fields.Common, fields.TileDMADst
    if value(image, c.task_type) != fields.TaskType.PE_EW_BINARY or value(image, c.source_routing) != 2:
        return None
    index = value(image, dst.tile_dma_dst_user_tag)
    base = value(image, fields.L2.l2_src_base_address) * 16
    for window in position.SPATIAL_WINDOWS:
        if base != window.middle.l2_extent:
            continue
        for count in window.counts:
            if index in range(2, 2 * count + 1, 2):
                control = position.add(window.group, base, index, count)
                if all(image.get(addr, 0) == word for addr, word in control.items()):
                    return window
    raise ValueError("mixed PE input DMA requires verified position registers")


def check_l2(image: Mapping[int, int], decoded: tuple[Transfer, ...]) -> tuple[tuple[str, int, int], ...]:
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
    image = sparse_source_config(image)
    common, l2 = fields.Common, fields.L2
    planar = position_route(image)
    if planar is not None:
        src, src2, dst = (value(image, field) * 16 for field in
                          (l2.l2_src_base_address, l2.l2_src2_base_address, l2.l2_result_address))
        pitch = value(image, l2.l2_src2_channel_stride) * 16
        end = dst + pitch * position.CHANNELS
        src_end = src + planar.group.l2_extent
        if not src_end <= src2 < dst < end <= L2_CAPACITY:
            raise ValueError("position ADD does not fit its three L2 buffers")
        return (("src", src, src_end), ("src2", src2, dst), ("result", dst, end))
    task = value(image, common.task_type)
    tile = value(image, common.tile_height)
    along_row = value(image, common.pe_output_cto_w)
    broadcast = value(image, common.pe_src2_broadcast)
    source_rows = tile
    if task == fields.TaskType.PE_POOL_UNARY or task == fields.TaskType.NE and value(image, common.kh) > 1:
        source_rows = (tile - 1) * value(image, common.sy) + value(image, common.kh)
    intervals = []
    source_row = 0
    wide = wide_sparse_producer(image)
    for transfer in decoded:
        name = "result" if transfer.name == "dst" else transfer.name
        prefix = f"l2_{name}_"
        base_field = l2.l2_result_address if name == "result" else l2.fields[prefix + "base_address"]
        base = value(image, base_field) * 16
        rows = min(tile if name == "result" else source_rows, transfer.height)
        channel = (value(image, l2.l2_src_channel_stride) * 16
                   if name == "src" and wide else align_up(transfer.width * 2, 16))
        depth = transfer.channels * channel
        exchanged = name == "result" and swapped_pitches(image)
        pitch = {"row_stride": "channel_stride", "channel_stride": "row_stride"} if exchanged else {}
        row = value(image, l2.fields[prefix + pitch.get("row_stride", "row_stride")]) * 16
        if exchanged:
            rows = transfer.height
        if name == "result" and not row and transfer.register:
            row = source_row if task == fields.TaskType.PE_EW_REDUCE_UNARY else depth
        if not row and ((name == "result" and (wide or short_sparse_producer(image) or resident_sparse(image)))
                        or (name == "src" and not transfer.register
                            and value(image, fields.KernelDMA.kernel_sparse_fmt) and rows == 1)):
            row = depth
        if name == "result" and along_row:
            if row:
                raise ValueError("a result laid along one row programs no row pitch")
            row = depth
        if row < depth:
            raise ValueError(f"{prefix}row_stride {row} does not cover the {depth} byte staged depth")
        for suffix, expected in (("channel_stride", channel), ("depth_stride", depth), ("group_stride", depth)):
            actual = value(image, l2.fields[prefix + pitch.get(suffix, suffix)]) * 16
            if name == "result" and along_row or name == "src2" and broadcast and suffix == "channel_stride":
                expected = 0
            elif name == "result" and not actual:
                if not transfer.register and suffix == "channel_stride":
                    raise ValueError("l2_result_channel_stride must explicitly match the allocated L2 layout")
                continue
            if name != "result" and not transfer.register and suffix != "channel_stride":
                expected = 0
            if actual != expected:
                raise ValueError(f"{prefix}{suffix} {actual} contradicts the staged layout; expected {expected}")
        for suffix, expected in (("interleave", 1), ("compression", 0),
                                 ("dma_fmt" if name == "result" else "dma_format", 1)):
            if name == "src" and not transfer.register and suffix == "dma_format":
                expected = 0
            if name != "src2" and value(image, l2.fields[prefix + suffix]) != expected:
                raise ValueError(f"{prefix}{suffix} mode is not decoded yet")
        if name == "src":
            source_row = row
        end = base + rows * row
        if end > L2_CAPACITY:
            raise ValueError(f"L2 {name} range [{base}, {end}) exceeds capacity {L2_CAPACITY}")
        intervals.append((name, base, end))
    in_place = task == fields.TaskType.PE_EW_UNARY and decoded[0].register and not decoded[-1].register
    for index, (name, start, end) in enumerate(intervals):
        for other, low, high in intervals[:index]:
            if start < high and low < end and not (in_place and (low, high) == (start, end)):
                raise ValueError(f"L2 {other} and {name} ranges overlap")
    return tuple(intervals)


def tiled(live, low: int, high: int, source: Transfer) -> bool:
    """Whether unmodified results give the source [low, high) its geometry.

    One result of the source's interval and shape does; so do one-row results of its width
    that follow each other without a gap from low to high, their channels adding up to its
    own, as Apple's attention writes four results into the channel windows of one L2 map.
    """
    shape = (source.channels, source.height, source.width)
    if (low, high, shape) in live:
        return True
    channel = align_up(source.width * 2, 16)
    pieces = sorted(item for item in live if low <= item[0] and item[1] <= high and item[2][1:] == shape[1:])
    end, channels = low, 0
    for start, stop, (count, _, _) in pieces:
        if start != end or stop - start != count * channel:
            return False
        end, channels = stop, channels + count
    return source.height == 1 and end == high == low + source.channels * channel and channels == source.channels


def check_continuations(images) -> None:
    """Require each L2 reader to match an unmodified earlier result buffer.

    Equal intervals over equal complete-height shapes give the reader the writer's pitches;
    one-row results may also tile the reader's channels.
    """
    live = []
    for image in images:
        image = sparse_source_config(image)
        decoded = geometry(image)
        intervals = check_l2(image, decoded)
        if not intervals:
            continue
        result = decoded[-1]
        if value(image, fields.L2.l2_src_type) == fields.L2Access.L2_READ:
            for source, (_, low, high) in zip(decoded[:-1], intervals):
                if not source.register and not tiled(live, low, high, source):
                    raise ValueError("L2 source requires a matching unmodified preceding result")
        writes = [interval for transfer, interval in zip(decoded, intervals)
                  if transfer.register or transfer is result]
        for _, low, high in writes:
            live = [item for item in live if item[1] <= low or high <= item[0]]
        if value(image, fields.L2.l2_result_type) == fields.L2Access.L2_READ:
            live.append((*intervals[-1][1:], (result.channels, result.height, result.width)))


def check_coefficient_lanes(lanes: int, enabled_slots: int) -> None:
    """Require equal packed-lane and enabled-slot counts in a coefficient stream."""
    if lanes != enabled_slots:
        raise ValueError(f"coefficient lane count {lanes} with {enabled_slots} DMA slots is not decoded yet")


__all__ = ["L2_CAPACITY", "Transfer", "check_coefficient_lanes", "check_continuations", "check_l2", "geometry", "transfers"]
