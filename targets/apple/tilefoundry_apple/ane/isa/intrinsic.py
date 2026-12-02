"""Encode feature-map transfers and engine operations as configuration register maps."""

import struct
from collections.abc import Mapping

from . import dma, fields, rules, window_rules
from .arith import align_up
from .tensor_desc import NE_CHANNEL_GROUP, SURFACE_ROW_ALIGN, Engine, TensorDesc

FP16_BYTES = 2
L2_UNIT = 16
STREAM_TAG = 1
DEST_TAG = 1
DATA_SET_ID = 14
PLANAR_MIN_ROW_BYTES = 32
NEURAL_MIN_ROW_BYTES = 16

NE_WIDTH_UNIT = 256
NE_BINARY_POINT = 28
NE_OUTPUT_SELECT = 1

SOURCE_HINT = 0x21
SECOND_SOURCE_HINT = 0x20
DESCRIPTOR_MARKER = 0xDEAD
SOURCE_CACHE_HINT = 0xCE
DEST_HINT = 0x3
F16_TRUNC = 3
INTERLEAVE = 1
FIFO_MODE = 1
KERNEL_ARMED = 1
COMMON_FORMAT_F16 = 2


L2 = fields.L2()
PE = fields.PE()
NE = fields.NE()
COMMON = fields.Common()
SRC_DMA = fields.TileDMASrc()
DST_DMA = fields.TileDMADst()
KERNEL_DMA = fields.KernelDMA()

def fp16(value: float, name: str) -> int:
    """Encode one immediate as an fp16 bit pattern."""
    try:
        return int.from_bytes(struct.pack("<e", value), "little")
    except OverflowError as error:
        raise ValueError(f"{name} {value} does not fit fp16") from error


def fp32(value: float, name: str) -> int:
    """Encode one immediate as an fp32 bit pattern."""
    try:
        return int.from_bytes(struct.pack("<f", value), "little")
    except OverflowError as error:
        raise ValueError(f"{name} {value} does not fit fp32") from error


def splice(*parts: Mapping[int, int]) -> fields.Writes:
    """Combine primitive fields, rejecting different values for overlapping writes."""
    image = fields.Writes()
    for part in parts:
        image.merge(part)
    return image


def require_row_width(desc: TensorDesc, minimum: int) -> None:
    """Reject a feature map whose dense row selects an undecoded format entry."""
    desc.validate_feature()
    dense = desc.width * FP16_BYTES
    if dense < minimum:
        raise ValueError(
            f"feature map {desc.channels}x{desc.height}x{desc.width} has a {dense} "
            f"byte dense row; the format entry for rows below {minimum} bytes is not decoded yet"
        )


def row_stride(name: str, byte_stride: int) -> dict[str, int]:
    """The row-stride field, omitted for a feature map whose extent the hardware ignores."""
    return {} if byte_stride == 0 else {name: dram_units(byte_stride)}


def dram_units(byte_stride: int) -> int:
    """Express a DRAM stride in the unit its field holds."""
    if byte_stride % SURFACE_ROW_ALIGN:
        raise ValueError(f"stride {byte_stride} is not a multiple of {SURFACE_ROW_ALIGN}")
    return byte_stride // SURFACE_ROW_ALIGN


def l2_units(byte_stride: int) -> int:
    """Express an L2 stride in the unit its field holds."""
    if byte_stride % L2_UNIT:
        raise ValueError(f"stride {byte_stride} is not a multiple of {L2_UNIT}")
    return byte_stride // L2_UNIT


def split_address(address: int) -> tuple[int, int]:
    """Split a byte address into the low and high words the DMA programs."""
    if not 0 <= address < (1 << 64):
        raise ValueError(f"address {address:#x} does not fit 64 bits")
    return address & 0xFFFFFFFF, address >> 32


def staged_flags(fresh: bool, *producers: Engine | None) -> dict[str, int]:
    """Return the buffer-reuse bits a descriptor programs for its staged slots.

    A descriptor that stages into fresh L2 buffers marks each slot as first use;
    a descriptor that continues a stream reuses the buffers its predecessor left
    behind, so it clears those bits and tags its DMA words with the stream index.
    A source read from the results of ``producers`` keeps each of those engines' result bits set.
    """
    alias = 1 if fresh else 0
    return {
        "l2_src_alias_conv_src": alias,
        "l2_src_alias_conv_rslt": 1 if Engine.NEURAL in producers else alias,
        "l2_src_alias_planar_src": alias,
        "l2_src_alias_planar_rslt": 1 if Engine.PLANAR in producers else alias,
        "l2_result_alias_src": alias,
        "l2_result_alias_rslt": alias,
        "l2_result_alias_planar_src": alias,
        "l2_result_alias_planar_rslt": alias,
    }


def dma_source(
    channel: int = 0, *, row: int = 0, address: int = 0, tag: int = 0, interleave: int = INTERLEAVE,
    hint: int = SOURCE_HINT, cache: int = SOURCE_CACHE_HINT, phase: int | None = None,
) -> fields.Writes:
    """Encode a tiled surface read, including optional row pitch and scratch phase."""
    low, high = split_address(address)
    words = SRC_DMA.pack(
        tile_dma_src_hint=hint, tile_dma_src_data_set_id=DATA_SET_ID, tile_dma_src_user_tag=tag,
        tile_dma_src_cache_hint=cache, tile_dma_src_base_addr_lo=low, tile_dma_src_base_addr_hi=high,
        **row_stride("tile_dma_src_row_stride", row),
        **row_stride("tile_dma_src_channel_stride", channel),
        tile_dma_src_format_mode=fields.TensorFormatMode.COMPRESSED, tile_dma_src_trunc=F16_TRUNC,
        tile_dma_src_memory_format=fields.TensorMemoryFormat.TILED, tile_dma_src_interleave=interleave,
    )
    if phase is not None:
        words[fields.TileDMASrc.tile_dma_src_hint.addr] |= (16 + phase) << 24
    return words


def dma_result(
    channel: int = 0, *, row: int = 0, address: int = 0, tag: int = 0, interleave: int = INTERLEAVE,
    hint: int = DEST_HINT, control: int = 0,
) -> fields.Writes:
    """Encode a tiled surface write with optional pitch and scratch control bits."""
    low, high = split_address(address)
    words = DST_DMA.pack(
        tile_dma_dst_enable=1, tile_dma_dst_hint=hint, tile_dma_dst_data_set_id=DATA_SET_ID,
        tile_dma_dst_user_tag=tag, tile_dma_dst_fifo_mode=FIFO_MODE,
        tile_dma_dst_base_addr_lo=low, tile_dma_dst_base_addr_hi=high,
        **row_stride("tile_dma_dst_row_stride", row),
        **row_stride("tile_dma_dst_channel_stride", channel),
        tile_dma_dst_format_mode=fields.TensorFormatMode.COMPRESSED, tile_dma_dst_trunc=F16_TRUNC,
        tile_dma_dst_memory_format=fields.TensorMemoryFormat.TILED, tile_dma_dst_interleave=interleave,
        tile_dma_dst_zero_pad_first=1, tile_dma_dst_zero_pad_last=1,
    )
    words[fields.TileDMADst.tile_dma_dst_enable.addr] |= control
    return words


def load(source: TensorDesc, *, address: int = 0, fresh: bool = True, l2_base: int) -> dict[int, int]:
    """Program reading one feature map by DMA into the planar engine's L2 buffer at *l2_base*.

    The read claims its block anew, so it marks every slot as first use even when an
    earlier descriptor used the same block; *fresh* only selects the stream tag.
    """
    require_row_width(source, PLANAR_MIN_ROW_BYTES)
    return splice(
        COMMON.pack(
            cin=source.channels, win=source.width, hin=source.height, din=1,
            common_in_fmt=COMMON_FORMAT_F16, common_src2_in_fmt=COMMON_FORMAT_F16,
        ),
        L2.pack(
            l2_src_type=fields.L2Access.DMA_READ,
            l2_src_base_address=l2_units(l2_base),
            **staged_flags(True),
            l2_src_dma_format=fields.TensorFormatMode.COMPRESSED,
            l2_src_interleave=INTERLEAVE,
            l2_src_channel_stride=l2_units(source.l2_channel),
            l2_src_row_stride=l2_units(source.l2_row),
            l2_src_depth_stride=l2_units(source.l2_row),
            l2_src_group_stride=l2_units(source.l2_row),
        ),
        dma_source(source.channel, row=source.dram_row_stride, address=address,
                   tag=0 if fresh else STREAM_TAG),
    )


def load_chained(
    source: TensorDesc, engine: Engine = Engine.PLANAR, *, producer: Engine, second: Engine | None = None,
    address: int = 0,
) -> dict[int, int]:
    """Read a source the previous descriptor left staged instead of reloading it.

    A chained pass reads the L2 buffer its predecessor filled, so it programs no
    source DMA at all and leaves the access type at L2 read.  The reference
    streams for an add-then-pool and an abs-then-add chain both show a chained
    descriptor carrying no source DMA block, which is what this encodes.
    ``producer`` is the engine whose pass filled the buffer, ``second`` the one that
    filled a second source. A planar pass reads rows
    of any width; the Apple streams show 16 byte and 2 byte rows read from L2.
    """
    if engine is not Engine.PLANAR:
        require_row_width(source, PLANAR_MIN_ROW_BYTES)
    window = dict(win=source.width, hin=source.height, din=1)
    if engine is Engine.PLANAR:
        window.update(common_in_fmt=COMMON_FORMAT_F16, common_src2_in_fmt=COMMON_FORMAT_F16)
    return splice(
        COMMON.pack(cin=source.channels, **window),
        L2.pack(
            l2_src_type=fields.L2Access.L2_READ,
            l2_src_base_address=l2_units(address),
            **staged_flags(False, producer, second),
            l2_src_interleave=INTERLEAVE,
            l2_src_channel_stride=l2_units(source.l2_channel),
            l2_src_row_stride=l2_units(source.l2_row),
        ),
    )


def load_second_chained(
    source: TensorDesc, *, address: int, broadcast: bool = False
) -> dict[int, int]:
    """Read the second source from the L2 buffer an earlier descriptor filled.

    Like ``load_chained`` it programs no DMA; the second stream stays off and only
    the buffer base and its channel and row pitches are set. A one-channel source that
    a *broadcast* applies to every channel has no channel pitch.
    """
    require_row_width(source, PLANAR_MIN_ROW_BYTES)
    return L2.pack(
        l2_src2_base_address=l2_units(address),
        **({} if broadcast else {"l2_src2_channel_stride": l2_units(source.l2_channel)}),
        l2_src2_row_stride=l2_units(source.l2_row),
    )


def store(
    destination: TensorDesc,
    *,
    result_base: int,
    address: int = 0,
    fresh: bool = True,
    declare: bool = True,
    declared: TensorDesc | None = None,
    producer: Engine | None = None,
    second: Engine | None = None,
    to_dram: bool = True,
    swap_pitches: bool = False,
    pitched: bool = True,
) -> dict[int, int]:
    """Program writing one feature map: the L2 result buffer at *result_base* and the result DMA.

    A transposing pass that makes the height of its source the outer axis of the result
    programs *swap_pitches*: its row and channel pitches name the other two axes. A
    result that is not *pitched* lies along one row of L2 and programs no pitches.
    """
    destination.validate_feature()
    if declared is not None:
        declared.validate_feature()
    l2_row, l2_channel = destination.l2_row, destination.l2_channel
    dram_row, dram_channel = destination.dram_row_stride, destination.channel
    if swap_pitches:
        l2_row, l2_channel = l2_channel, l2_row
        dram_row, dram_channel = dram_channel, dram_row
    return splice(
        COMMON.pack(
            **(
                {}
                if not declare
                else {
                    "wout": (destination if declared is None else declared).width,
                    "hout": (destination if declared is None else declared).height,
                    "dout": 1,
                    "cout": (destination if declared is None else declared).channels,
                }
            ),
            common_out_fmt=COMMON_FORMAT_F16,
        ),
        L2.pack(
            l2_result_type=fields.L2Access.DMA_READ if to_dram else fields.L2Access.L2_READ,
            **({"l2_result_buffer_mode": 1} if to_dram else {}),
            **staged_flags(fresh, producer, second),
            l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED,
            l2_result_interleave=INTERLEAVE,
            **(
                {} if to_dram or not pitched else {
                    "l2_result_channel_stride": l2_units(l2_channel),
                    "l2_result_row_stride": l2_units(l2_row),
                }
            ),
            l2_result_address=l2_units(result_base),
        ),
        {} if not to_dram else dma_result(
            dram_channel, row=dram_row, address=address, tag=0 if fresh else STREAM_TAG,
        ),
    )


KERNEL_DMA_COEFF_SLOTS = 16
KERNEL_DMA_MIN_BLOCK = 64


def coefficient_dma(
    outputs: int,
    inputs: int,
    *,
    index: int = 0,
    armed: bool = True,
    address: int = 0,
    stride: int | None = None,
    sparse_lanes: tuple[int, ...] = (),
) -> dict[int, int]:
    """Program the coefficient stream of one convolution.

    Every input column owns a coefficient block of ``outputs`` fp16 values, so the
    column offsets step by that block and the per-column length is the same value.
    A lookup-table activation leads every lane with its table, so its ``stride``
    covers the table and the weights. The lane tags hold the low eight bits of the task index.
    A sparse pass uses its packed lane lengths instead of a constant stride.
    """
    if not 1 <= inputs:
        raise ValueError(f"coefficient columns {inputs} must be positive")
    columns = max(1, -(-inputs // KERNEL_DMA_COEFF_SLOTS))
    payload = columns * outputs * FP16_BYTES
    block = max(
        KERNEL_DMA_MIN_BLOCK,
        -(-payload // KERNEL_DMA_MIN_BLOCK) * KERNEL_DMA_MIN_BLOCK,
    )
    if stride is not None:
        block = stride
    if sparse_lanes and (
        stride is not None
        or len(sparse_lanes) != min(inputs, KERNEL_DMA_COEFF_SLOTS)
        or any(size <= 0 or size % KERNEL_DMA_MIN_BLOCK for size in sparse_lanes)
    ):
        raise ValueError("sparse coefficient DMA needs one positive aligned length per active lane")
    image = KERNEL_DMA.pack(
        kernel_dma_src_enable=1,
        kernel_dma_armed=int(armed),
        kernel_dma_coeff_present=1,
        kernel_dma_coeff_tag=index + 1,
        **({"kernel_sparse_fmt": 1} if sparse_lanes else {}),
    )
    offset = 0
    for slot in range(len(sparse_lanes) or KERNEL_DMA_COEFF_SLOTS):
        active = slot < inputs
        length = sparse_lanes[slot] if sparse_lanes else block
        for group, value in (
            (KERNEL_DMA.kernel_dma_src_coeff_dma_en, int(active)),
            (KERNEL_DMA.kernel_dma_src_coeff_loaded, int(active)),
            (KERNEL_DMA.kernel_dma_src_coeff_tag, index & 0xFF if active else 0),
            (KERNEL_DMA.kernel_dma_src_coeff_base_offset, dram_units(offset)),
            (KERNEL_DMA.kernel_dma_src_coeff_mem_buffer_size, dram_units(length)),
        ):
            field = group[slot]
            if value == 0 and field.lo != 16:
                continue
            if (
                group is KERNEL_DMA.kernel_dma_src_coeff_mem_buffer_size
                and not sparse_lanes and block == KERNEL_DMA_MIN_BLOCK
            ):
                continue
            image.put(field, value)
        offset += length
    return image


def convolution(
    source: TensorDesc,
    destination: TensorDesc,
    *,
    index: int,
    ocg_size: int,
    coeff_stride: int | None = None,
    kernel_width: int = 1,
    kernel_height: int = 1,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    active_nodes: int = 4,
    multi_tile: bool = False,
    coeff_base: int = 0,
    nonlinear: fields.NENonlinear = fields.NENonlinear.NONE,
    bias: bool = False,
    depthwise: bool = False,
    palette_bits: int = 0,
    armed: bool | None = None,
    streamed: bool = False,
    staged_source: bool = False,
    to_dram: bool = True,
    source_base: int = 0,
    result_base: int | None = None,
    read_config: bool = True,
    address: int = 0,
    sparse_lanes: tuple[int, ...] = (),
    source_dma: bool = False,
    l2_barrier: bool = False,
) -> dict[int, int]:
    """Program one convolution pass over a staged source with a coefficient stream.

    The pass reads a staged source. With ``source_dma``, the short sparse form
    stages and consumes its own source in the same descriptor. With ``bias``
    each pass leads its weights with one fp16 bias word per lane output.
    A ``depthwise`` pass programs unicast. ``palette_bits`` selects indexed weights.
    """
    source.validate_feature()
    destination.validate_feature()
    if source_dma:
        if (not sparse_lanes or stride != (1, 2) or not to_dram or index
                or source.shape[1:] != dma.SHORT_SPARSE_ROW or destination.channels != source.channels
                or (kernel_height, kernel_width) != (1, 3) or padding not in ((0, 0), (0, 1))
                or destination.width != dma.window_counts(source.width, kernel_width, stride[1], padding[1])[0]):
            raise ValueError("direct sparse convolution requires one strided source and result DMA")
        result_base = source.l2_extent
        read_config = False
    if to_dram and result_base is None:
        raise ValueError("convolution result base must be stated; it may not overlap the staged source")
    kernel = {}
    if palette_bits or sparse_lanes:
        kernel = dict(kernel_format=fields.KernelFormat.FP16, kernel_palettized=bool(palette_bits),
                      kernel_palette_bits=palette_bits or 8)
    if sparse_lanes:
        if (depthwise or staged_source or source.height != 1 or destination.height != 1
                or kernel_height != 1 or kernel_width not in (1, 3)
                or stride not in ((1, 2), (2, 2)) or palette_bits not in (0, 6)):
            raise ValueError("sparse convolution geometry is not decoded yet")
        kernel["kernel_sparse_fmt"] = 1
    words = splice(
        {fields.KernelDMA.kernel_dma_src_base_lo.addr: coeff_base & 0xFFFFFFFF,
         fields.KernelDMA.kernel_dma_src_base_hi.addr: coeff_base >> 32},
        COMMON.pack(
            cin=source.channels,
            cout=destination.channels,
            **(
                {"win": 1, "hin": 1, "din": 1, "wout": 1, "hout": 1, "dout": 1, "tile_height": 1}
                if staged_source
                else {
                    "wout": destination.width,
                    "hout": destination.height,
                    "dout": 1,
                    "tile_height": destination.height,
                    **(
                        {"shift_preferred": 3, "shift_minimum": 3, "shift_maximum": 3}
                        if multi_tile
                        else {"shift_maximum": 3} if not (streamed or sparse_lanes) else {}
                    ),
                }
            ),
            ne_ocg_size=ocg_size,
            source_routing=1,
            task_type=fields.TaskType.NE,
            active_nodes=active_nodes,
            node_id=1,
            **({"l2_barrier": 1} if l2_barrier else {}),
            **({"num_groups": 1, "unicast_en": 1, "unicast_cin": 1} if depthwise else {}),
            **({"output_transpose": 1, "small_source_mode": 1} if staged_source else {}),
        ),
        {}
        if staged_source
        else COMMON.pack(
            kw=kernel_width,
            kh=kernel_height,
            sx=stride[1],
            sy=stride[0],
            pad_left=padding[1],
            pad_top=padding[0],
            out_offset_x=1,
            out_offset_y=1,
        ),
        L2.pack(
            **(
                {}
                if not read_config
                else {
                    "l2_src_type": fields.L2Access.L2_READ,
                    **(
                        {"l2_src_dependent": 2, "l2_src_interleave": INTERLEAVE}
                        if staged_source
                        else {}
                    ),
                }
            ),
            **({} if not staged_source else {"l2_src_base_address": l2_units(source_base)}),
            l2_src_channel_stride=l2_units(source.l2_channel),
            l2_result_type=(fields.L2Access.DMA_READ if to_dram else fields.L2Access.L2_READ),
            **({} if not to_dram else {"l2_result_buffer_mode": 1}),
            l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED,
            l2_result_interleave=INTERLEAVE,
            **(
                {} if to_dram else {
                    "l2_result_channel_stride": l2_units(destination.l2_channel),
                    "l2_result_row_stride": l2_units(destination.l2_row),
                }
            ),
            **(
                {}
                if result_base is None and not to_dram
                else {
                    "l2_result_address": l2_units(
                        result_base
                    )
                }
            ),
        ),
        NE.pack(
            **kernel,
            op=fields.NEOp.CONV,
            ne_bias=int(bias),
            ne_binary_point=NE_BINARY_POINT,
            arg_output_select=NE_OUTPUT_SELECT,
            post_scale=fp16(1.0, "post_scale"),
            nonlinear_mode=nonlinear,
        ),
        coefficient_dma(
            destination.channels,
            source.channels,
            index=index,
            armed=armed if armed is not None else to_dram,
            stride=coeff_stride,
            sparse_lanes=sparse_lanes,
        ),
        {}
        if not to_dram
        else dma_result(
            0 if staged_source else destination.channel,
            row=0 if staged_source else destination.dram_row_stride, address=address, tag=index & 0xFF,
        ),
    )

    if not source_dma:
        return words
    require_row_width(source, PLANAR_MIN_ROW_BYTES)
    words.merge(dma_source(source.channel, row=source.dram_row_stride))
    words.merge(COMMON.pack(win=source.width, hin=1))
    del words[fields.Common.dout.addr]
    words.merge(L2.pack(
        **staged_flags(True),
        l2_src_type=fields.L2Access.DMA_READ, l2_src_dma_format=fields.TensorFormatMode.COMPRESSED,
        l2_src_interleave=INTERLEAVE,
        l2_src_row_stride=l2_units(source.l2_row), l2_src_depth_stride=l2_units(source.l2_row),
        l2_src_group_stride=l2_units(source.l2_row),
    ))
    return words


def sparse_chain_first(source: TensorDesc, middle: TensorDesc, *, coeff_stride: int, profile=None) -> dict[int, int]:
    """Fuse a GMEM read with the dense p6 producer of a verified sparse continuation."""
    if profile is not None and (source.shape, middle.shape) != (profile.source, profile.middle.shape):
        raise ValueError("sparse producer operands disagree with the verified window")
    if profile is None:
        profile = next((window for window in window_rules.SPATIAL_WINDOWS
                        if (source.shape, middle.shape) == (window.source, window.middle.shape)), None)
    if profile is None and (source.shape[1:] != dma.SHORT_SPARSE_ROW or middle.shape != source.shape):
        raise ValueError("sparse continuation requires the decoded short-row or interior producer")
    words = splice(
        load(source, l2_base=middle.l2_extent),
        convolution(source, middle, index=0, ocg_size=rules.convolution_groups(middle.channels), coeff_stride=coeff_stride,
                    kernel_width=3, padding=(0, profile.left if profile is not None else 1), palette_bits=6, bias=True,
                    nonlinear=fields.NENonlinear.LUT, to_dram=False, streamed=True, read_config=False),
    )
    for addr in (COMMON.din.addr, COMMON.common_in_fmt.addr, COMMON.dout.addr, L2.l2_result_row_stride.addr):
        del words[addr]
    if profile is not None:
        pitch = profile.source_l2_pitch
        words.put(L2.l2_src_channel_stride, l2_units(pitch))
        for field in (L2.l2_src_row_stride, L2.l2_src_depth_stride, L2.l2_src_group_stride):
            words.put(field, l2_units(pitch * source.channels))
    return words


def sparse_chain_last(
    middle: TensorDesc, destination: TensorDesc, *, coefficient_base: int, lane_sizes: tuple[int, ...],
    stride: tuple[int, int], padding: tuple[int, int], index: int, address: int = 0,
    armed: bool | None = None, to_dram: bool = True,
) -> fields.Writes:
    """Consume the dense producer and write the scheduled channel window."""
    words = splice(
        load_chained(middle, Engine.NEURAL, producer=Engine.NEURAL),
        convolution(middle, destination, index=index, ocg_size=rules.convolution_groups(destination.channels), coeff_base=coefficient_base,
                    kernel_width=3, stride=stride, padding=padding,
                    palette_bits=6, bias=True,
                    nonlinear=fields.NENonlinear.LUT, result_base=middle.l2_extent, read_config=False,
                    sparse_lanes=lane_sizes, address=address, armed=armed,
                    to_dram=to_dram, l2_barrier=not to_dram),
    )
    for addr in (COMMON.din.addr, COMMON.dout.addr, L2.l2_src_base_address.addr, L2.l2_src_row_stride.addr):
        del words[addr]
    if index > 1:
        del words[L2.l2_src_type.addr]
    if not to_dram:
        del words[L2.l2_result_row_stride.addr]
        if index > 1:
            words.put(L2.l2_result_alias_planar_src, 1)
    return words


def planar_geometry(width, channels, *, height=1):
    return COMMON.pack(win=width, hin=height, cin=channels, wout=width, hout=height, cout=channels,
                         tile_height=height, node_id=0)


def transpose_bypass(width, channels, stage):
    return splice(
        COMMON.pack(win=width, hin=1, cin=channels, wout=width, hout=1, cout=channels, num_groups=1,
                      unicast_en=1, unicast_cin=8, tile_height=1, source_routing=1, task_type=fields.TaskType.NE,
                      shift_preferred=bool(stage), shift_minimum=stage == 1, shift_maximum=bool(stage),
                      active_nodes=4, output_transpose=1, fill_lower_nodes_first=1, node_id=1),
        NE.pack(op=fields.NEOp.BYPASS, kernel_mode=1, ne_binary_point=NE_BINARY_POINT,
                  arg_output_select=NE_OUTPUT_SELECT, post_scale=fp16(1.0, "post_scale")),
    )


def retag_coefficients(words, index):
    for field in fields.KernelDMA.kernel_dma_src_coeff_tag:
        words.put(field, index)
    words.put(fields.KernelDMA.kernel_dma_coeff_tag, index + 1)


def add_interleaved(group, base, index, count):
    """Add the interleaved constant to one NE result and store its channel window."""
    if not any(group == window.group and count in window.counts for window in window_rules.SPATIAL_WINDOWS) or not (
        0 < index <= 2 * count and index % 2 == 0
    ):
        raise ValueError("position ADD needs a verified channel window")
    width = group.width
    dma_pitch = width * group.element_bytes * window_rules.INTERLEAVE
    position_offset = (index // 2 - 1) * group.channels * width * group.element_bytes
    output_offset = (count - index // 2) * group.channels * group.channel
    src2 = base + group.l2_extent + 64
    compact = count == 8 or index < 2 * count
    patch = 7 if compact else 9
    local_pitch = 256 if compact else group.l2_channel
    local_plane = local_pitch * group.channels
    output = store(group, result_base=src2 + local_plane, address=output_offset, fresh=False, declare=False)
    del output[L2.l2_src_type.addr]
    words = splice(
        COMMON.pack(win=width, hin=1, cin=group.channels, cout=group.channels, wout=width, hout=1, tile_height=1,
               patch_width=patch, source_routing=2, task_type=fields.TaskType.PE_EW_BINARY, node_id=0),
        L2.pack(l2_src_type=fields.L2Access.L2_READ, l2_src_second_stream=1, l2_src_dependent=1,
                l2_src_dma_format=fields.TensorFormatMode.COMPRESSED, l2_src_interleave=window_rules.INTERLEAVE,
                l2_src_alias_planar_rslt=int(not compact), l2_src_base_address=l2_units(base),
                l2_src_channel_stride=l2_units(group.l2_channel),
                l2_src2_base_address=l2_units(src2), l2_src2_channel_stride=l2_units(local_pitch),
                l2_src2_row_stride=l2_units(local_plane), l2_src2_depth_stride=l2_units(local_plane),
                l2_src2_group_stride=l2_units(local_plane)),
        SRC_DMA.pack(tile_dma_src_hint=SOURCE_HINT, tile_dma_src2_hint=SECOND_SOURCE_HINT,
                 tile_dma_src2_data_set_id=DATA_SET_ID, tile_dma_src2_user_tag=index,
                 tile_dma_src2_cache_hint=SOURCE_CACHE_HINT,
                 tile_dma_src2_base_addr_lo=position_offset, tile_dma_src2_base_addr_hi=0,
                 tile_dma_src2_channel_stride=dram_units(dma_pitch),
                 tile_dma_src2_format_mode=fields.TensorFormatMode.COMPRESSED, tile_dma_src2_trunc=F16_TRUNC,
                 tile_dma_src2_memory_format=fields.TensorMemoryFormat.TILED, tile_dma_src2_interleave=window_rules.INTERLEAVE),
        PE.pack(second_source=2),
        output,
    )
    del words[COMMON.common_out_fmt.addr]
    words.put(DST_DMA.tile_dma_dst_user_tag, index)
    if index == 2 * count:
        words.put(fields.KernelDMA.kernel_dma_armed, 1)
    return words


NE_LUT_BYTES = 128


def activation(
    source: TensorDesc,
    *,
    lut_bytes: int = NE_LUT_BYTES,
    address: int = 0,
    dest_address: int = 0,
) -> dict[int, int]:
    """Program a neural engine activation that reads a lookup table.

    The reference streams for silu and sigmoid are register-identical: the
    activation lives in the table the descriptor points at, so the words carry
    only its size and enable.  Every stride here is the dense row of the staged
    row, and the result lands one row along.
    """
    source.validate_feature()
    row = source.width * FP16_BYTES
    column = l2_units(row)
    return splice(
        COMMON.pack(
            win=source.width,
            hin=source.height,
            din=1,
            cin=source.channels,
            cout=source.channels,
            wout=source.width,
            hout=source.height,
            dout=1,
            ne_ocg_size=0,
            num_groups=1,
            unicast_en=1,
            unicast_cin=1,
            tile_height=1,
            node_id=1,
        ),
        L2.pack(
            l2_src_type=fields.L2Access.DMA_READ,
            l2_src_alias_conv_src=1,
            l2_src_alias_conv_rslt=1,
            l2_src_dma_format=fields.TensorFormatMode.COMPRESSED,
            l2_src_interleave=INTERLEAVE,
            l2_src_alias_planar_src=1,
            l2_src_alias_planar_rslt=1,
            l2_src_channel_stride=column,
            l2_src_row_stride=column,
            l2_src_depth_stride=column,
            l2_src_group_stride=column,
            l2_result_type=fields.L2Access.DMA_READ,
            l2_result_buffer_mode=1,
            l2_result_alias_src=1,
            l2_result_alias_rslt=1,
            l2_result_dma_fmt=fields.TensorFormatMode.COMPRESSED,
            l2_result_interleave=INTERLEAVE,
            l2_result_alias_planar_src=1,
            l2_result_alias_planar_rslt=1,
            l2_result_address=column,
        ),
        NE.pack(
            kernel_format=fields.KernelFormat.FP16,
            kernel_palette_bits=8,
            ne_lut_mode=1,
            op=fields.NEOp.BYPASS,
            kernel_mode=1,
            ne_binary_point=NE_BINARY_POINT,
            nonlinear_mode=fields.NENonlinear.LUT,
            arg_output_select=NE_OUTPUT_SELECT,
            post_scale=fp16(1.0, "post_scale"),
        ),
        dma_source(address=address),
        dma_result(address=dest_address),
        KERNEL_DMA.pack(
            kernel_dma_src_enable=1,
            kernel_dma_armed=1,
            kernel_dma_coeff_present=1,
            kernel_dma_coeff_tag=1,
            nonlinear_lut_enable=1,
            nonlinear_lut_loaded=1,
            nonlinear_lut_size=dram_units(lut_bytes),
        ),
        KERNEL_DMA.pack(
            kernel_dma_lut_base=0,
            kernel_dma_aux_base_lo=0,
            kernel_dma_aux_base_hi=0,
        ),
    )


def multiply(
    channels: int,
    height: int,
    width: int,
    *,
    second_base: int,
    result_base: int,
    patch: tuple[int, int],
    transpose: bool,
    result_config: int = 0,
    result_stride: int | None = None,
    read_config: int = 0,
    to_dram: bool = False,
    lut_armed: bool = False,
    index: int = 0,
    width_stride: int | None = None,
    address: int = 0,
    second_address: int = 0,
) -> dict[int, int]:
    """Multiply two staged sources and write the product where the plan says.

    The operand layout, the rasterization patch, the transposition flags and the
    result slot all come from the memory allocator, so the caller passes them;
    only the register encoding is derived here.  ``result_config`` carries the
    allocator's L2 result configuration word when it is not the plain read form.
    """
    low, high = split_address(address)
    return splice(
        COMMON.pack(
            win=width,
            hin=height,
            din=1,
            cin=channels,
            cout=channels,
            wout=width,
            hout=height,
            dout=1,
            tile_height=1,
            patch_width=patch[0],
            patch_height=patch[1],
            **({} if not transpose else {"pe_src1_transpose": 1, "pe_src2_transpose": 1}),
            source_routing=1,
            task_type=fields.TaskType.PE_EW_BINARY,
            node_id=0,
        ),
        L2.pack(
            l2_src_type=fields.L2Access.L2_READ,
            l2_src_alias_conv_rslt=1,
            l2_src_interleave=INTERLEAVE,
            l2_src2_base_address=l2_units(second_base),
            **({} if not read_config else {"l2_src_channel_stride": read_config}),
            **(
                {}
                if not result_config
                else {
                    "l2_result_type": (
                        fields.L2Access.DMA_READ if to_dram else fields.L2Access.L2_READ
                    ),
                    **({} if not to_dram else {"l2_result_buffer_mode": 1}),
                    "l2_result_dma_fmt": fields.TensorFormatMode.COMPRESSED,
                    "l2_result_interleave": INTERLEAVE,
                }
            ),
            l2_result_address=l2_units(result_base),
            **(
                {}
                if result_stride is None
                else {"l2_result_channel_stride": l2_units(result_stride)}
            ),
        ),
        PE.pack(op=fields.PEOp.MUL, second_source=2),
        {} if not lut_armed else KERNEL_DMA.pack(kernel_dma_armed=1),
        (
            {}
            if not to_dram
            else dma_result(address=second_address, tag=index)
        ),
    )


def end_of_network() -> dict[int, int]:
    """Mark the descriptor that finishes the stream.

    Only the last descriptor of a stream carries this word; earlier descriptors
    leave it at reset, so a multi-descriptor stream does not repeat it.
    """
    return KERNEL_DMA.pack(kernel_dma_armed=KERNEL_ARMED)


def compute_pe(
    kind: fields.TaskType,
    output: TensorDesc,
    *,
    op: fields.PEOp | None = None,
    second_source: int | None = None,
    source_routing: int = 1,
    declared_in: TensorDesc | None = None,
    declared_out: TensorDesc | None = None,
    tile_height: int | None = None,
    pool_mode: fields.PoolMode = fields.PoolMode.NONE_OR_SUM,
    compare: int | None = None,
    window: tuple[int, int, int, int] | None = None,
    padding: tuple[int, int] = (0, 0),
    patch: tuple[int, int] | None = None,
    pre_scale: float = 1.0,
    scale: float = 1.0,
    bias: float = 0.0,
    absolute: bool = False,
    square: bool = False,
    clamp: tuple[float, float] | None = None,
    source_relu: bool = False,
    final_scale: float = 1.0,
    post: fields.PENonlinear = fields.PENonlinear.NONE,
    epsilon: float = 0.0,
    to_width: bool = False,
    broadcast: bool = False,
) -> dict[int, int]:
    """Program one planar engine pass over an already loaded feature map.

    A reduction multiplies its result by the fp32 ``final_scale``, whose word is
    left unwritten at one, adds the fp16 *epsilon* and applies *post*; *to_width* lays
    the results of its channels along one row. A *broadcast* applies a one-channel
    second source to every channel.
    """
    output.validate_feature()
    geometry_in = output if declared_in is None else declared_in
    geometry_out = output if declared_out is None else declared_out
    geometry_in.validate_feature()
    geometry_out.validate_feature()
    shape = (
        {}
        if window is None
        else {
            "kw": window[0],
            "kh": window[1],
            "sx": window[2],
            "sy": window[3],
            "pad_left": padding[0],
            "pad_top": padding[1],
            "out_offset_x": 1 if window is not None else 0,
            "out_offset_y": 1 if window is not None else 0,
        }
    )
    size = {} if patch is None else {"patch_width": patch[0], "patch_height": patch[1]}
    low, high = (0.0, float("inf")) if clamp is None else clamp
    if not low <= high:
        raise ValueError(f"clamp bounds {clamp} are not ordered")
    return splice(
        COMMON.pack(
            **shape,
            **size,
            win=geometry_in.width,
            hin=geometry_in.height,
            din=1,
            cin=geometry_in.channels,
            wout=geometry_out.width,
            hout=geometry_out.height,
            dout=1,
            cout=geometry_out.channels,
            common_in_fmt=COMMON_FORMAT_F16,
            common_src2_in_fmt=COMMON_FORMAT_F16,
            common_out_fmt=COMMON_FORMAT_F16,
            tile_height=output.height if tile_height is None else tile_height,
            **({"pe_src2_broadcast": 1} if broadcast else {}),
            **({"pe_output_cto_w": 1} if to_width else {}),
            source_routing=source_routing,
            task_type=kind,
            node_id=0,
        ),
        L2.pack(
            pe_src1_re_lu=int(source_relu),
            **({} if compare is None else {"l2_reduce_compare": compare}),
        ),
        PE.pack(
            **({} if second_source is None else {"second_source": second_source}),
            pool_mode=pool_mode,
            op=fields.PEOp.SUM_SQUARE if square else op or fields.PEOp.ADD,
            clamp_enable=int(clamp is not None),
            abs_enable=int(absolute),
            pre_scale=fp16(pre_scale, "pre_scale"),
            scale=fp16(scale, "scale"),
            bias=fp16(bias, "bias"),
            clamp_low=fp16(low, "clamp_low"),
            clamp_high=fp16(high, "clamp_high"),
            nl_mode=post,
            reduction_epsilon=fp16(epsilon, "epsilon"),
            **({} if final_scale == 1.0 else {"final_scale": fp32(final_scale, "final_scale")}),
        ),
    )

def compute_ne(
    op: fields.NEOp,
    output: TensorDesc,
    *,
    nonlinear: fields.NENonlinear = fields.NENonlinear.NONE,
    kernel_mode: int = 0,
    post_scale: float = 1.0,
    kernel_format: fields.KernelFormat | None = None,
    source_relu: bool = False,
    width_code: int | None = None,
    active_nodes: int = 4,
    declared: TensorDesc | None = None,
    transpose: bool = False,
    unicast_channels: int = 1,
    ocg_size: int | None = 0,
) -> dict[int, int]:
    """Program one neural engine pass over an already staged feature map.

    ``kernel_format`` stays unset for a descriptor without a coefficient stream,
    which is what the reference containers do. ``declared`` is the geometry
    before the output transpose, including the row that selects the width code.
    A transposing pass sets every shift slice to the width code; a pass that keeps
    its axes sets only the maximum slice, as the reference identity bypasses do.
    """
    output.validate_feature()
    shown = output if declared is None else declared
    shown.validate_feature()
    if shown.channels < NE_CHANNEL_GROUP:
        raise ValueError(
            f"neural engine pass over {shown.channels} channels is not decoded yet"
        )
    dense_row = shown.width * FP16_BYTES
    ratio = NE_WIDTH_UNIT // dense_row
    if NE_WIDTH_UNIT % dense_row or ratio < 1 or ratio & (ratio - 1):
        raise ValueError(f"neural width code for dense row {dense_row} bytes is not decoded yet")
    expected = ratio.bit_length() - 1
    if width_code is None:
        width_code = expected
    elif type(width_code) is not int or not 0 <= width_code <= 4:
        raise ValueError(f"width_code {width_code!r} must be within [0, 4]")
    elif width_code != expected:
        raise ValueError(f"width_code {width_code} contradicts dense row {dense_row}; expected {expected}")
    return splice(
        COMMON.pack(
            common_in_fmt=COMMON_FORMAT_F16,
            common_src2_in_fmt=COMMON_FORMAT_F16,
            common_out_fmt=COMMON_FORMAT_F16,
            win=shown.width,
            hin=shown.height,
            wout=shown.width,
            hout=shown.height,
            cout=shown.channels,
            **({} if ocg_size is None else {"ne_ocg_size": ocg_size}),
            num_groups=1,
            unicast_en=1,
            unicast_cin=unicast_channels,
            tile_height=shown.height,
            source_routing=1,
            task_type=fields.TaskType.NE,
            shift_maximum=width_code,
            **({"shift_minimum": width_code, "shift_preferred": width_code} if transpose else {}),
            active_nodes=active_nodes,
            output_transpose=1 if transpose else 0,
            fill_lower_nodes_first=1 if transpose and unicast_channels > 1 else 0,
            node_id=1,
        ),
        L2.pack(pe_src1_re_lu=int(source_relu)),
        NE.pack(
            op=op,
            kernel_mode=kernel_mode,
            ne_binary_point=NE_BINARY_POINT,
            nonlinear_mode=nonlinear,
            arg_output_select=NE_OUTPUT_SELECT,
            post_scale=fp16(post_scale, "post_scale"),
            **({} if kernel_format is None else {"kernel_format": kernel_format}),
        ),
    )


__all__ = [
    "NE_LUT_BYTES",
    "activation",
    "align_up",
    "coefficient_dma",
    "compute_ne",
    "compute_pe",
    "convolution",
    "end_of_network",
    "fp16",
    "fp32",
    "load",
    "load_chained",
    "load_second_chained",
    "multiply",
    "require_row_width",
    "splice",
    "store",
]
