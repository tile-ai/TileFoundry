"""Codegen for ``T.ane.bypass``: one neural engine pass-through, optionally permuting.

A permutation is the channel-width transpose of the pass, written with the pitches of
its result axes: ``(2, 1, 0)`` and ``(1, 2, 0)`` differ only in those pitches.
"""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, row_rules, window_rules
from tilefoundry_apple.ane.isa.serialize import TEXT_CONST_RELOCATION

NONLINEAR = MappingProxyType(
    {
        tir.Nonlinear.NONE: isa.NENonlinear.NONE,
        tir.Nonlinear.RELU: isa.NENonlinear.RELU,
    }
)
IDENTITY = (0, 1, 2)
SWAP_CHANNEL_WIDTH = (2, 1, 0)
HEIGHT_OUTER = (1, 2, 0)
IDENTITY_CHANNELS = 32


@codegen.register(target.Target, codegen.Role.EMIT, tir.Bypass)
def emit(call: expr.Call, ctx: context.Context) -> None:
    op = call.target
    if op.row_stage is not None:
        emit_row(call, ctx)
        return
    if op.padding_stage is not None:
        emit_padding(call, ctx)
        return
    if op.patch is not None:
        raise ValueError(f"T.ane.bypass: patch={op.patch!r} is not decoded yet")
    if op.nonlinear not in NONLINEAR:
        raise ValueError(f"T.ane.bypass: nonlinear={op.nonlinear.name} is not decoded yet")
    source, destination = call.args
    perm = tuple(op.perm)
    if sorted(perm) != list(IDENTITY):
        raise ValueError(f"T.ane.bypass: perm {perm} must be a permutation of {IDENTITY}")
    if perm not in (IDENTITY, SWAP_CHANNEL_WIDTH, HEIGHT_OUTER):
        raise ValueError(f"T.ane.bypass: perm {perm} is not decoded yet")
    permuted = perm != IDENTITY
    src = context.tensor_desc_of(source.type, "src")
    dst = context.tensor_desc_of(destination.type, "dst", strided=permuted)
    extent = (dst.channels, dst.height, dst.width)
    expected = tuple(src.shape[1 + axis] for axis in perm)
    if extent != expected:
        raise ValueError("T.ane.bypass: dst shape must equal src shape")
    declared = src if permuted else None
    if not permuted and src.channels > IDENTITY_CHANNELS:
        raise ValueError(f"T.ane.bypass: identity over {src.channels} channels is not decoded yet")
    unicast = isa.rules.unicast_channels(src.channels) if permuted else 1
    ocg_size = unicast.bit_length() - 1
    if op.ocg_size is not None and (type(op.ocg_size) is not int or op.ocg_size != ocg_size):
        raise ValueError(f"T.ane.bypass: ocg_size {op.ocg_size!r} contradicts channels; expected {ocg_size}")
    if type(op.omit_ocg) is not bool:
        raise ValueError("T.ane.bypass: omit_ocg must be a boolean")
    reset = isa.rules.read(isa.RESET_IMAGE, isa.Common.ne_ocg_size)
    if op.omit_ocg and (op.ocg_size is not None or ocg_size != reset):
        raise ValueError("T.ane.bypass: omit_ocg for this channel grouping is not decoded yet")
    if op.unicast_channels is not None:
        if type(op.unicast_channels) is not int or not 1 <= op.unicast_channels <= 65535:
            raise ValueError("T.ane.bypass: unicast_channels must be within [1, 65535]")
        if op.unicast_channels != unicast:
            raise ValueError(f"T.ane.bypass: unicast_channels {op.unicast_channels} is not decoded yet")
    compute = intrinsic.compute_ne(
        isa.NEOp.BYPASS,
        dst,
        nonlinear=NONLINEAR[op.nonlinear],
        kernel_mode=1,
        width_code=op.width_code,
        declared=declared,
        transpose=permuted,
        unicast_channels=unicast,
        ocg_size=None if op.omit_ocg else ocg_size,
    )
    base, producer = ctx.source(source)
    result_base, stored = ctx.result(destination)
    ctx.emit(
        intrinsic.load_chained(src, isa.Engine.NEURAL, producer=producer, address=base),
        compute,
        intrinsic.store(
            context.written(dst, stored), result_base=result_base, address=ctx.address_of(stored),
            fresh=ctx.fresh, declared=declared, producer=producer, to_dram=stored is not None,
            swap_pitches=perm == HEIGHT_OUTER,
        ),
    )


def emit_row(call, ctx):
    source, destination = call.args
    stage = call.target.row_stage
    row = row_rules.row_desc()
    channels, width = row.channels, row.width
    transposed = (1, width, 1, channels)
    shape = (tuple(source.type.shape), tuple(destination.type.shape))
    if stage not in (0, 1) or shape != ((row.shape, transposed) if stage == 0 else (transposed, row.shape)):
        raise ValueError("whole-row transpose requires its verified input and output geometry")
    if stage == 0:
        ctx.row_task(0)
        if ctx.row_surface(source, context.SOURCE) or ctx.row_surface(
            destination, context.RESULT, plane=0, write=True
        ):
            raise ValueError("whole-row input transpose needs complete source and scratch surfaces")
        ctx.emit(dict(row_input(row)))
        return
    producer, = ctx.writers(source)
    if not isinstance(producer.target, tir.Binary) or producer.target.row_stage != 0:
        raise ValueError("whole-row result transpose must consume the normalization")
    groups = row_rules.ROW.reduction_groups
    index = ctx.row_task(2 * groups + 2)
    base = ctx.row_surface(destination, context.RESULT, plane=1, write=True)
    statistics = row_rules.norm_statistics()
    row_pitch = width * 256
    words = intrinsic.transpose_bypass(channels, width, 0)
    words.merge(intrinsic.dma_result(width * 16, tag=index, interleave=8, address=base, hint=15))
    words.update({0x0504: 0x103, 0x0508: statistics, 0x050C: 256,
                   **dict.fromkeys((0x0510, 0x0514, 0x0518), row_pitch), 0x0530: 0x84A,
                   0x0534: statistics + 2 * row_pitch})
    ctx.emit(dict(words))


def row_input(row):
    channels, width = row.channels, row.width
    pitch = (width * 2 + 63) // 64 * 64
    lanes = 8
    words = intrinsic.transpose_bypass(width, channels, 2)
    words.merge(intrinsic.dma_source(pitch))
    words.merge(intrinsic.dma_result(channels * 2 * lanes, interleave=lanes, hint=15))
    words.update({0x0504: 0x00500172, 0x0530: 0x0050007A | (lanes << 8), 0x050C: 256, 0x0534: channels * 256,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), channels * 256)})
    return words


def emit_padding(call, ctx):
    source, destination = call.args
    profile = ctx.packed_spatial
    stage = call.target.padding_stage
    index = len(ctx.passes)
    if profile is None or not profile.zero_tail or stage not in (0, 1, 2):
        raise ValueError("padding transpose requires a verified packed tail")
    window = profile.windows[-1]
    channels, width = window.middle.channels, window.group.width
    count = channels // window.group.channels
    if index != 1 + 2 * count + stage:
        raise ValueError("padding transpose must immediately follow the packed channel ADDs")
    zeros = profile.zero_tail
    padded = width + zeros
    width_in, channels_in = ((width, channels), (zeros, channels), (channels, padded))[stage]
    src = isa.TensorDesc.from_shape("f16", tuple(source.type.shape))
    dst = context.tensor_desc_of(destination.type, "dst")
    _, output = ctx.result(destination)
    if ((src.shape, dst.shape) != ((1, channels_in, 1, width_in), (1, width_in, 1, channels_in))
            or (output is not None) != (stage == 2)):
        raise ValueError("padding transpose operands disagree with the verified tail")
    chunk, plane = window.group.l2_extent, window.middle.l2_extent
    target = plane + count * chunk
    pitch = channels * src.element_bytes + intrinsic.L2_UNIT
    zero_pitch = isa.arith.align_up(zeros * src.element_bytes, intrinsic.L2_UNIT)
    capacity = isa.dma.L2_CAPACITY
    zero_base = (target + padded * pitch) % capacity
    l2, unit = intrinsic.L2, intrinsic.l2_units
    words = intrinsic.transpose_bypass(width_in, channels_in, stage)
    if stage == 0:
        words.merge(l2.pack(l2_src_alias_planar_rslt=1, l2_src_interleave=1,
                            l2_src_base_address=unit(plane), l2_src_channel_stride=unit(window.group.l2_channel),
                            l2_result_dma_fmt=isa.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                            l2_result_address=unit(target), l2_result_channel_stride=unit(pitch)))
    elif stage == 1:
        constant = ctx.window(source)
        zeros_size = channels * zeros * src.element_bytes
        data = ctx.constant_bytes(constant, zeros_size)
        if len(data) != zeros_size or any(data):
            raise ValueError("packed tail transpose needs a zero constant")
        row = unit(zero_pitch * channels)
        words.merge(l2.pack(l2_src_type=isa.L2Access.DMA_READ, l2_src_dma_format=isa.TensorFormatMode.COMPRESSED,
                            l2_src_interleave=8, l2_src_base_address=unit(zero_base),
                            l2_src_channel_stride=unit(zero_pitch), l2_src_row_stride=row,
                            l2_src_depth_stride=row, l2_src_group_stride=row,
                            l2_result_dma_fmt=isa.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                            l2_result_address=unit((target + width * pitch) % capacity),
                            l2_result_channel_stride=unit(pitch)))
        words.merge(intrinsic.dma_source(zeros * src.element_bytes * 8, tag=index, interleave=8,
                                         address=len(ctx.text_constants)))
        ctx.text_constants.extend(data)
        ctx.section_slot(context.SOURCE, TEXT_CONST_RELOCATION)
    else:
        start = (profile.output.width - padded) * src.element_bytes
        if ctx.address_of(output) != start or ctx.binding_desc(ctx.transfers[index][context.RESULT]) != profile.output:
            raise ValueError("packed tail output is outside its verified interval")
        words.merge(l2.pack(l2_src_alias_conv_rslt=1, l2_src_interleave=1,
                            l2_src_base_address=unit(target), l2_src_channel_stride=unit(pitch),
                            l2_result_type=isa.L2Access.DMA_READ, l2_result_buffer_mode=1,
                            l2_result_dma_fmt=isa.TensorFormatMode.COMPRESSED, l2_result_interleave=1,
                            l2_result_address=unit(zero_base)))
        words.merge(intrinsic.dma_result(profile.output.channel, tag=index, interleave=1, address=start))
    command, dependency = window_rules.PADDING_HEADERS[stage]
    ctx.task_headers[index] = {0x04: command, 0x10: 0, 0x18: dependency}
    ctx.emit(words)


__all__: list[str] = []
