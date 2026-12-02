"""Codegen for ``T.ane.binary``: one planar engine pass over two operands.

``OPS`` gives each binary kind its planar engine op and its second-source select.
A resident one-channel rhs applies to every channel. The W320 position chain reads
its right operand from the image's constant section.
"""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context
from tilefoundry_apple.ane.codegen.hwx.constants import interleave
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, row_rules, window_rules

OPS = MappingProxyType(
    {
        expr.BinaryKind.ADD: (isa.PEOp.ADD, 2),
        expr.BinaryKind.SUB: (isa.PEOp.ADD, 3),
        expr.BinaryKind.MUL: (isa.PEOp.MUL, 2),
        expr.BinaryKind.MIN: (isa.PEOp.MIN, 2),
        expr.BinaryKind.MAX: (isa.PEOp.MAX, 2),
    }
)


@codegen.register(target.Target, codegen.Role.EMIT, tir.Binary)
def emit(call: expr.Call, ctx: context.Context) -> None:
    op = call.target
    if op.width_code is not None:
        raise ValueError(f"T.ane.binary: width_code={op.width_code!r} is not decoded yet")
    if op.ocg_size is not None:
        raise ValueError(f"T.ane.binary: ocg_size={op.ocg_size!r} is not decoded yet")
    if op.omit_ocg is not False:
        raise ValueError(f"T.ane.binary: omit_ocg={op.omit_ocg!r} is not decoded yet")
    if op.row_stage is not None:
        emit_row(call, ctx)
        return
    lhs, rhs, destination = call.args
    dst = context.tensor_desc_of(destination.type, "dst")
    if op.window is not None:
        emit_packed(call, ctx, dst)
        return
    if op.interleave is not None:
        emit_position(call, ctx, dst)
        return
    left = context.tensor_desc_of(lhs.type, "lhs")
    right = context.tensor_desc_of(rhs.type, "rhs")
    extent = (dst.channels, dst.height, dst.width)
    if (left.channels, left.height, left.width) != extent:
        raise ValueError("T.ane.binary: lhs shape must equal dst shape")
    broadcast = (right.channels, right.height, right.width) == (1, *extent[1:]) != extent
    if (right.channels, right.height, right.width) != extent and not broadcast:
        raise ValueError("T.ane.binary: rhs shape must equal dst shape or have one channel")
    if op.kind not in OPS:
        raise ValueError(f"T.ane.binary: {op.kind} has no planar engine encoding")
    engine_op, second_source = OPS[op.kind]
    base, producer = ctx.source(lhs)
    second, other = ctx.source(rhs)
    result_base, stored = ctx.result(destination)
    ctx.emit(
        intrinsic.load_chained(left, producer=producer, second=other, address=base),
        intrinsic.load_second_chained(right, address=second, broadcast=broadcast),
        intrinsic.compute_pe(
            isa.TaskType.PE_EW_BINARY,
            dst,
            op=engine_op,
            second_source=second_source,
            patch=context.raster_patch(dst, op.patch),
            broadcast=broadcast,
        ),
        intrinsic.store(
            context.written(dst, stored), result_base=result_base, address=ctx.address_of(stored),
            fresh=ctx.fresh, producer=producer, second=other, to_dram=stored is not None,
        ),
    )


def emit_position(call: expr.Call, ctx: context.Context, dst: isa.TensorDesc) -> None:
    """Bind the constant in reverse channel order and emit its verified PE transfer."""
    lhs, rhs, destination = call.args
    count = ctx.position_windows
    spatial = ctx.position_window
    if spatial is None or call.target.kind is not expr.BinaryKind.ADD or call.target.patch is not None:
        raise ValueError("GMEM rhs needs a verified position ADD without a patch override")
    constant = ctx.window(rhs)
    _, output = ctx.result(destination)
    index = len(ctx.passes)
    width = spatial.group.width
    shape = (1, count * spatial.group.channels, 1, width)
    if (tuple(constant.constant.type.shape) != shape or dst.shape != spatial.group.shape
            or context.tensor_desc_of(lhs.type, "lhs").shape != spatial.group.shape
            or constant.shape != spatial.group.shape
            or not tir.layout.strided(rhs.type, (spatial.group.channels * width, width, width, 1))
            or output is None or tuple(ctx.symbols.get(output, output).type.shape) != shape
            or constant.offset != (count - index // 2) * spatial.position_bytes):
        raise ValueError("position ADD needs a contiguous constant and matching output channel window")
    ctx.text_constants.extend(interleave(ctx.constant_bytes(constant, spatial.position_bytes), spatial.group, call.target.interleave))
    ctx.emit(intrinsic.add_interleaved(spatial.group, spatial.middle.l2_extent, index, count))


def emit_row(call, ctx):
    lhs, rhs, destination, *center = call.args
    stage = call.target.row_stage
    row = row_rules.row_desc()
    channels, width = row.channels, row.width
    groups = width // row_rules.ROW.reduction_tokens
    if stage not in (0, 1, 2) or tuple(lhs.type.shape) != (
        (1, width, 1, channels) if stage == 0 else row.shape
    ) or lhs.type.shape != destination.type.shape or bool(center) != (stage == 0):
        raise ValueError("whole-row arithmetic needs the verified row geometry")
    if stage == 0:
        index = ctx.row_task(2 * groups + 1, 0x39, engine=0)
        if ctx.row_surface(lhs, context.SOURCE, plane=0):
            raise ValueError("normalization must read the complete transposed row")
        pitch, statistics = width * 256, row_rules.norm_statistics()
        words = intrinsic.planar_geometry(channels, width)
        words.merge(intrinsic.COMMON.pack(task_type=isa.TaskType.PE_GOC, patch_width=7,
                                         pe_src2_transpose=1, source_routing=1))
        words.merge(intrinsic.dma_source(channels * 16, tag=index, interleave=8, hint=0x41, cache=0x4E, phase=15))
        words.update({0x0504: 0x400842, 0x0508: statistics + pitch, 0x050C: 256,
                      **dict.fromkeys((0x0510, 0x0514, 0x0518), pitch), 0x0524: statistics // 2,
                      0x0530: 0x103, 0x0534: statistics, 0x0538: 256,
                      **dict.fromkeys((0x053C, 0x0540, 0x0544), pitch), 0x0900: 0xC0000})
    else:
        final = stage == 2
        index = ctx.row_task(2 * groups + 2 + 2 * stage, 0x73, drams=1)
        source = ctx.row_surface(lhs, context.SOURCE, plane=stage)
        result = ctx.row_surface(destination, context.RESULT, plane=0 if final else 2, write=True)
        vector, plane = channels * 16, channels * 1024
        words = intrinsic.planar_geometry(width, channels)
        words.merge(intrinsic.COMMON.pack(task_type=isa.TaskType.PE_EW_BINARY, patch_width=9, source_routing=1))
        words[0x0034] = 0x10
        words.merge(intrinsic.PE.pack(op=OPS[call.target.kind][0], second_source=2))
        words.merge(intrinsic.dma_source(width * 16, tag=index, interleave=8, hint=0x41, cache=0x4E,
                                         address=source, phase=1))
        words.merge(intrinsic.dma_result(width * 16, tag=index, interleave=8, address=result,
                                         hint=15, control=0x44000000 if final else 0))
        words.update({0x0504: 0x872, 0x0508: vector, 0x050C: 1024,
                      **dict.fromkeys((0x0510, 0x0514, 0x0518), plane),
                      0x0520: 16, 0x0530: 0x84A, 0x0534: vector + plane})
    ctx.emit(dict(words))


def emit_packed(call, ctx, dst):
    lhs, rhs, destination = call.args
    index = len(ctx.passes)
    profile, window, count, ordinal, padded = ctx.packed_position(call.target.window)
    _, _, i, group = call.target.window
    producer, = ctx.producers[ctx.symbols.get(lhs, lhs)]
    constant = ctx.window(rhs)
    _, output = ctx.result(destination)
    prefix = sum(item.group.width for item in profile.windows[:i])
    offset = (count - group - 1) * window.group.channels * profile.output.channel + prefix * dst.element_bytes
    if (group < 0 or not isinstance(producer.target, tir.Conv) or producer.target.window != call.target.window
            or tuple(constant.constant.type.shape) != (1, count * window.group.channels, 1, window.group.width)
            or not tir.layout.strided(rhs.type, (dst.channels * dst.width, dst.width, dst.width, 1))
            or call.target.interleave != window_rules.INTERLEAVE
            or call.target.kind is not expr.BinaryKind.ADD or call.target.patch is not None
            or context.tensor_desc_of(lhs.type, "lhs").shape != window.group.shape or dst.shape != window.group.shape
            or constant.shape != window.group.shape or constant.offset != (count - group - 1) * window.position_bytes
            or (padded and output is not None)
            or (not padded and (output is None or ctx.address_of(output) != offset
                                or ctx.binding_desc(ctx.transfers[index][context.RESULT]) != profile.output))):
        raise ValueError("packed position ADD operands disagree with the verified window")
    local = 2 * group + 2
    words = intrinsic.add_interleaved(window.group, window.middle.l2_extent, local, count)
    src, dma, l2 = isa.TileDMASrc, isa.TileDMADst, isa.L2
    words.put(src.tile_dma_src2_user_tag, index)
    words.put(src.tile_dma_src2_base_addr_lo, len(ctx.text_constants))
    words.put(dma.tile_dma_dst_user_tag, index)
    words.put(dma.tile_dma_dst_channel_stride, intrinsic.dram_units(profile.output.channel))
    words.put(dma.tile_dma_dst_base_addr_lo, offset)
    final_group = group + 1 == count
    if final_group and i:
        del words[isa.KernelDMA.kernel_dma_armed.addr]
    if ordinal % 3 == 1:
        previous = profile.windows[i + 1]
        conv, src2, result = window_rules.packed_bases(window, group, count, isa.dma.L2_CAPACITY)
        words.put(isa.Common.patch_width, 9)
        words.put(l2.l2_src_dependent, 0)
        words.put(l2.l2_src_alias_conv_src, final_group or (group == 0 and profile.zero_tail and previous.right))
        words.put(l2.l2_src_alias_conv_rslt, 1)
        words.put(l2.l2_src_alias_planar_rslt, final_group or group % 4 in (1, 2) or group == 0 and not previous.right)
        words.put(l2.l2_src_base_address, intrinsic.l2_units(conv))
        words.put(l2.l2_src2_base_address, intrinsic.l2_units(src2))
        words.put(l2.l2_src2_channel_stride, intrinsic.l2_units(window.group.l2_channel))
        for field in (l2.l2_src2_row_stride, l2.l2_src2_depth_stride, l2.l2_src2_group_stride):
            words.put(field, intrinsic.l2_units(window.group.l2_extent))
        words.put(l2.l2_result_address, intrinsic.l2_units(result))
    if padded:
        slot = window.group.l2_extent
        staged = window.middle.l2_extent + count * slot
        words.put(l2.l2_src_base_address, intrinsic.l2_units(staged))
        words.put(l2.l2_src2_base_address, intrinsic.l2_units(staged + slot + 64))
        words.put(l2.l2_result_address, intrinsic.l2_units(window.middle.l2_extent + (count - group - 1) * slot))
        words.put(l2.l2_result_channel_stride, intrinsic.l2_units(window.group.l2_channel))
        del words[l2.l2_result_type.addr]
        for register in tuple(words):
            if dma.base <= register < dma.end:
                del words[register]
    ctx.text_constants.extend(interleave(ctx.constant_bytes(constant, window.position_bytes),
                                         window.group, call.target.interleave))
    ctx.text_sources[index] = src.tile_dma_src2_base_addr_lo.addr
    ctx.interleaved_sources.add(index)
    ctx.emit(words)


__all__: list[str] = []
