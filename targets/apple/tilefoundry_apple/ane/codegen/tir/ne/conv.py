"""Codegen for ``T.ane.conv``: one neural engine convolution over a coefficient stream."""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, hwx
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, row_rules, window_rules

DEPTHWISE_CHANNELS = 32
DEPTHWISE_KERNEL = (3, 3)
NONLINEAR = MappingProxyType(
    {
        tir.Nonlinear.NONE: isa.NENonlinear.NONE,
        tir.Nonlinear.RELU: isa.NENonlinear.RELU,
        tir.Nonlinear.SIGMOID: isa.NENonlinear.LUT,
        tir.Nonlinear.SILU: isa.NENonlinear.LUT,
        tir.Nonlinear.GELU: isa.NENonlinear.LUT,
        tir.Nonlinear.TANH: isa.NENonlinear.LUT,
    }
)


@codegen.register(target.Target, codegen.Role.EMIT, tir.Conv)
def emit(call: expr.Call, ctx: context.Context) -> None:
    op = call.target
    if op.patch is not None:
        raise ValueError(f"T.ane.conv: patch={op.patch!r} is not decoded yet")
    if op.width_code is not None:
        raise ValueError(f"T.ane.conv: width_code={op.width_code!r} is not decoded yet")
    if op.omit_ocg is not False:
        raise ValueError(f"T.ane.conv: omit_ocg={op.omit_ocg!r} is not decoded yet")
    source, weight, destination, *held = call.args
    src = context.tensor_desc_of(source.type, "src", strided=op.source_dma)
    dst = context.tensor_desc_of(destination.type, "dst", strided=op.source_dma)
    if tuple(op.dilation) != (1, 1):
        raise ValueError("T.ane.conv: dilated convolution encoding is not decoded yet")
    if op.row_stage is not None:
        emit_projection(call, ctx, src, dst)
        return
    if op.window is not None:
        emit_packed(call, ctx, src, dst)
        return
    window = ctx.position_window
    if op.padding_right is not None and window not in (window_rules.FIRST, window_rules.TAIL):
        raise ValueError("T.ane.conv: asymmetric right padding needs a verified edge position chain")
    depthwise = op.groups > 1
    ocg_size = 0 if depthwise else isa.rules.convolution_groups(dst.channels)
    if op.ocg_size is not None and (type(op.ocg_size) is not int or op.ocg_size != ocg_size):
        raise ValueError(
            f"T.ane.conv: ocg_size {op.ocg_size!r} contradicts channels; expected {ocg_size}"
        )
    if depthwise and (
        op.groups != src.channels
        or src.channels != dst.channels
        or src.channels != DEPTHWISE_CHANNELS
        or tuple(weight.type.shape[2:]) != DEPTHWISE_KERNEL
    ):
        raise ValueError(
            f"T.ane.conv: grouped convolution other than a depthwise {DEPTHWISE_KERNEL} kernel "
            f"over {DEPTHWISE_CHANNELS} channels is not decoded yet"
        )
    sparse = op.stride != (1, 1)
    layout = ctx.coefficient_use(
        weight, tir.ne.nonlinear.TABLES.get(op.nonlinear, b""), held[0] if held else None, depthwise,
        sparse_height=op.stride[0] if sparse else 0,
    )
    isa.dma.check_coefficient_lanes(
        layout.lanes, min(src.channels, len(isa.KernelDMA.kernel_dma_src_coeff_dma_en))
    )
    index = len(ctx.passes)
    if sparse:
        transfer = ctx.transfers[index]
        if window is not None:
            if transfer or src.shape != window.middle.shape or dst.shape != window.group.shape:
                raise ValueError("position ADD needs a verified sparse convolution left in L2")
            ctx.emit(intrinsic.sparse_chain_last(
                src, dst, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
                stride=op.stride, padding=op.padding, index=index, to_dram=False,
            ))
        elif op.source_dma:
            ctx.emit(intrinsic.convolution(
                src, dst,
                index=index, ocg_size=ocg_size, stride=op.stride, padding=op.padding, kernel_width=layout.shape[3],
                sparse_lanes=layout.sparse_lanes, palette_bits=layout.palette_bits, bias=layout.bias,
                nonlinear=NONLINEAR[op.nonlinear], source_dma=True,
            ))
        elif ctx.chained_sparse:
            if not layout.bias or layout.palette_bits != 6 or op.nonlinear != tir.Nonlinear.GELU:
                raise ValueError("sparse continuation requires p6 with bias and GELU")
            output = ctx.binding_desc(transfer[context.RESULT])
            stored = ctx.stores[destination]
            written = context.written(dst, stored)
            address = ctx.address_of(stored)
            remaining = len(ctx.transfers) - index - 1
            window_bytes = written.channels * output.channel
            if (output.shape[2:] != written.shape[2:] or output.channel != written.channel
                    or output.channels != (len(ctx.transfers) - 1) * written.channels
                    or address != remaining * window_bytes):
                raise ValueError("sparse continuation needs complete output channel coverage in reverse order")
            ctx.emit(intrinsic.sparse_chain_last(
                src, written, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
                stride=op.stride, padding=op.padding, index=index, address=address, armed=not remaining,
            ))
        else:
            raise ValueError("sparse convolution needs a verified direct or L2 continuation form")
        return
    if op.source_dma:
        if index or tuple(ctx.transfers[index]) != (context.SOURCE,):
            raise ValueError("sparse producer needs the initial source DMA and an L2 result")
        source_binding = ctx.binding_desc(ctx.transfers[index][context.SOURCE])
        profile = window if window is not None else window_rules.INTERIOR
        wide = (source_binding.shape, dst.shape) == (profile.source, profile.middle.shape)
        short = window is None and source_binding.shape[1:] == isa.dma.SHORT_SPARSE_ROW and dst.shape == source_binding.shape
        if (not (wide or short) or layout.shape[2:] != (1, 3) or depthwise
                or op.padding != (0, profile.left if wide else 1)
                or layout.palette_bits != 6 or not layout.bias or op.nonlinear != tir.Nonlinear.GELU):
            raise ValueError("sparse continuation requires a verified p6 1×3 producer with bias and GELU")
        if window is not None:
            expected_right = None if window is window_rules.INTERIOR else window.right
            if op.padding_right != expected_right:
                raise ValueError("position producer padding disagrees with its verified geometry")
        ctx.emit(intrinsic.sparse_chain_first(source_binding, dst, coeff_stride=layout.stride))
        return
    base, producer = ctx.source(source)
    result_base, stored = ctx.result(destination)
    ctx.emit(
        intrinsic.load_chained(src, isa.Engine.NEURAL, producer=producer, address=base),
        intrinsic.convolution(
            src,
            context.written(dst, stored),
            index=index,
            coeff_base=layout.base,
            ocg_size=ocg_size,
            read_config=False,
            coeff_stride=layout.stride,
            kernel_width=layout.shape[3],
            kernel_height=layout.shape[2],
            stride=op.stride,
            padding=op.padding,
            result_base=result_base,
            nonlinear=NONLINEAR[op.nonlinear],
            bias=layout.bias,
            depthwise=depthwise,
            palette_bits=layout.palette_bits,
            armed=(stored is not None and len(ctx.passes) + 1 == len(ctx.transfers)
                   if layout.streamed else None),
            l2_barrier=layout.streamed and src.channels > dst.channels and producer == isa.Engine.NEURAL,
            streamed=layout.streamed,
            to_dram=stored is not None,
            address=ctx.address_of(stored),
        ),
    )


def emit_packed(call, ctx, src, dst):
    op = call.target
    source, weight, _, *held = call.args
    profile, window, count, ordinal, padded = ctx.packed_position(op.window)
    _, _, i, group = op.window
    index = len(ctx.passes)
    l2 = isa.L2
    if (op.groups != 1 or op.nonlinear != tir.Nonlinear.GELU or len(held) != 1
            or weight.type.dtype != expr.DType.f16p6 or op.padding != (0, window.left)):
        raise ValueError("packed position requires its p6 1×3 convolution with bias and GELU")
    start = 0 if group < 0 else (count - group - 1) * dst.channels
    window_offset = start * src.channels * 3 * src.element_bytes
    if ctx.window(weight).offset != window_offset or ctx.window(held[0]).offset != start * src.element_bytes:
        raise ValueError("packed coefficient operands disagree with the scheduled channel group")
    layout = ctx.coefficient_use(weight, tir.ne.nonlinear.TABLES[op.nonlinear], held[0],
                                 sparse_height=2 if group >= 0 else 0)
    if group < 0:
        if (not op.source_dma or op.stride != (1, 1)
                or (op.padding_right or 0) != window.right or dst.shape != window.middle.shape
                or src.shape != window.source or layout.shape != (dst.channels, src.channels, 1, 3)
                or ctx.binding_desc(ctx.transfers[index][context.SOURCE]) != profile.input
                or ctx.address_of(source) != i * src.channels * profile.input.channel):
            raise ValueError("packed source view disagrees with the verified input window")
        source_desc = isa.TensorDesc.from_shape("f16", window.source)
        words = intrinsic.sparse_chain_first(source_desc, dst, coeff_stride=layout.stride, profile=window)
        dma = isa.TileDMASrc
        words.put(dma.tile_dma_src_user_tag, index)
        words.put(dma.tile_dma_src_base_addr_lo, ctx.address_of(source))
        words.put(dma.tile_dma_src_channel_stride, intrinsic.dram_units(profile.input.channel))
        if ordinal:
            previous = profile.windows[i + 1]
            for field in (l2.l2_src_alias_conv_src, l2.l2_src_alias_conv_rslt, l2.l2_src_alias_planar_rslt,
                          l2.l2_result_alias_src, l2.l2_result_alias_rslt, l2.l2_result_alias_planar_src):
                words.put(field, 0)
            words.put(l2.l2_src_alias_planar_src, not previous.right)
            words.put(l2.l2_result_alias_planar_rslt, ordinal % 3 == 2 or (not profile.zero_tail and previous.right))
    else:
        producer, = ctx.producers[ctx.symbols.get(source, source)]
        if (not isinstance(producer.target, tir.Conv) or producer.target.window != (*op.window[:3], -1)
                or op.source_dma or op.stride != (2, 2) or op.padding_right is not None
                or src.shape != window.middle.shape or dst.shape != window.group.shape
                or layout.shape != (dst.channels, src.channels, 1, 3)):
            raise ValueError("packed continuation disagrees with the verified sparse window")
        words = intrinsic.sparse_chain_last(
            src, dst, coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
            stride=op.stride, padding=op.padding, index=2 * group + 1, to_dram=False,
        )
        if ordinal % 3 == 1:
            conv_base, _, _ = window_rules.packed_bases(window, group, count, isa.dma.L2_CAPACITY)
            words.put(isa.Common.l2_barrier, 0)
            words.put(l2.l2_result_alias_planar_src, bool(group) or profile.windows[i + 1].left)
            words.put(l2.l2_result_address, intrinsic.l2_units(conv_base))
        if padded:
            words.put(l2.l2_result_address, intrinsic.l2_units(window.middle.l2_extent + count * window.group.l2_extent))
            if not group:
                words.put(l2.l2_src_alias_conv_rslt, 0)
                words.put(l2.l2_src_dependent, 1)
    intrinsic.retag_coefficients(words, index)
    ctx.emit(words)


def emit_projection(call, ctx, source, output):
    op = call.target
    lhs, weight, destination, *held = call.args
    row = row_rules.row_desc()
    profile = row_rules.ROW
    spans = profile.projection_windows
    stage = op.row_stage
    if (type(stage) is not int or not 0 <= stage < 3 * len(spans) or op.window is not None
            or not op.source_dma or op.stride != (1, 1) or op.padding != (0, 0) or op.padding_right is not None
            or op.nonlinear != tir.Nonlinear.NONE or op.groups != 1 or weight.type.dtype != expr.DType.f16p6):
        raise ValueError("whole-row projection requires its verified pointwise p6 form")
    count = spans[stage % len(spans)]
    start = row.channels - count if stage % len(spans) == 0 else 0
    if (source.shape != row.shape or output.shape != (1, count, 1, row.width)
            or tuple(weight.type.shape) != (count, row.channels, 1, 1)
            or bool(held) != (stage < 2 * len(spans))
            or ctx.window(weight).offset != start * row.channels * row.element_bytes
            or held and ctx.window(held[0]).offset != start * row.element_bytes):
        raise ValueError("whole-row projection operands disagree with the scheduled window")
    last = stage + 1 == 3 * len(spans)
    index = ctx.row_task(profile.descriptors - 3 * len(spans) + stage, 0x49 if start else 0xEA,
                         engine=0x50001, log=0x22 if last else 0, debug=0xFFF868 if last else 0xFFF800)
    address = ctx.row_surface(destination, context.RESULT)
    if ctx.row_surface(lhs, context.SOURCE, plane=0) or address != start * output.channel:
        raise ValueError("whole-row projection DMA is outside the verified window")
    layout = ctx.coefficient_use(weight, bias=held[0] if held else None, whole_row=True)
    channels, width = row.channels, row.width
    words = intrinsic.convolution(row, output, index=index, ocg_size=4, coeff_stride=layout.stride,
                          coeff_base=layout.base, palette_bits=6, bias=layout.bias, armed=last,
                          streamed=True, result_base=channels * 256, address=address, read_config=False)
    del words[isa.Common.dout.addr], words[isa.Common.kw.addr]
    words.put(isa.Common.win, width)
    words.put(isa.Common.hin, 1)
    words.put(isa.L2.l2_src_channel_stride, intrinsic.l2_units(256))
    words.merge(intrinsic.dma_source(width * 16, tag=index, interleave=8, hint=0x41 if last else 0xE1,
                           cache=0x4E if last else 0xEE, phase=stage))
    words.merge(intrinsic.dma_result(output.channel, tag=index, address=address))
    words.merge(intrinsic.L2.pack(l2_src_type=isa.L2Access.DMA_READ, l2_src_dma_format=isa.TensorFormatMode.COMPRESSED,
                          l2_src_interleave=8, l2_src_alias_planar_src=stage == 0))
    for field in (isa.L2.l2_src_row_stride, isa.L2.l2_src_depth_stride, isa.L2.l2_src_group_stride):
        words.put(field, intrinsic.l2_units(channels * 256))
    ctx.emit(words)


def weight_writer(
    symbol: str, constant: expr.Var, blocks: list[tuple[hwx.CoefficientLayout, int, bool]]
) -> str:
    """Render the writer of one OIHW weight or bias constant with validated CPU fp16 geometry.

    It fills each ``(layout, offset, bias)`` block from the window at byte ``offset``.
    """
    dims = tuple(expr.static_dim_value(n) for n in constant.type.shape)
    shape = ", ".join(map(str, dims))
    body = "\n".join(layout.writer_body(bias, offset) for layout, offset, bias in blocks)
    return (
        f"static int {symbol}(uint8_t *coefficients, const DLTensor *tensor) {{\n"
        f"  static const int64_t shape[] = {{{shape}}};\n"
        f"  if (!ane_check_tensor(tensor, shape, {len(dims)}, 16, true)) return ANE_BAD_ARGUMENT;\n"
        "  const auto *source = static_cast<const uint8_t *>(tensor->data) + tensor->byte_offset;\n"
        f"{body}\n  return ANE_OK;\n}}\n"
    )


__all__ = ["weight_writer"]
