"""Codegen for ``T.ane.conv``: one neural engine convolution over a coefficient stream."""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, hwx
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, window_rules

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
