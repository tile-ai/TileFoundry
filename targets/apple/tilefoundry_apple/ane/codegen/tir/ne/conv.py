"""Codegen for ``T.ane.conv``: one neural engine convolution over a coefficient stream."""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, hwx
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, position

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
    src = context.tensor_desc_of(source.type, "src")
    dst = context.tensor_desc_of(destination.type, "dst")
    if tuple(op.dilation) != (1, 1):
        raise ValueError("T.ane.conv: dilated convolution encoding is not decoded yet")
    window = ctx.position_window
    if op.padding_right is not None and window not in (position.FIRST, position.TAIL):
        raise ValueError("T.ane.conv: asymmetric right padding needs a verified edge position chain")
    depthwise = op.groups > 1
    ocg_size = 0 if depthwise else isa.rules.convolution_groups(dst.channels)
    if op.ocg_size is not None and (type(op.ocg_size) is not int or op.ocg_size != ocg_size):
        raise ValueError(
            f"T.ane.conv: ocg_size {op.ocg_size!r} contradicts channels; expected {ocg_size}"
        )
    if tuple(op.stride) != (1, 1):
        mode = (weight.type.dtype, op.padding, bool(held), op.nonlinear)
        shape = tuple(weight.type.shape)
        gelu = (expr.DType.f16p6, (0, 1), True, tir.Nonlinear.GELU)
        direct = ctx.direct_sparse and op.stride == (1, 2) and shape == (32, 32, 1, 3)
        short = ctx.chained_sparse and op.stride == (1, 2) and shape == (32, 32, 1, 3) and mode == gelu
        wide_padding = (0, window.left if window is not None else 0)
        wide = (ctx.chained_sparse and op.stride == (2, 2) and shape == (160, 1280, 1, 3)
                and mode == (expr.DType.f16p6, wide_padding, True, tir.Nonlinear.GELU))
        if op.groups != 1 or not (direct and mode in tir.ne.conv.SHORT_SPARSE_MODES or short or wide):
            raise ValueError("T.ane.conv: stride is decoded only for the direct W66 and verified p6 NE continuations")
        layout = ctx.coefficient_use(
            weight, tir.ne.nonlinear.TABLES.get(op.nonlinear, b""), held[0] if held else None,
            sparse_height=op.stride[0],
        )
        transfer = ctx.transfers[len(ctx.passes)]
        if window is not None:
            if not wide or transfer or src.shape != window.middle.shape or dst.shape != window.group.shape:
                raise ValueError("position ADD needs a verified sparse convolution left in L2")
            ctx.emit(position.convolution(src, dst, len(ctx.passes), layout.base, layout.sparse_lanes))
            return
        if ctx.chained_sparse:
            index = len(ctx.passes)
            output = ctx.binding_desc(transfer[context.RESULT])
            stored = ctx.stores[destination]
            stored_desc = context.written(dst, stored)
            if output.shape != stored_desc.shape and (
                not wide or output.shape != (1, 1280, 1, 320) or len(ctx.transfers) != 9
            ):
                raise ValueError("sparse continuation needs a complete output or eight W320 channel windows")
            ctx.emit(intrinsic.sparse_chain_last(
                src, stored_desc,
                coefficient_base=layout.base, lane_sizes=layout.sparse_lanes,
                index=index, address=ctx.address_of(stored), armed=index + 1 == len(ctx.transfers),
            ))
            return
        ctx.emit(intrinsic.sparse_stride2_direct(
            ctx.binding_desc(transfer[context.SOURCE]), ctx.binding_desc(transfer[context.RESULT]),
            layout.sparse_lanes, kernel_width=3, padding=op.padding[1],
            palette_bits=layout.palette_bits, bias=layout.bias, nonlinear=NONLINEAR[op.nonlinear],
        ))
        return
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
    layout = ctx.coefficient_use(
        weight, tir.ne.nonlinear.TABLES.get(op.nonlinear, b""), held[0] if held else None, depthwise,
    )
    isa.dma.check_coefficient_lanes(
        layout.lanes, min(src.channels, len(isa.KernelDMA.kernel_dma_src_coeff_dma_en))
    )
    shape = layout.shape
    if ctx.chained_sparse:
        producer_modes = (((1280, 128, 1, 3), (0, window.left)),) if window is not None else (
            ((32, 32, 1, 3), (0, 1)), ((1280, 128, 1, 3), (0, 0)),
        )
        if (depthwise or (shape, op.padding) not in producer_modes
                or layout.palette_bits != 6 or not layout.bias or op.nonlinear != tir.Nonlinear.GELU):
            raise ValueError("sparse continuation requires a verified p6 1×3 producer with bias and GELU")
        source_binding = ctx.binding_desc(ctx.transfers[0][context.SOURCE])
        if window is not None:
            expected_right = None if window is position.INTERIOR else window.right
            if op.padding_right != expected_right:
                raise ValueError("position producer padding disagrees with its verified geometry")
            ctx.emit(position.producer(window, source_binding, dst, layout.stride))
            return
        ctx.emit(intrinsic.sparse_chain_first(
            source_binding, dst, coeff_stride=layout.stride,
        ))
        return
    base, producer = ctx.source(source)
    result_base, stored = ctx.result(destination)
    ctx.emit(
        intrinsic.load_chained(src, isa.Engine.NEURAL, producer=producer, address=base),
        intrinsic.convolution(
            src,
            context.written(dst, stored),
            index=len(ctx.passes),
            coeff_base=layout.base,
            ocg_size=ocg_size,
            read_config=False,
            coeff_stride=layout.stride,
            kernel_width=shape[3],
            kernel_height=shape[2],
            stride=op.stride,
            padding=op.padding,
            result_base=result_base,
            nonlinear=NONLINEAR[op.nonlinear],
            bias=layout.bias,
            depthwise=depthwise,
            palette_bits=layout.palette_bits,
            armed=(stored is not None and len(ctx.passes) + 1 == len(ctx.transfers)
                   if layout.streamed else None),
            streamed=layout.streamed,
            staged_source=False,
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
