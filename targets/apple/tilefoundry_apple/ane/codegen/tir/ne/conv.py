"""Codegen for ``T.ane.conv``: one neural engine convolution over a coefficient stream."""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, hwx
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic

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
        ctx.emit(intrinsic.convolution(
            src, dst,
            index=index, ocg_size=ocg_size, stride=op.stride, padding=op.padding, kernel_width=layout.shape[3],
            sparse_lanes=layout.sparse_lanes, palette_bits=layout.palette_bits, bias=layout.bias,
            nonlinear=NONLINEAR[op.nonlinear], source_dma=True,
        ))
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
