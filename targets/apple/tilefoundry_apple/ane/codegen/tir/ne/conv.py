"""Codegen for ``T.ane.conv``: one neural engine convolution over a coefficient stream."""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context
from tilefoundry_apple.ane.codegen.hwx import coefficients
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
    direct = context.direct_conv(call)
    src = context.tensor_desc_of(source.type, "src", strided=direct)
    dst = context.tensor_desc_of(destination.type, "dst", strided=direct)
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
    if op.l2_barriers is not None and (
        len(op.l2_barriers) != 2 or any(type(value) is not bool for value in op.l2_barriers)
    ):
        raise ValueError("convolution L2 barriers require ordinary and forward boolean choices")
    if op.l2_views is not None:
        if sparse or depthwise or layout.shape[2:] != (1, 3) or layout.streamed:
            raise ValueError("explicit convolution views require an ungrouped stride-one 1x3 kernel")
        to_dram = destination.type.storage is expr.StorageKind.GMEM
        source_view, result_view = op.l2_views
        if (not op.source_dma and source_view[0] != ctx.address_of(source)
                or not to_dram and result_view[0] != ctx.address_of(destination)):
            raise ValueError("resident convolution view base must agree with its scheduled allocation")
        words = intrinsic.convolution(
            src, dst, ocg_size=ocg_size, coeff_stride=layout.stride, coeff_base=layout.base,
            kernel_width=layout.shape[3], stride=op.stride, padding=op.padding,
            nonlinear=NONLINEAR[op.nonlinear], bias=layout.bias, palette_bits=layout.palette_bits,
            read_config=False, to_dram=to_dram, result_base=result_view[0],
            address=ctx.address_of(destination) if to_dram else 0,
        )
        intrinsic.place_convolution(
            words, src, source_dma=op.source_dma, source_view=source_view, result_view=result_view,
            shift=op.shift_log2,
        )
        if op.l2_barriers is not None:
            ordinary, forward = op.l2_barriers
            words.put(isa.Common.l2_barrier, ordinary)
            words.put(isa.Common.l2_forward_barrier, forward)
        if op.raw_producer is not None:
            if not op.source_dma:
                raise ValueError("a convolution RAW producer requires source DMA")
            intrinsic.source_raw(words, len(ctx.passes), op.raw_producer)
        if op.source_hint is not None:
            if not op.source_dma or type(op.source_hint) is not int:
                raise ValueError("a convolution source hint requires source DMA and an integer")
            words.put(isa.TileDMASrc.tile_dma_src_hint, op.source_hint)
        if op.result_hint is not None:
            if not to_dram or type(op.result_hint) is not int:
                raise ValueError("a convolution result hint requires a DMA result and an integer")
            words.put(isa.TileDMADst.tile_dma_dst_hint, op.result_hint)
        ctx.emit(words, estimated_cycles=op.estimated_cycles, live_out=op.live_out,
                 kernel_reuse=op.kernel_reuse, l2_aliases=op.l2_aliases)
        return
    if any(value is not None for value in (op.shift_log2, op.l2_aliases, op.raw_producer,
                                           op.source_hint, op.result_hint, op.l2_barriers)):
        raise ValueError("convolution DMA and L2 choices require explicit L2 views")
    if sparse:
        if (not ctx.defer_sparse and dst.width > coefficients.MAX_LARGE_SPARSE_LANE_POSITIONS
                and max(layout.sparse_lanes) > coefficients.LANE_MEMORY):
            raise ValueError(
                f"direct sparse convolution with lanes above {coefficients.LANE_MEMORY} bytes is only "
                f"supported up to {coefficients.MAX_LARGE_SPARSE_LANE_POSITIONS} output positions; "
                "schedule smaller output-channel groups"
            )
        ctx.emit(intrinsic.convolution(
            src, dst,
            coeff_base=layout.base,
            ocg_size=ocg_size, stride=op.stride, padding=op.padding, kernel_width=layout.shape[3],
            sparse_lanes=layout.sparse_lanes, palette_bits=layout.palette_bits, bias=layout.bias,
            nonlinear=NONLINEAR[op.nonlinear], source_dma=True,
            address=ctx.address_of(destination),
        ), estimated_cycles=op.estimated_cycles, live_out=op.live_out, kernel_reuse=op.kernel_reuse)
        return
    base, producer = ctx.source(source)
    result_base, stored = ctx.result(destination)
    ctx.emit(
        intrinsic.load_chained(src, isa.Engine.NEURAL, address=base),
        intrinsic.convolution(
            src,
            context.written(dst, stored),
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
            l2_barrier=layout.streamed and src.channels > dst.channels and producer == isa.Engine.NEURAL,
            streamed=layout.streamed,
            to_dram=stored is not None,
            address=ctx.address_of(stored),
        ),
        estimated_cycles=op.estimated_cycles,
        live_out=op.live_out,
        kernel_reuse=op.kernel_reuse,
    )


__all__ = ["emit"]
