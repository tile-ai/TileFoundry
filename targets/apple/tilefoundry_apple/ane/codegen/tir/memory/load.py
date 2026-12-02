"""Codegen for ``T.ane.load``: one identity planar task that reads its source by DMA.

The DMA lands in the destination's L2 block and the task keeps its result there.
"""

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic, row_rules


@codegen.register(target.Target, codegen.Role.EMIT, tir.Load)
def emit(call: expr.Call, ctx: context.Context) -> None:
    if call.target.row_stage is not None:
        emit_affine(call, ctx)
        return
    source, destination = call.args
    src = context.tensor_desc_of(source.type, "src", strided=True, view=destination.type.shape)
    dst = context.tensor_desc_of(destination.type, "dst")
    base, _ = ctx.result(destination)
    ctx.emit(
        intrinsic.load(src, address=ctx.address_of(source), fresh=ctx.fresh, l2_base=base),
        intrinsic.compute_pe(isa.TaskType.PE_EW_UNARY, dst, patch=context.raster_patch(dst)),
        intrinsic.store(dst, result_base=base, to_dram=False),
    )


def emit_affine(call, ctx):
    source, destination = call.args
    stage = call.target.row_stage
    profile = row_rules.ROW
    channels = profile.channels
    if stage not in (1, 2) or any(tuple(tensor.type.shape) != (1, channels, 1, 1)
                                  for tensor in (source, destination)):
        raise ValueError("whole-row affine load needs a verified channel vector")
    final = stage == 2
    groups = profile.width // profile.reduction_tokens
    index = ctx.row_task(2 * groups + 1 + 2 * stage, 4, drams=1, debug=0, engine=0x50001)
    if ctx.row_surface(source, context.SOURCE):
        raise ValueError("whole-row affine load needs a complete signature binding")
    vector = channels * 16
    load = intrinsic.COMMON.pack(win=1, hin=1, cin=channels, wout=1, hout=1, cout=channels, num_groups=1,
                         unicast_en=1, unicast_cin=1, tile_height=1, node_id=1, source_routing=1)
    load.update({0x001C: 0, 0x0038: 0x200001})
    load.merge(intrinsic.NE.pack(op=isa.NEOp.BYPASS, kernel_mode=1, ne_binary_point=intrinsic.NE_BINARY_POINT,
                         arg_output_select=intrinsic.NE_OUTPUT_SELECT, post_scale=intrinsic.fp16(1.0, "post_scale")))
    load.merge(intrinsic.dma_source(profile.affine_channel_stride_bytes, tag=index))
    load.update({0x0504: 0x100142 if final else 0x142, 0x0508: vector, 0x050C: 16,
                 **dict.fromkeys((0x0510, 0x0514, 0x0518), vector),
                 0x0530: 0x100140 if final else 0x140, 0x0538: 16})
    ctx.emit(dict(load))


__all__: list[str] = []
