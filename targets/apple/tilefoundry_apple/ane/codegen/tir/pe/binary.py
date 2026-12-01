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
from tilefoundry_apple.ane.isa import intrinsic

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
    lhs, rhs, destination = call.args
    dst = context.tensor_desc_of(destination.type, "dst")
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


__all__: list[str] = []
