"""Codegen for ``T.ane.reduce``: one planar engine reduction over the spatial axes or the width.

``MODES`` gives each reduction kind its L2 compare code and its pooling mode. A
sum's ``scale`` is the engine's fp32 final scale, so a mean is a sum scaled by the
reciprocal of its count. A reduction over the width of a one-row map lays its results
along the width of one row, with no pitches of its own.
"""

from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import intrinsic

MODES = MappingProxyType(
    {
        expr.ReduceKind.SUM: (None, isa.PoolMode.NONE_OR_SUM),
        expr.ReduceKind.MAX: (1, isa.PoolMode.MAX),
        expr.ReduceKind.MIN: (3, isa.PoolMode.MIN),
    }
)
SPATIAL = (2, 3)
WIDTH = (3,)
POSTS = MappingProxyType(
    {
        tir.Post.NONE: isa.PENonlinear.NONE,
        tir.Post.INVERSE: isa.PENonlinear.INVERSE,
        tir.Post.SQRT: isa.PENonlinear.SQRT,
        tir.Post.RSQRT: isa.PENonlinear.RSQRT,
    }
)


@codegen.register(target.Target, codegen.Role.EMIT, tir.Reduce)
def emit(call: expr.Call, ctx: context.Context) -> None:
    op = call.target
    if op.width_code is not None:
        raise ValueError(f"T.ane.reduce: width_code={op.width_code!r} is not decoded yet")
    if op.ocg_size is not None:
        raise ValueError(f"T.ane.reduce: ocg_size={op.ocg_size!r} is not decoded yet")
    if op.omit_ocg is not False:
        raise ValueError(f"T.ane.reduce: omit_ocg={op.omit_ocg!r} is not decoded yet")
    source, destination = call.args
    src = context.tensor_desc_of(source.type, "src")
    dst = context.tensor_desc_of(destination.type, "dst", strided=op.l2_views is not None)
    if op.l2_views is not None:
        if (destination.type.storage is not expr.StorageKind.GMEM
                or tuple(op.axes) != WIDTH or not op.keepdim or op.to_width or src.height < 2
                or op.kind is not expr.ReduceKind.SUM or op.square or op.scale != 1.0
                or op.post is not tir.Post.NONE or op.epsilon or op.patch is None):
            raise ValueError("explicit reduce views require a grouped width sum written to GMEM")
        source_view, result_view = op.l2_views
        if source_view[0] != ctx.address_of(source):
            raise ValueError("resident reduce view base must agree with its scheduled allocation")
        words = intrinsic.grouped_width_sum(src, dst, source_view, result_view, op.patch,
                                            ctx.address_of(destination))
        ctx.emit(words, l2_aliases=op.l2_aliases, estimated_cycles=op.estimated_cycles)
        return
    if op.l2_aliases is not None or op.estimated_cycles is not None:
        raise ValueError("reduce alias and cycle choices require explicit L2 views")
    if tuple(op.axes) != (WIDTH if op.to_width else SPATIAL) or not op.keepdim:
        raise ValueError(f"T.ane.reduce: axes {tuple(op.axes)} is not decoded yet")
    if op.to_width and src.height != 1:
        raise ValueError(f"T.ane.reduce: to_width over {src.height} rows is not decoded yet")
    expected = (1, 1, src.channels) if op.to_width else (src.channels, 1, 1)
    if (dst.channels, dst.height, dst.width) != expected:
        raise ValueError(
            f"T.ane.reduce: expected a {'x'.join(map(str, expected))} result, got "
            f"{dst.channels}x{dst.height}x{dst.width}"
        )
    if op.post not in POSTS:
        raise ValueError(f"T.ane.reduce: post={op.post.name} is not decoded yet")
    if op.epsilon != 0.0 and op.post is not tir.Post.RSQRT:
        raise ValueError("T.ane.reduce: epsilon without RSQRT is not decoded yet")
    if op.kind not in MODES:
        raise ValueError(f"T.ane.reduce: {op.kind} has no planar engine encoding")
    if op.square and op.kind is not expr.ReduceKind.SUM:
        raise ValueError(f"T.ane.reduce: square with {op.kind} is not decoded yet")
    if op.scale != 1.0 and op.kind is not expr.ReduceKind.SUM:
        raise ValueError(f"T.ane.reduce: scale with {op.kind} is not decoded yet")
    compare, mode = MODES[op.kind]
    base, _ = ctx.source(source)
    result_base, stored = ctx.result(destination)
    if op.to_width and stored is not None:
        raise ValueError("T.ane.reduce: a to_width result written out is not decoded yet")
    ctx.emit(
        intrinsic.load_chained(src, address=base),
        intrinsic.compute_pe(
            isa.TaskType.PE_EW_REDUCE_UNARY,
            dst,
            declared_in=src,
            declared_out=src,
            tile_height=src.height,
            pool_mode=mode,
            square=op.square,
            compare=compare,
            final_scale=op.scale,
            patch=context.raster_patch(src, op.patch, reduction=True),
            post=POSTS[op.post],
            epsilon=op.epsilon,
            to_width=op.to_width,
        ),
        intrinsic.store(
            context.written(dst, stored), result_base=result_base, address=ctx.address_of(stored),
            to_dram=stored is not None, declare=False,
            pitched=not op.to_width,
        ),
    )


__all__ = ["emit"]
