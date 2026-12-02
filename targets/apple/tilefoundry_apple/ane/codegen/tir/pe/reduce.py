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
from tilefoundry_apple.ane.isa import intrinsic, row_rules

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
    if op.row_group is not None:
        emit_row(call, ctx)
        return
    source, destination = call.args
    src = context.tensor_desc_of(source.type, "src")
    dst = context.tensor_desc_of(destination.type, "dst")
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
    base, producer = ctx.source(source)
    result_base, stored = ctx.result(destination)
    if op.to_width and stored is not None:
        raise ValueError("T.ane.reduce: a to_width result written out is not decoded yet")
    ctx.emit(
        intrinsic.load_chained(src, producer=producer, address=base),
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
            fresh=ctx.fresh, producer=producer, to_dram=stored is not None, declare=False,
            pitched=not op.to_width,
        ),
    )


def emit_row(call, ctx):
    op = call.target
    source, destination, *center = call.args
    row = row_rules.row_desc()
    count = row_rules.ROW.reduction_tokens
    groups = row_rules.ROW.reduction_groups
    if (type(op.row_group) is not int or not 0 <= op.row_group < groups
            or tuple(source.type.shape) != (1, count, 1, row.channels)
            or tuple(destination.type.shape) != (1, count, 1, 1)
            or tuple(op.axes) != WIDTH or not op.keepdim or op.to_width
            or op.kind != expr.ReduceKind.SUM or op.scale != 1 / row.channels
            or bool(center) != op.square
            or (op.epsilon, op.post) != ((row_rules.ROW.epsilon, tir.Post.RSQRT) if center else (0.0, tir.Post.NONE))):
        raise ValueError("whole-row reduction operands disagree with the verified group")
    index = ctx.row_task(1 + op.row_group + (groups if center else 0))
    group = groups - 1 - op.row_group
    register = isa.TileDMASrc.tile_dma_src2_base_addr_lo.addr if center else context.SOURCE
    address = ctx.row_surface(source, register, plane=0)
    if address != group * count * row.channels * row.element_bytes:
        raise ValueError("whole-row reduction source is outside its verified interval")
    if center:
        mean, = center
        if (not all(isinstance(writer.target, tir.Reduce) and not writer.target.square for writer in ctx.writers(mean))
                or ctx.address_of(mean) - ctx.address_of(ctx.symbols.get(mean, mean))
                != group * context.tensor_desc_of(mean.type, "center").l2_extent):
            raise ValueError("centered reduction must read the matching mean window")
        ctx.merged_source_masks.add(index)
        ctx.emit(dict(variance_group(index, group, row, count, op.epsilon)))
    else:
        ctx.emit(dict(mean_group(index, group, row, count)))


def mean_group(index, group, row, count):
    channels = row.channels
    lanes = 8
    # The PE reads the transposed row in four equal parts.
    words = intrinsic.planar_geometry(channels // 4, count, height=4)
    words.merge(intrinsic.COMMON.pack(task_type=isa.TaskType.PE_EW_REDUCE_UNARY, patch_width=9, pe_output_cto_w=1,
                             source_routing=1))
    words.merge(intrinsic.dma_source(channels * 2 * lanes, tag=index, interleave=lanes, hint=0xE1, cache=0xEE,
                           address=group * count * channels * 2, phase=index - 1, row=channels * lanes // 2))
    words.update({0x0504: (lanes << 8) | (0x62 if index == 1 else 0x42),
                  0x0508: row_rules.norm_statistics(), 0x050C: channels // 2,
                  **dict.fromkeys((0x0510, 0x0514, 0x0518), count * (channels // 2)),
                  0x090C: intrinsic.fp32(1 / channels, "LayerNorm mean scale")})
    if group:
        words[0x0534] = group * count * 2
    return words


def variance_group(index, group, row, count, epsilon):
    channels = row.channels
    lanes = 8
    words = intrinsic.planar_geometry(channels, count)
    words.merge(intrinsic.COMMON.pack(task_type=isa.TaskType.PE_EW_REDUCE_BINARY, patch_width=9, pe_output_cto_w=1,
                             pe_src1_transpose=1, source_routing=2))
    # PE src1 is the retained mean. Only src2 reads the transposed activation.
    words.update({0x0034: 0x501, 0x1100: 0x10000021, 0x1104: index << 16 | 0x0EE0,
                  0x110C: 0xEE, 0x1128: group * count * channels * 2, 0x112C: 0,
                  0x1134: channels * 2 * lanes, 0x1154: (lanes << 24) | 0x2031,
                  0x051C: row_rules.norm_statistics(), 0x0520: 1024,
                  0x0504: 0x01400040 | (lanes << 8),
                  0x0524: count * 1024 + 32, 0x0528: count * 1024, 0x052C: count * 1024,
                  0x0534: row_rules.norm_statistics() // 2 + group * count * 2})
    words.merge(intrinsic.PE.pack(op=isa.PEOp.SUM_SQUARE, nl_mode=isa.PENonlinear.RSQRT, first_source=1, second_source=2,
                         reduction_epsilon=intrinsic.fp16(epsilon, "epsilon"), pre_scale=intrinsic.fp16(1.0, "pre_scale"),
                         final_scale=intrinsic.fp32(1 / channels, "LayerNorm variance scale")))
    if group:
        words[0x0508] = group * count * 2
    return words


__all__: list[str] = []
