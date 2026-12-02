"""dst = a reduction of src over feature-map axes on the processing engine."""

from types import MappingProxyType

import isl

from tilefoundry import utils
from tilefoundry.interfaces import access, evaluator, schedule, typeinfer, verify
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir.hir import tensor
from tilefoundry_apple.ane.ir.tir import evaluation, layout

from .post import Post, apply

AXES = ((2, 3), (3,), (1, 2, 3), (1, 3))
KINDS = (expr.ReduceKind.SUM, expr.ReduceKind.MAX, expr.ReduceKind.MIN)
REDUCTIONS = MappingProxyType(
    {
        expr.ReduceKind.SUM: lambda value, axes, keepdim: value.sum(axes, keepdim),
        expr.ReduceKind.MAX: lambda value, axes, keepdim: value.amax(axes, keepdim),
        expr.ReduceKind.MIN: lambda value, axes, keepdim: value.amin(axes, keepdim),
    }
)
UNIT = 8
WIDTH = 256
FP16_SIGNIFICAND = 2**11
ROW = ((((0, 1), 2), ((3, 4), 5)), (6, 7))
TWO_ROWS = ((ROW, (8, 9)), (((10, 11), 12), ((13, 14), 15)))
FOLDS = MappingProxyType(
    {
        1: ROW,
        2: TWO_ROWS,
        4: (
            (TWO_ROWS, (((16, ((17, 18), 19)), (((20, 21), 22), 23)), (((24, 25), 26), ((27, 28), 29)))),
            (30, 31),
        ),
    }
)
KEEPDIM = pattern.Wildcard(
    "keepdim",
    predicates=(
        pattern.In(pattern.Wildcard("keepdim"), (True,))
        | pattern.In(pattern.Wildcard("axes"), ((2, 3),)),
    ),
)
RESULT = layout.feature("dst", layout.SMEM_ONLY)
TO_WIDTH = access.Relation(isl.map("{ [n, c, h, w] -> [n, w, h, c] }"))
BOUND = MappingProxyType({name: pattern.Wildcard(name) for name in ("axes", "keepdim", "kind")})


@expr.register_op(dialect="T", category="pe", namespace="ane", name="reduce")
class Reduce(expr.Op):
    """dst = post(scale * reduce(square(src)) + epsilon) over axes, rounded as the engine rounds.

    keepdim=False drops the axes (2, 3); the other axes forms keep them as 1. With
    to_width a reduction over the width (3,) lays the results of the channels of each row
    along the width of one channel: src [1, C, H, W] gives dst [1, 1, H, C].
    """

    capability = expr.OpCapability("pe.reduce")
    execution_mesh = layout.ENGINE
    hir_matches = (
        schedule.HirMatch(tensor.Reduce, when=BOUND, operands={"src": "x", "dst": "result"}),
    )

    axes = expr.ParamDef(kind="attribute", annotation=tuple, pattern=layout.one_of("axes", AXES))
    keepdim = expr.ParamDef(kind="attribute", annotation=bool, pattern=KEEPDIM)
    kind = expr.ParamDef(
        kind="attribute", annotation=expr.ReduceKind, pattern=layout.one_of("kind", KINDS)
    )
    square = expr.ParamDef(
        kind="attribute", annotation=bool, pattern=pattern.Or(False, True), default=False
    )
    scale = expr.ParamDef(kind="attribute", annotation=float, default=1.0)
    post = expr.ParamDef(kind="attribute", annotation=Post, default=Post.NONE)
    epsilon = expr.ParamDef(kind="attribute", annotation=float, default=0.0)
    to_width = expr.ParamDef(
        kind="attribute", annotation=bool, pattern=pattern.Or(False, True), default=False
    )
    patch = expr.ParamDef(kind="attribute", annotation=tuple, optional=True, default=None)
    width_code = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    ocg_size = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    omit_ocg = expr.ParamDef(kind="attribute", annotation=bool, optional=True, default=False)
    row_group = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    src = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ,
                        pattern=layout.feature("src", pattern.Or(expr.StorageKind.SMEM, expr.StorageKind.GMEM)))
    dst = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.WRITE,
        pattern=pattern.Switch(
            "keepdim",
            {
                True: RESULT,
                False: RESULT.replace(
                    shape=(1, layout.extent("dst.shape[1]", layout.MAX_CHANNELS)), layout=None
                ),
            },
        ),
    )

    center = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ, optional=True,
                           pattern=layout.feature("center", layout.SMEM_ONLY))


@typeinfer.register(Reduce)
def _(call, ctx) -> types.TupleType:
    return types.TupleType.Void


@access.register_relation(Reduce)
def _(call, ctx):
    op = call.target
    hir = tensor.Reduce(axes=op.axes, keepdim=op.keepdim, kind=op.kind)
    read, written = access.relations_of(
        expr.Call(hir, call.args[:1], type=types.TupleType.Void), ctx
    )
    if op.to_width:
        written = written.compose(TO_WIDTH)
    return (read, written, written, written) if len(call.args) > 2 else (read, written, written)


def reduced_shape(op, shape) -> tuple:
    """The shape of *shape* reduced over axes; keepdim leaves the reduced axes as 1.

    to_width moves the channels of a reduction over the width to the width.
    """
    if op.to_width:
        return (1, 1, shape[2], shape[1])
    return tuple(
        1 if axis in op.axes else extent
        for axis, extent in enumerate(shape)
        if op.keepdim or axis not in op.axes
    )


@verify.register(Reduce)
def _(call, ctx) -> None:
    src, dst, *center = (ctx.type_of(arg) for arg in call.args)
    op = call.target
    if (src.storage is expr.StorageKind.GMEM) != (op.row_group is not None):
        ctx.error(call, "the selected reduction form disagrees with source storage")
    if center and (op.row_group is None or not op.square or center[0].shape != dst.shape):
        ctx.error(call, "centered square reduction needs mean values matching the row group")
    if op.to_width and (tuple(op.axes) != (3,) or not op.keepdim):
        ctx.error(call, f"to_width needs axes (3,) and keepdim, got {tuple(op.axes)} {op.keepdim}")
    expected = reduced_shape(op, src.shape)
    if tuple(dst.shape) != expected:
        ctx.error(call, f"dst shape {tuple(dst.shape)} differs from the reduced shape {expected}")


def exact(value, axes) -> bool:
    """Whether every partial sum over axes is an fp16 value, whatever the order.

    It is when the magnitudes add up to at most 2**11 of the finest step all the values share.
    """
    torch = utils.torch
    mantissa, exponent = torch.frexp(value.abs())
    significand = (mantissa * FP16_SIGNIFICAND).long()
    step = torch.ldexp((significand & -significand).double(), (exponent - 11).double())
    step = torch.where(value == 0, torch.inf, step).amin(axes)
    return bool(((value.abs().sum(axes) <= FP16_SIGNIFICAND * step) | step.isinf()).all())


def folded(value, tree):
    """The sum of *value*'s last axis in the order of *tree*, each step to 11 significant bits."""
    if isinstance(tree, int):
        return value[..., tree]
    return evaluation.significant(folded(value, tree[0]) + folded(value, tree[1]))


def accumulated(units):
    """The units in order, alternately into two fp32 accumulators, which then add in fp32."""
    units = units.float()
    sums = [utils.torch.zeros_like(units[..., 0])] * 2
    for index in range(units.shape[-1]):
        sums[index % 2] = sums[index % 2] + units[..., index]
    return (sums[0] + sums[1]).double()


def summed(value, op):
    """The engine's sum over op.axes before its scale; outside the decoded cases, an error.

    A unit of 8 columns adds along a row in the order ROW, and over the rows of a sum over
    (2, 3) in the order FOLDS gives by height, whose leaves index its values row by row.
    """
    total = value.sum(op.axes, keepdim=op.keepdim)
    if exact(value, op.axes):
        return total
    _, _, height, width = value.shape
    rows = tuple(op.axes) == (3,)
    if not (rows or tuple(op.axes) == (2, 3) and height in FOLDS) or width % UNIT or width > WIDTH:
        raise evaluator.EvalError(
            "T.ane.reduce: a sum fp16 does not hold exactly, over channels, over a height other "
            f"than {tuple(FOLDS)}, or along a width that is not a multiple of {UNIT} or exceeds "
            f"{WIDTH}, is not decoded yet"
        )
    units = value.unflatten(3, (-1, UNIT))
    if rows:
        units = folded(units, ROW)
    else:
        units = folded(units.transpose(2, 3).flatten(3), FOLDS[height])
    return accumulated(units).reshape(total.shape)


def finished(total, op):
    """scale, epsilon and post applied to the sum, each result rounded as the engine does.

    The engine scales the unrounded sum by the fp32 scale and keeps 11 significant bits at
    any exponent; with no post that becomes fp16, otherwise the post's input is
    ``significant(significant(scale * sum) + epsilon)``.
    """
    torch = utils.torch
    scaled = evaluation.significant(total * torch.tensor(op.scale, dtype=torch.float32).item())
    if op.post is Post.NONE:
        return evaluation.f16(scaled)
    epsilon = torch.tensor(op.epsilon, dtype=torch.float16).item()
    return apply(op.post, evaluation.significant(scaled + epsilon))


@evaluator.register(Reduce)
def _(ctx):
    op = ctx.op
    src, dst, *center = ctx.args
    value = src.data.double()
    if center:
        value = evaluation.significant(value - center[0].data.double())
    if op.square:
        value = evaluation.significant(value * value)
    if op.kind is expr.ReduceKind.SUM:
        total = summed(value, op)
    else:
        total = REDUCTIONS[op.kind](value, op.axes, op.keepdim)
    result = finished(total, op)
    return evaluation.write(dst, result.transpose(1, 3) if op.to_width else result)


__all__ = ["Post", "Reduce"]
