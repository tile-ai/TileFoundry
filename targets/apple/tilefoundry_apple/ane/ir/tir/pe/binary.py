"""dst = lhs <kind> rhs on the processing engine (add, sub, mul, min, max)."""

from types import MappingProxyType

from tilefoundry import utils
from tilefoundry.interfaces import access, evaluator, schedule, typeinfer, verify
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir.hir import math
from tilefoundry_apple.ane.ir.tir import evaluation, layout
from tilefoundry_apple.ane.isa import window_rules

KINDS = MappingProxyType(
    {
        expr.BinaryKind.ADD: lambda lhs, rhs: lhs + rhs,
        expr.BinaryKind.SUB: lambda lhs, rhs: lhs - rhs,
        expr.BinaryKind.MUL: lambda lhs, rhs: lhs * rhs,
        expr.BinaryKind.MIN: lambda lhs, rhs: lhs.minimum(rhs),
        expr.BinaryKind.MAX: lambda lhs, rhs: lhs.maximum(rhs),
    }
)


CHANNELS, HEIGHT, WIDTH = (pattern.Wildcard(f"dst.shape[{axis}]") for axis in (1, 2, 3))
RHS_CHANNELS = pattern.Wildcard("rhs.shape[1]")
RHS_STEP = pattern.Wildcard("rhs.strides[3]")
RHS_WIDTH = pattern.Wildcard("rhs.shape[3]")
RHS_CHANNEL_STEP = pattern.Wildcard("rhs.strides[1]")
RHS_STORAGE = pattern.Wildcard("rhs.storage")
RHS = pattern.Tensor(
    shape=(
        1,
        pattern.Wildcard(
            "rhs.shape[1]", predicates=((RHS_CHANNELS == 1) | (RHS_CHANNELS == CHANNELS),)
        ),
        HEIGHT,
        pattern.Wildcard("rhs.shape[3]", predicates=((RHS_WIDTH == 1) | (RHS_WIDTH == WIDTH),)),
    ),
    dtype=layout.one_of("dtype", layout.FLOATS),
    storage=layout.stored("rhs", pattern.Or(expr.StorageKind.SMEM, expr.StorageKind.GMEM)),
    layout=pattern.Layout(
        strides=(pattern.Wildcard(), RHS_CHANNEL_STEP, pattern.Wildcard(), RHS_STEP),
        predicates=(
            (RHS_WIDTH == 1) | (RHS_STEP == 1),
            (RHS_STORAGE == int(expr.StorageKind.SMEM)) |
            ((RHS_CHANNELS == CHANNELS) & (HEIGHT == 1) & (RHS_CHANNEL_STEP == WIDTH)),
        ),
    ),
)


@expr.register_op(dialect="T", category="pe", namespace="ane", name="binary")
class Binary(expr.Op):
    """dst = lhs <kind> rhs, rounded to fp16; rhs has the shape of lhs and dst, or one channel.

    A one-channel rhs applies to every channel of lhs.
    """

    capability = expr.OpCapability("pe.binary")
    execution_mesh = layout.ENGINE
    hir_matches = (
        schedule.HirMatch(
            math.Binary,
            when={"kind": pattern.Wildcard("kind")},
            operands={"lhs": "lhs", "rhs": "rhs", "dst": "result"},
        ),
    )

    kind = expr.ParamDef(
        kind="attribute", annotation=expr.BinaryKind, pattern=layout.one_of("kind", KINDS)
    )
    patch = expr.ParamDef(kind="attribute", annotation=tuple, optional=True, default=None)
    width_code = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    ocg_size = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    omit_ocg = expr.ParamDef(kind="attribute", annotation=bool, optional=True, default=False)
    window = expr.ParamDef(kind="attribute", annotation=tuple, optional=True, default=None)
    interleave = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    row_stage = expr.ParamDef(kind="attribute", annotation=int, optional=True, default=None)
    lhs = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ,
                        pattern=layout.feature("lhs", pattern.Or(expr.StorageKind.SMEM, expr.StorageKind.GMEM)))
    rhs = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ, pattern=RHS)
    dst = expr.ParamDef(kind="input", effect=expr.MemoryEffect.WRITE,
                        pattern=layout.feature("dst", pattern.Or(expr.StorageKind.SMEM, expr.StorageKind.GMEM)))
    center = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ, optional=True,
                           pattern=layout.feature("center", layout.SMEM_ONLY))
    between = (pattern.SameConstraint("shape", "lhs", "dst"),)


@typeinfer.register(Binary)
def _(call, ctx) -> types.TupleType:
    return types.TupleType.Void


@verify.register(Binary)
def _(call, ctx) -> None:
    lhs, rhs, dst, *center = (ctx.type_of(arg) for arg in call.args)
    op = call.target
    if op.row_stage is not None:
        if (op.row_stage not in (0, 1, 2) or op.interleave is not None or op.window is not None
                or lhs.storage is not expr.StorageKind.GMEM or rhs.storage is not expr.StorageKind.SMEM
                or rhs.shape != (*lhs.shape[:-1], 1)
                or (dst.storage is expr.StorageKind.SMEM) != (op.row_stage == 0)
                or bool(center) != (op.row_stage == 0) or center and center[0].shape != rhs.shape
                or op.kind is not (expr.BinaryKind.ADD if op.row_stage == 2 else expr.BinaryKind.MUL)):
            ctx.error(call, "whole-row binary operands disagree with the selected stage")
        return
    if (lhs.storage is not expr.StorageKind.SMEM or dst.storage is not expr.StorageKind.SMEM
            or center or rhs.shape[-1] != lhs.shape[-1]):
        ctx.error(call, "binary needs SMEM lhs and dst, and matching widths")
    lanes = op.interleave
    if (lanes is not None) != (rhs.storage is expr.StorageKind.GMEM) or (lanes is None) != (op.window is None):
        ctx.error(call, "an interleaved rhs must be a GMEM position constant")
    if lanes is not None and (
        call.target.kind is not expr.BinaryKind.ADD
        or lanes != window_rules.INTERLEAVE or not any(tuple(rhs.shape) == window.group.shape
                                                  for window in window_rules.SPATIAL_WINDOWS)
        or lhs.shape != rhs.shape or dst.shape != rhs.shape
    ):
        ctx.error(call, "GMEM rhs requires a verified H14 position ADD window")


access.register_relation(Binary)(access.identity_relations)


def compute(kind, lhs, rhs):
    value = KINDS[kind](lhs, rhs)
    if kind is expr.BinaryKind.MUL:
        # The product is first rounded to 11 significant bits. This extra
        # rounding is observable when storing a subnormal product as fp16.
        value = utils.torch.where(value.abs() < 2**-14, evaluation.significant(value), value)
    return evaluation.f16(value)


@evaluator.register(Binary)
def _(ctx):
    left, right, dst, *center = ctx.args
    lhs, rhs = (arg.data.to(utils.torch.float32) for arg in (left, right))
    if center:
        lhs = evaluation.significant(lhs - center[0].data.float())
    return evaluation.write(dst, compute(ctx.op.kind, lhs, rhs))


__all__ = ["Binary"]
