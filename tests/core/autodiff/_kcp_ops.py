"""Local test Ops without autodiff rules for Module-level @autodiff.register fixtures."""

from __future__ import annotations

from tilefoundry import core as rt_core
from tilefoundry.dsl import Broadcast, Mesh, Partial, ShardLayout, Split, Topology
from tilefoundry.interfaces import access, cost, evaluator, typeinfer
from tilefoundry.ir import expr, pattern, types, utils
from tilefoundry.target import cpu

TOPOLOGIES = (Topology("gpu", 2),)
MESH = Mesh((TOPOLOGIES[0],), (2,), names=("shard",))
TARGET = cpu.Target()


def placed(shape: tuple[int, ...], attr) -> types.TensorType:
    layout = ShardLayout.from_logical(shape, MESH, (attr,), storage="gmem", owners=TARGET.storage_owners)
    return types.TensorType(shape, expr.DType.f32, layout, "gmem")


SPLIT = placed((8, 4), Split(0))
SUMMARY = placed((2, 4), Split(0))
GATHERED = placed((2, 4), Broadcast())
COMPACT = placed((1, 4), Broadcast())
PARTIAL = placed((1, 4), Partial("sum"))


@expr.register_op(dialect="tf", category="test_mod_rule", name="mr_kcp_summary")
class MrKcpSummary(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="test_mod_rule", name="mr_kcp_compact")
class MrKcpCompact(expr.Op):
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="test_mod_rule", name="mr_kcp_recur")
class MrKcpRecur(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="test_mod_rule", name="mr_kcp_bwd_summary")
class MrKcpBwdSummary(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="test_mod_rule", name="mr_kcp_bwd_recur")
class MrKcpBwdRecur(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    h0 = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    dhm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@typeinfer.register(MrKcpSummary)
def _(call: expr.Call, ctx) -> object:
    return SUMMARY


@typeinfer.register(MrKcpCompact)
def _(call: expr.Call, ctx) -> object:
    return COMPACT


@typeinfer.register(MrKcpRecur)
def _(call: expr.Call, ctx) -> object:
    return SPLIT


@typeinfer.register(MrKcpBwdSummary)
def _(call: expr.Call, ctx) -> object:
    return PARTIAL


@typeinfer.register(MrKcpBwdRecur)
def _(call: expr.Call, ctx) -> object:
    return SPLIT


for _op in (MrKcpSummary, MrKcpCompact, MrKcpRecur, MrKcpBwdSummary, MrKcpBwdRecur):
    @access.register_relation(_op)
    def _rel(call: expr.Call, ctx) -> tuple:
        out = ctx.type_of(call)
        rank = len(out.shape)
        reads = tuple(
            access.Relation.universe(out.shape, ctx.type_of(arg).shape) for arg in call.args
        )
        return access.iterating(out.shape, (*reads, access.identity(rank)))

    @cost.register(_op)
    def _cost(call: expr.Call, ctx) -> cost.Cost:
        out = cost.output_type(call, ctx)
        return cost.operation(out.dtype, utils.numel(out), cost.traffic(cost.input_types(call, ctx), out))


def map_shards(result_type: types.TensorType, fn, *args):
    tensors = tuple(arg.tensor for arg in args)
    placements = evaluator.common_placements(*tensors)
    if placements:
        held = tuple((p, fn(*(t.to_local(p) for t in tensors))) for p in placements)
    else:
        held = fn(*(t.tensor for t in tensors))
    return evaluator.TensorValue(rt_core.ShardTensor(result_type, held))


@evaluator.register(MrKcpSummary)
def _(ctx):
    return map_shards(ctx.result_type, lambda x: x.sum(dim=0, keepdim=True), *ctx.args)


@evaluator.register(MrKcpCompact)
def _(ctx):
    return map_shards(ctx.result_type, lambda hm: hm.sum(dim=0, keepdim=True).detach(), *ctx.args)


@evaluator.register(MrKcpRecur)
def _(ctx):
    return map_shards(ctx.result_type, lambda x, hm: x * hm.sum(dim=0, keepdim=True), *ctx.args)


@evaluator.register(MrKcpBwdSummary)
def _(ctx):
    return map_shards(ctx.result_type, lambda do, x: (do * x).sum(dim=0, keepdim=True), *ctx.args)


@evaluator.register(MrKcpBwdRecur)
def _(ctx):
    return map_shards(ctx.result_type, lambda do, _x, h0, dhm: do * h0 + dhm, *ctx.args)
