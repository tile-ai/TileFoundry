"""Two-rank KCP analogue: local affine recurrence and explicit gathered operands."""

from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import isl
import torch

from tilefoundry import core
from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, evaluator, typeinfer
from tilefoundry.ir import core as ir_core
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.target import cpu


@expr.register_op(dialect="tf", category="kcp")
class Summary(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp")
class Recur(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    r = expr.ParamDef(kind="input")


@expr.register_op(dialect="tf", category="kcp", name="bwd_summary")
class BwdSummary(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp", name="bwd_recur")
class BwdRecur(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    dhm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    r = expr.ParamDef(kind="input")


@expr.register_op(dialect="tf", category="kcp", name="transpose_summary")
class TransposeSummary(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp", name="transpose_recur")
class TransposeRecur(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    r = expr.ParamDef(kind="input")


@expr.register_op(dialect="tf", category="kcp", name="transpose_partial")
class TransposePartial(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    layout = expr.ParamDef(kind="attribute", annotation=LayoutBase)


@expr.register_op(dialect="tf", category="kcp", name="transpose_bwd_recur")
class TransposeBwdRecur(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    r = expr.ParamDef(kind="input")


def local_relation(call, ctx):
    domain = ", ".join(f"d{index}" for index in range(len(ctx.type_of(call.args[0]).shape)))
    reads = [
        access.Relation(
            isl.map(
                f"{{ [{domain}] -> [{', '.join(f'd{axis}' for axis in range(len(ctx.type_of(arg).shape)))}] }}"
            )
        )
        for arg in call.args
    ]
    return access.iterating(
        ctx.type_of(call.args[0]).shape,
        (*reads, access.identity(len(ctx.type_of(call.args[0]).shape))),
    )


for op in (
    Summary,
    Recur,
    BwdSummary,
    BwdRecur,
    TransposeSummary,
    TransposeRecur,
    TransposePartial,
    TransposeBwdRecur,
):
    access.register_relation(op)(local_relation)


@typeinfer.register(Summary)
@typeinfer.register(Recur)
@typeinfer.register(BwdSummary)
@typeinfer.register(BwdRecur)
@typeinfer.register(TransposeSummary)
@typeinfer.register(TransposeRecur)
@typeinfer.register(TransposePartial)
@typeinfer.register(TransposeBwdRecur)
def kcp_type(call, ctx):
    if isinstance(call.target, TransposePartial):
        source = ctx.type_of(call.args[0])
        return replace(source, layout=call.target.layout)
    if isinstance(call.target, TransposeBwdRecur):
        mesh = types.shard_layout_of(ctx.type_of(call.args[0]).layout).mesh
        full = types.ShardLayout(types.Layout((2,)), (types.Varying(),), mesh)
        return types.TupleType(
            (ctx.type_of(call.args[0]), replace(ctx.type_of(call.args[0]), layout=full))
        )
    return ctx.type_of(call.args[0])


@cost.register(Summary)
@cost.register(Recur)
@cost.register(BwdSummary)
@cost.register(BwdRecur)
@cost.register(TransposeSummary)
@cost.register(TransposeRecur)
@cost.register(TransposePartial)
@cost.register(TransposeBwdRecur)
def kcp_cost(call, ctx):
    inputs = cost.input_types(call, ctx)
    output = cost.output_type(call, ctx)
    return cost.operation(output.dtype, ir_utils.numel(output), cost.traffic(inputs, output))


def local_pieces(ctx):
    tensors = tuple(arg.tensor for arg in ctx.args)
    placements = evaluator.common_placements(*tensors)
    if not placements:
        raise evaluator.EvalError("KCP local Ops require per-placement ShardTensor inputs")
    return tensors, placements


def local_result(ctx, tensors, placements, compute):
    held = tuple(
        (placement, compute(*(tensor.to_local(placement) for tensor in tensors)))
        for placement in placements
    )
    return evaluator.TensorValue(core.ShardTensor(ctx.result_type, held))


@evaluator.register(Summary)
@evaluator.register(TransposeSummary)
def eval_summary(ctx):
    tensors, placements = local_pieces(ctx)
    return local_result(ctx, tensors, placements, lambda x: x * x)


@evaluator.register(Recur)
@evaluator.register(TransposeRecur)
def eval_recur(ctx):
    tensors, placements = local_pieces(ctx)

    def recur(x, hm_all, r):
        rank = int(r.reshape(-1)[0].item())
        if rank == 0:
            return hm_all[0].expand_as(x).clone()
        return x * hm_all[0] + hm_all[1]

    return local_result(ctx, tensors, placements, recur)


@evaluator.register(TransposePartial)
def eval_transpose_partial(ctx):
    value = ctx.args[0].tensor
    return evaluator.TensorValue(core.ShardTensor(ctx.result_type, value.tensor))


@evaluator.register(TransposeBwdRecur)
def eval_transpose_bwd_recur(ctx):
    tensors, placements = local_pieces(ctx)

    def backward(do, x, hm_all, r):
        rank = int(r.reshape(-1)[0].item())
        if rank == 0:
            return torch.zeros_like(x), torch.stack((do[0], torch.zeros_like(do[0])))
        return do * hm_all[0], torch.stack((do[0] * x[0], do[0]))

    results = []
    for placement in placements:
        dx, dhm = backward(*(tensor.to_local(placement) for tensor in tensors))
        results.append((placement, dx, dhm))
    return evaluator.TupleValue(
        tuple(
            evaluator.TensorValue(
                core.ShardTensor(
                    ctx.result_type.fields[index],
                    tuple((placement, values[index]) for placement, *values in results),
                )
            )
            for index in range(2)
        )
    )


@evaluator.register(BwdSummary)
def eval_bwd_summary(ctx):
    tensors, placements = local_pieces(ctx)
    return local_result(ctx, tensors, placements, lambda do, x: do * x)


@evaluator.register(BwdRecur)
def eval_bwd_recur(ctx):
    tensors, placements = local_pieces(ctx)

    def bwd_recur(do, x, hm_all, dhm_all, r):
        rank = int(r.reshape(-1)[0].item())
        if rank == 0:
            return 2 * x * (do + dhm_all[1])
        return do * (hm_all[0] + 2 * x)

    return local_result(ctx, tensors, placements, bwd_recur)


@autodiff.register(TransposeSummary)
def transpose_summary(call, cotangent, ctx):
    (x,) = call.args
    return (ctx.call("mul", cotangent, ctx.call("mul", ctx.constant(2.0), x)),)


@autodiff.register(TransposeRecur)
def transpose_recur(call, cotangent, ctx):
    x, hm_all, coordinate = call.args
    mesh = types.shard_layout_of(ctx.type_of(coordinate).layout).mesh
    split = types.ShardLayout(types.Layout((2, 1), (1, 0)), (types.Split(0),), mesh)
    cotangent = ctx.call("transpose_partial", cotangent, layout=split)
    result = ctx.call("transpose_bwd_recur", cotangent, x, hm_all, coordinate)
    dx = ctx.call("tuple_get_item", result, ctx.constant(0))
    dx = ctx.call("transpose_partial", dx, layout=ctx.type_of(x).layout)
    dhm = ctx.call("tuple_get_item", result, ctx.constant(1))
    dhm = ctx.call(
        "bitcast", dhm, layout=types.ShardLayout(types.Layout((2,)), (types.Partial("sum"),), mesh)
    )
    return dx, dhm, None


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class KCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            hm = tf.summary(x)
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            recur = tf.recur(x, hm_all, mesh.cp)
            return recur

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            dhm = tf.bwd_summary(do, x)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class PartialKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2,), "f32", "gmem"]) -> Tensor[(2,), "f32", (2,) @ {mesh.cp @ V()}]:
        with mesh:
            y = tf.bwd_summary(x, x)
            return tf.bitcast(y, layout=(2,) @ {mesh.cp @ V()})

    @func
    def vjp(do: Tensor[(2,), "f32", (2,) @ {mesh.cp @ V()}, "gmem"],
            x: Tensor[(2,), "f32", "gmem"]):
        with mesh:
            return 2.0 * tf.bwd_summary(do, x)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ConstKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: ConstTensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            hm = x * x
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            return hm_all * x

    @func
    def vjp(do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"]):
        with mesh:
            _ = do * x * hm_all
            return ()


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ConstLayer:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = ConstKCP

    @func
    def forward(scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return kcp() * scale


@module(entry="forward", target=cpu.Target())
class GroupedKCP:
    @func
    def forward(x: Tensor[(2,), "f32"]):
        return x * 2.0

    @func
    def vjp(do: Tensor[(2,), "f32"], x: Tensor[(2,), "f32"]):
        return 2.0 * do


@module(entry="forward", target=cpu.Target())
class GroupedLayer:
    kcp = GroupedKCP

    @func
    def forward(x: Tensor[(2,), "f32"]):
        return kcp(x * 1.25) * 2.0


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class TwoInputKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
                scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            local = tf.bwd_summary(x, scale)
            return tf.reshard(local, layout=(2 @ mesh.cp,), storage="gmem")

    @func
    def vjp(do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return do * scale, do * x


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class PairKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = KCP

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
                scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return kcp(x) * scale


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class TupleKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(pair: Tuple[Tensor[(2 @ mesh.cp,), "f32", "gmem"],
                            Tuple[Tensor[(2 @ mesh.cp,), "f32", "gmem"]]]):
        with mesh:
            return tf.summary(pair[0]) + tf.summary(pair[1][0])

    @func
    def vjp(do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            pair: Tuple[Tensor[(2 @ mesh.cp,), "f32", "gmem"],
                        Tuple[Tensor[(2 @ mesh.cp,), "f32", "gmem"]]]):
        with mesh:
            return (tf.bwd_summary(2.0 * do, pair[0]),
                    (tf.bwd_summary(2.0 * do, pair[1][0]),))


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ConsumerKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            hm = tf.summary(x)
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            recur = tf.recur(x, hm_all, mesh.cp)
            return recur

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        recur: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            dhm = tf.bwd_summary(do, x)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class TransposeKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            hm = tf.transpose_summary(x)
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            return tf.transpose_recur(x, hm_all, mesh.cp)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ThreeCall:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = KCP

    @func
    def forward(
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"], scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"]
    ):
        with mesh:
            for _ in range(3):
                x = kcp(x * scale)
            return x


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class Layer:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = KCP

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            prepared = x * 1.25
            return kcp(prepared)


@module(entry="backward_only", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class BackwardOnly:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def local_backward(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
        dhm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)

    @func
    def backward_only(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
        dhm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            return local_backward(do, x, hm_all, dhm_all)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class HelperKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    backward_helper = BackwardOnly

    @func
    def backward_only(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
        dhm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)

    @func
    def local_vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            dhm = tf.bwd_summary(do, x)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)

    @func
    def prepare(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return tf.bwd_summary(x, 1.0)

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            prepared = prepare(x)
            hm = tf.summary(prepared)
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            return tf.recur(prepared, hm_all, mesh.cp)

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            prepared = prepare(x)
            dhm = tf.bwd_summary(do, prepared)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return backward_helper(do, prepared, hm_all, dhm_all)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class LoopKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            for _ in range(2):
                local = tf.summary(x)
                x = tf.recur(x, tf.reshard(local, layout=(2,), storage="gmem"), mesh.cp)
            return x

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        local: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ):
        with mesh:
            return tf.bwd_summary(do, local)


def make_loop_vjp() -> ir_core.Module:
    source = LoopKCP
    loop = next(
        value
        for value in ir_core.collect_exprs(source.entry_function().body)
        if isinstance(value, ir_core.LoopRegion)
    )
    saved = next(
        value
        for value in ir_core.collect_exprs(loop.body)
        if isinstance(value, expr.Call) and isinstance(value.target, Recur)
    )
    saved = replace(saved, metadata=(expr.BindingMetadata(name="hm_all"),))
    loop = replace(loop, yield_values=(saved,))
    entry = replace(source.entry_function(), body=replace(source.entry_function().body, body=loop))
    vjp = source.lookup("vjp")
    params = (vjp.params[0], replace(vjp.params[1], name="hm_all", type=saved.type))
    return replace(source, functions=(entry, replace(vjp, params=params)))


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class MixedKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return x * x, tf.cast(x, dtype="i32"), x * 3.0

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        unused: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ):
        with mesh:
            return 2.0 * do * x + 3.0 * unused


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class LoopResultKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            current = x
            for _ in range(2):
                current = current * 1.0
            final = tf.summary(current)
            final_all = tf.reshard(final, layout=(2,), storage="gmem")
            completed = current * 1.0
            return tf.recur(completed, final_all, mesh.cp)

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        completed: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        final_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            dhm = tf.bwd_summary(do, x)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return tf.bwd_recur(do, completed, final_all, dhm_all, mesh.cp)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ViewKCP:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            base = tf.summary(x)
            left = tf.reshape(base, new_shape=(2,))
            right = tf.reshape(base, new_shape=(2,))
            return tf.bwd_summary(left, x) + tf.bwd_summary(right, x)

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        left: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        right: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ):
        with mesh:
            return 3.0 * do * (left + right)


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class RepeatedFormalMesh:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2,), "f32", "gmem"]):
        with mesh[0]:
            a = tf.exp(x)
            return a

    @func
    def use_saved(unused: Tensor[(2,), "f32", "gmem"], used: Tensor[(2,), "f32", "gmem"], do: Tensor[(2,), "f32", "gmem"]):
        with mesh[1]:
            return do * used

    @func
    def vjp(do: Tensor[(2,), "f32", "gmem"], a: Tensor[(2,), "f32", "gmem"]):
        return use_saved(a, a, do)


def forward_math(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hm_all = x * x
    y = torch.stack((hm_all[0], x[1] * hm_all[0] + hm_all[1]))
    return y, hm_all


def autograd_kcp(x: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
    trained = x.clone().requires_grad_(True)
    y, _ = forward_math(trained)
    return torch.autograd.grad(y, trained, do)[0]


def split_view(type_, data: torch.Tensor) -> core.ShardTensor:
    shard = type_.layout
    assert isinstance(shard, ShardLayout)
    placements = Placement.from_mesh(shard.mesh)
    return core.ShardTensor(
        type_, tuple((p, data[index : index + 1].clone()) for index, p in enumerate(placements))
    )


def split_input(x: torch.Tensor) -> core.ShardTensor:
    type_ = KCP.entry_function().params[0].type
    return split_view(type_, x)


def full_input(x: torch.Tensor, type_=None) -> core.ShardTensor:
    if type_ is None:
        type_ = KCP.lookup("vjp").params[2].type
    return core.ShardTensor(type_, x.clone())
