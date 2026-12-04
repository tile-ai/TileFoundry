"""A communicating CPAttention-shaped child with an authored backward."""

from __future__ import annotations

import dataclasses

from examples.qwen3_training import model
from examples.qwen3_training.configs import CONFIGS
from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, typeinfer
from tilefoundry.ir import expr, pattern, utils

CONFIG = CONFIGS["cp"]
SPLIT = model.placed(CONFIG, 0, (2,), {0: ("cp",)})
GATHERED = model.placed(CONFIG, 0, (2,), {})
COMPACT = model.placed(CONFIG, 0, (1,), {})
PARTIAL_LAYOUT = ShardLayout.from_logical(
    (2,),
    model.mesh_of(CONFIG)[0],
    (Broadcast(), Broadcast(), Broadcast(), Partial("sum")),
    storage="gmem",
    owners=model.TARGET.storage_owners,
)


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_summary")
class Summary(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_recur")
class Recur(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_bwd_summary")
class BackwardSummary(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_bwd_recur")
class BackwardRecur(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    hm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    dhm_all = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_transpose_summary")
class TransposeSummary(Summary):
    pass


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_transpose_recur")
class TransposeRecur(Recur):
    pass


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_transpose_bwd_summary")
class TransposeBackwardSummary(BackwardSummary):
    pass


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_transpose_bwd_recur")
class TransposeBackwardRecur(BackwardRecur):
    pass


@expr.register_op(dialect="tf", category="kcp_vjp", name="kcp_transpose_take")
class TransposeTake(expr.Op):
    x = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


def local_type(call: expr.Call, ctx) -> object:
    return ctx.type_of(call.args[0])


def local_cost(call: expr.Call, ctx) -> cost.Cost:
    return cost.operation(
        cost.output_type(call, ctx).dtype,
        1,
        cost.traffic(cost.input_types(call, ctx), cost.output_type(call, ctx)),
    )


OPS = (
    Summary,
    Recur,
    BackwardSummary,
    BackwardRecur,
    TransposeSummary,
    TransposeRecur,
    TransposeBackwardSummary,
    TransposeBackwardRecur,
)
for op in OPS:
    typeinfer.register(op)(local_type)
    access.register_relation(op)(access.identity_relations)
    cost.register(op)(local_cost)


@typeinfer.register(TransposeTake)
def transpose_take_type(call: expr.Call, ctx) -> object:
    source = ctx.type_of(call.args[0])
    return utils.make_shard_tensor_type(
        source.shape,
        source.dtype,
        source.storage,
        mesh=PARTIAL_LAYOUT.mesh,
        attrs=PARTIAL_LAYOUT.attrs,
        owners=model.TARGET.storage_owners,
    )


@access.register_relation(TransposeTake)
def transpose_take_access(call: expr.Call, ctx) -> tuple:
    rank = len(ctx.type_of(call.args[0]).shape)
    return access.iterating(
        ctx.type_of(call.args[0]).shape,
        (access.identity(rank), access.identity(rank)),
    )


cost.register(TransposeTake)(local_cost)


@autodiff.register(TransposeSummary)
def transpose_summary(call: expr.Call, cotangent: expr.Expr, ctx) -> tuple:
    return (ctx.call("kcp_transpose_bwd_summary", cotangent, call.args[0]),)


@autodiff.register(TransposeTake)
def transpose_take(call: expr.Call, cotangent: expr.Expr, ctx) -> tuple:
    return (ctx.call("reshard", cotangent, layout=SPLIT.layout, storage="gmem"),)


@autodiff.register(TransposeRecur)
def transpose_recur(call: expr.Call, cotangent: expr.Expr, ctx) -> tuple:
    dtype = ctx.type_of(call.args[0]).dtype
    return (
        ctx.call("kcp_transpose_bwd_recur", cotangent, call.args[0], call.args[1], ctx.constant(0, dtype)),
        ctx.call("kcp_transpose_take", cotangent),
    )


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class CPAttention:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                hm = tf.kcp_summary(x)
                hm_all = tf.reshard(hm, layout=GATHERED.layout, storage="gmem")
                recur = tf.kcp_recur(x, hm_all)
                return recur

    @func
    def vjp(do: SPLIT, x: SPLIT, hm_all: GATHERED):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                dhm = tf.kcp_bwd_summary(do, x)
                dhm_all = tf.reshard(dhm, layout=GATHERED.layout, storage="gmem")
                return tf.kcp_bwd_recur(do, x, hm_all, dhm_all)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class SavedViews:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                base = tf.kcp_summary(x)
                left = tf.reshape(base, new_shape=(2,))
                right = tf.reshape(base, new_shape=(2,))
                return tf.kcp_recur(left, x) + tf.kcp_recur(right, x)

    @func
    def vjp(do: SPLIT, left: SPLIT, right: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return 3.0 * do * (left + right)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class ConsumerCPAttention:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                hm = tf.kcp_summary(x)
                hm_all = tf.reshard(hm, layout=GATHERED.layout, storage="gmem")
                recur = tf.kcp_recur(x, hm_all)
                return recur

    @func
    def vjp(do: SPLIT, x: SPLIT, recur: SPLIT, hm_all: GATHERED):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                dhm = tf.kcp_bwd_summary(do, x)
                dhm_all = tf.reshard(dhm, layout=GATHERED.layout, storage="gmem")
                return tf.kcp_bwd_recur(do, x, hm_all, dhm_all)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class TransposeCPAttention:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                hm = tf.kcp_transpose_summary(x)
                hm_all = tf.reshard(hm, layout=GATHERED.layout, storage="gmem")
                return tf.kcp_transpose_recur(x, hm_all)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class Composite:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    cp_attention = CPAttention

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return cp_attention(x)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class TransposeComposite:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    cp_attention = TransposeCPAttention

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return cp_attention(x)


@module(entry="run", target=model.TARGET, topologies=model.TOPOLOGIES, blackbox=True)
class CompressH0:
    @func
    def run(hm_all: GATHERED) -> COMPACT:
        pass


@module(entry="run", target=model.TARGET, topologies=model.TOPOLOGIES, blackbox=True)
class ExpandH0:
    @func
    def run(h0: COMPACT) -> GATHERED:
        pass


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class CompactCPAttention:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    compress_h0 = CompressH0
    expand_h0 = ExpandH0

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                hm = tf.kcp_summary(x)
                hm_all = tf.reshard(hm, layout=GATHERED.layout, storage="gmem")
                recur = tf.kcp_recur(x, hm_all)
                return recur

    @func
    def save(x: SPLIT, hm_all: GATHERED):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return x, compress_h0(hm_all)

    @func
    def vjp(do: SPLIT, x: SPLIT, h0: COMPACT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                hm_rebuilt = expand_h0(h0)
                dhm = tf.kcp_bwd_summary(do, x)
                dhm_all = tf.reshard(dhm, layout=GATHERED.layout, storage="gmem")
                return tf.kcp_bwd_recur(do, x, hm_rebuilt, dhm_all)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class CompactComposite:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    cp_attention = CompactCPAttention

    @func
    def forward(x: SPLIT):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return cp_attention(x)


def training(recompute: str, transpose: bool = False, compact: bool = False):
    """Return one authored forward/backward step on the stage-0 CP participants."""
    source = TransposeComposite if transpose else (CompactComposite if compact else Composite)
    generated_forward, generated_backward = differentiate(
        dataclasses.replace(source, name="Stage0"),
        wrt=("x",),
        recompute=(("Stage0",) if recompute == "layer" else ()),
    )

    @module(entry="step", target=model.TARGET, topologies=model.TOPOLOGIES)
    class Step:
        mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
        forward, backward = generated_forward, generated_backward

        @func
        def step(x: SPLIT, do: SPLIT):
            with mesh:
                with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                    out, saved = forward(x)
                    dx = backward(do, saved)
                    return out, dx

    return Step


__all__ = ["CONFIG", "SPLIT", "GATHERED", "training"]
