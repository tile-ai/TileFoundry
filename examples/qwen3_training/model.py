"""Qwen3-MoE stages as HIR, cut into the fused kernels one configuration runs.

A kernel is a child Module whose call is one kernel launch: its inputs and results are the
values that reach gmem; what it computes inside is the HIR equivalent of that kernel,
not its schedule. FlashAttention wraps a causal GQA ``tf.flash_attention`` leaf Op that
returns ``(o, lse)`` and registers a Module-level ``@autodiff.register`` backward rule
reading only ``lse`` (per-field tuple saving keeps one ``o`` for ``AttnOut`` and one
``lse`` for ``FlashAttentionBwd``, without materializing ``T x T`` scores). The cuts sit
where a configuration communicates, so they change with it: with ``ep > 1`` two
all-to-alls cut the MoE into Router, Experts and Combine; with ``ep == 1`` there is no
exchange and the MoE is one kernel. FSDP gathers sit between kernels; CPAttention owns
the CP gather of K and V and calls the local FlashAttention kernel transparently so its
collectives remain explicit under every recompute choice.

    layer(h):  AttnIn → CPAttention([gather K, V over cp] → FlashAttention) → AttnOut
               → Router → [all-to-all] → Experts → [all-to-all] → Combine    (ep > 1)
               → MoE                                                         (ep == 1)
"""

from __future__ import annotations

import dataclasses

import isl
import torch

from tilefoundry import core as rt_core
from tilefoundry import target as tf_target
from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, evaluator, typeinfer
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry_nvidia import cuda

from .configs import AXES, GPUS, Config, Size

EPS = 1e-6
NEG = -1e30
TARGET = cuda.Target("nvidia.h200_sxm", device_count=GPUS)
TOPOLOGIES = (Topology("gpu", GPUS), Topology("cta", 1))
INNER = AXES[1:]


@expr.register_op(dialect="tf", category="qwen3_training", name="flash_attention")
class FlashAttentionOp(expr.Op):
    """Causal GQA FlashAttention forward leaf Op returning ``(o, lse)``."""

    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="qwen3_training", name="flash_attention_bwd")
class FlashAttentionBwdOp(expr.Op):
    """Causal GQA FlashAttention backward leaf Op returning ``(dq, dk, dv)``."""

    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    lse = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


def _owners_of(ctx) -> tf_target.StorageOwners:
    tgt = getattr(ctx, "target", None)
    return tgt.storage_owners if tgt is not None else TARGET.storage_owners


def _check_fa_inputs(call: expr.Call, ctx, q_ty: types.TensorType, k_ty: types.TensorType, v_ty: types.TensorType):
    for label, ty in (("q", q_ty), ("k", k_ty), ("v", v_ty)):
        if len(ty.shape) != 4:
            ctx.error(call, f"{label} must be rank-4 (B, T, H, D), got {ty.shape}")
        ir_utils.reject_partials(label, ty.layout)
    if k_ty.shape != v_ty.shape:
        ctx.error(call, f"k shape {k_ty.shape} and v shape {v_ty.shape} must match")
    b_q, _, h_q, d_q = q_ty.shape
    b_k, _, h_kv, d_k = k_ty.shape
    if (b_q, d_q) != (b_k, d_k):
        ctx.error(call, f"q (B={b_q}, D={d_q}) and k (B={b_k}, D={d_k}) batch/head_dim must match")
    if not isinstance(h_q, int) or not isinstance(h_kv, int) or h_kv <= 0 or h_q % h_kv != 0:
        ctx.error(call, f"q heads {h_q} must be a positive multiple of kv heads {h_kv}")
    for label, ty in (("k", k_ty), ("v", v_ty)):
        shard = types.shard_layout_of(ty.layout)
        if shard is not None and 1 in types.split_target_axes(shard, ty.shape):
            ctx.error(call, f"{label} sequence axis must be gathered before flash_attention")


def _fa_output_types(q_ty: types.TensorType, owners: tf_target.StorageOwners) -> tuple[types.TensorType, types.TensorType]:
    b, t_q, h, d = q_ty.shape
    o_shape = (b, t_q, h * d)
    lse_shape = (b, h, t_q)
    q_shard = types.shard_layout_of(q_ty.layout)
    if q_shard is None:
        o_layout: object = types.Layout(o_shape)
        lse_layout: object = types.Layout(lse_shape)
    else:
        q_axes = types.split_target_axes(q_shard, q_ty.shape)
        if any(axis in (2, 3) for axis in q_axes):
            raise ValueError(f"flash_attention does not split head or head_dim axes: {q_axes}")
        o_attrs = tuple(
            types.Broadcast() if axis is None else types.Split(axis) for axis in q_axes
        )
        lse_attrs = tuple(
            types.Broadcast() if axis is None else types.Split(2 if axis == 1 else axis)
            for axis in q_axes
        )
        o_layout = ShardLayout.from_logical(
            o_shape, q_shard.mesh, o_attrs, storage=q_ty.storage, owners=owners
        )
        lse_layout = ShardLayout.from_logical(
            lse_shape, q_shard.mesh, lse_attrs, storage=q_ty.storage, owners=owners
        )
    return (
        types.TensorType(o_shape, q_ty.dtype, o_layout, q_ty.storage),
        types.TensorType(lse_shape, expr.DType.f32, lse_layout, q_ty.storage),
    )


def _fa_kv_grad_type(
    q_ty: types.TensorType, kv_ty: types.TensorType, owners: tf_target.StorageOwners
) -> types.TensorType:
    q_shard = types.shard_layout_of(q_ty.layout)
    kv_shard = types.shard_layout_of(kv_ty.layout)
    if kv_shard is None:
        return types.TensorType(kv_ty.shape, kv_ty.dtype, types.Layout(kv_ty.shape), kv_ty.storage)
    kv_axes = types.split_target_axes(kv_shard, kv_ty.shape)
    q_axes = (
        types.split_target_axes(q_shard, q_ty.shape)
        if q_shard is not None and q_shard.mesh == kv_shard.mesh
        else (None,) * len(kv_axes)
    )
    attrs = tuple(
        types.Split(kv_axis)
        if kv_axis is not None
        else (types.Partial("sum") if q_axis is not None else types.Broadcast())
        for q_axis, kv_axis in zip(q_axes, kv_axes, strict=True)
    )
    layout = ShardLayout.from_logical(
        kv_ty.shape, kv_shard.mesh, attrs, storage=kv_ty.storage, owners=owners
    )
    return types.TensorType(kv_ty.shape, kv_ty.dtype, layout, kv_ty.storage)


@typeinfer.register(FlashAttentionOp)
def _(call: expr.Call, ctx) -> types.TupleType:
    q_ty, k_ty, v_ty = (ctx.type_of(arg) for arg in call.args)
    _check_fa_inputs(call, ctx, q_ty, k_ty, v_ty)
    return types.TupleType(_fa_output_types(q_ty, _owners_of(ctx)))


@typeinfer.register(FlashAttentionBwdOp)
def _(call: expr.Call, ctx) -> types.TupleType:
    do_ty, q_ty, k_ty, v_ty, lse_ty = (ctx.type_of(arg) for arg in call.args)
    _check_fa_inputs(call, ctx, q_ty, k_ty, v_ty)
    ir_utils.reject_partials("do", do_ty.layout)
    ir_utils.reject_partials("lse", lse_ty.layout)
    owners = _owners_of(ctx)
    o_ty, expected_lse = _fa_output_types(q_ty, owners)
    if do_ty.shape != o_ty.shape:
        ctx.error(call, f"do shape {do_ty.shape} must match forward o shape {o_ty.shape}")
    if lse_ty.shape != expected_lse.shape:
        ctx.error(call, f"lse shape {lse_ty.shape} must match forward lse shape {expected_lse.shape}")
    dq_ty = types.TensorType(q_ty.shape, q_ty.dtype, autodiff.gradient_layout(q_ty.layout), q_ty.storage)
    return types.TupleType(
        (dq_ty, _fa_kv_grad_type(q_ty, k_ty, owners), _fa_kv_grad_type(q_ty, v_ty, owners))
    )


def _fa_relations(q_ty: types.TensorType, k_ty: types.TensorType, *, backward: bool) -> tuple[access.Relation, ...]:
    b, t_q, h, d = (int(x) for x in q_ty.shape)
    t_k, kv = int(k_ty.shape[1]), int(k_ty.shape[2])
    g = h // kv
    dom = "ib, iq, ik, ikv, ig, id0"
    h_idx = f"{g} * ikv + ig" if g != 1 else "ikv"
    hd_idx = f"{d} * ({h_idx}) + id0"
    m_q = access.Relation(isl.map(f"{{ [{dom}] -> [ib, iq, {h_idx}, id0] }}"))
    m_kv = access.Relation(isl.map(f"{{ [{dom}] -> [ib, ik, ikv, id0] }}"))
    m_o = access.Relation(isl.map(f"{{ [{dom}] -> [ib, iq, {hd_idx}] }}"))
    m_lse = access.Relation(isl.map(f"{{ [{dom}] -> [ib, {h_idx}, iq] }}"))
    extents = (b, t_q, t_k, kv, g, d)
    if not backward:
        return access.iterating(extents, (m_q, m_kv, m_kv, m_o, m_lse))
    return access.iterating(extents, (m_o, m_q, m_kv, m_kv, m_lse, m_q, m_kv, m_kv))


@access.register_relation(FlashAttentionOp)
def _(call: expr.Call, ctx) -> tuple[access.Relation, ...]:
    return _fa_relations(ctx.type_of(call.args[0]), ctx.type_of(call.args[1]), backward=False)


@access.register_relation(FlashAttentionBwdOp)
def _(call: expr.Call, ctx) -> tuple[access.Relation, ...]:
    return _fa_relations(ctx.type_of(call.args[1]), ctx.type_of(call.args[2]), backward=True)


@cost.register(FlashAttentionOp)
def _(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    inputs = cost.input_types(call, ctx)
    output = cost.output_type(call, ctx)
    q_ty = inputs[0]
    t_k = int(ctx.type_of(call.args[1]).shape[1])
    flops = 2 * int(ir_utils.numel(q_ty)) * t_k
    return cost.operation(q_ty.dtype, flops, cost.traffic(inputs, output))


@cost.register(FlashAttentionBwdOp)
def _(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    inputs = cost.input_types(call, ctx)
    output = cost.output_type(call, ctx)
    q_ty = inputs[1]
    t_k = int(ctx.type_of(call.args[2]).shape[1])
    flops = 5 * int(ir_utils.numel(q_ty)) * t_k
    return cost.operation(q_ty.dtype, flops, cost.traffic(inputs, output))


def _query_positions(q_holder: rt_core.ShardTensor, placement, t_q_local: int, device):
    q_shard = types.shard_layout_of(q_holder.type.layout)
    if placement is None or q_shard is None:
        return torch.arange(t_q_local, device=device)
    full = torch.arange(int(q_holder.type.shape[1]), device=device).view(1, -1, 1, 1)
    full = full.expand(tuple(int(x) for x in q_holder.type.shape)).contiguous()
    return q_holder.window(full, q_shard, placement)[0, :, 0, 0]


def _eval_fa_forward(q, k, v, q_pos):
    b, t_q, h, d = q.shape
    t_k, kv = k.shape[1], k.shape[2]
    g = h // kv
    qf = q.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    kf = k.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    vf = v.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * (d**-0.5)
    cols = torch.arange(t_k, device=q.device).unsqueeze(0)
    masked = scores.masked_fill(cols > q_pos.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(masked, dim=-1)
    probs = torch.exp(masked - lse.unsqueeze(-1))
    out = torch.matmul(probs, vf).permute(0, 3, 1, 2, 4).reshape(b, t_q, h * d)
    return out.to(q.dtype), lse.reshape(b, h, t_q).to(torch.float32)


def _eval_fa_backward(do, q, k, v, lse, q_pos):
    b, t_q, h, d = q.shape
    t_k, kv = k.shape[1], k.shape[2]
    g = h // kv
    scale = d**-0.5
    qf = q.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    kf = k.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    vf = v.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    dof = do.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    lsef = lse.float().view(b, kv, g, t_q, 1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    cols = torch.arange(t_k, device=q.device).unsqueeze(0)
    masked = scores.masked_fill(cols > q_pos.unsqueeze(1), float("-inf"))
    probs = torch.exp(masked - lsef)
    out = torch.matmul(probs, vf)
    delta = (out * dof).sum(dim=-1, keepdim=True)
    ds = probs * (torch.matmul(dof, vf.transpose(-1, -2)) - delta)
    dq = (torch.matmul(ds, kf) * scale).permute(0, 3, 1, 2, 4).reshape(b, t_q, h, d)
    dk = (torch.matmul(ds.transpose(-1, -2), qf) * scale).sum(dim=2).permute(0, 2, 1, 3)
    dv = torch.matmul(probs.transpose(-1, -2), dof).sum(dim=2).permute(0, 2, 1, 3)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


@evaluator.register(FlashAttentionOp)
def _(ctx):
    fields = ctx.result_type.fields
    q_h, k_h, v_h = (arg.tensor for arg in ctx.args)
    placements = evaluator.common_placements(q_h, k_h, v_h)
    if not placements:
        qt, kt, vt = q_h.tensor, k_h.tensor, v_h.tensor
        held = _eval_fa_forward(qt, kt, vt, _query_positions(q_h, None, qt.shape[1], qt.device))
    else:
        each = []
        for p in placements:
            qt, kt, vt = q_h.to_local(p), k_h.to_local(p), v_h.to_local(p)
            each.append((p, _eval_fa_forward(qt, kt, vt, _query_positions(q_h, p, qt.shape[1], qt.device))))
        held = tuple(tuple((p, out[i]) for p, out in each) for i in range(len(fields)))
    return evaluator.TupleValue(
        tuple(
            evaluator.TensorValue(rt_core.ShardTensor(field, data))
            for field, data in zip(fields, held, strict=True)
        )
    )


@evaluator.register(FlashAttentionBwdOp)
def _(ctx):
    fields = ctx.result_type.fields
    do_h, q_h, k_h, v_h, lse_h = (arg.tensor for arg in ctx.args)
    placements = evaluator.common_placements(do_h, q_h, k_h, v_h, lse_h)
    if not placements:
        dot, qt, kt, vt, lset = do_h.tensor, q_h.tensor, k_h.tensor, v_h.tensor, lse_h.tensor
        held = _eval_fa_backward(
            dot, qt, kt, vt, lset, _query_positions(q_h, None, qt.shape[1], qt.device)
        )
    else:
        each = []
        for p in placements:
            dot, qt, kt, vt, lset = (
                do_h.to_local(p),
                q_h.to_local(p),
                k_h.to_local(p),
                v_h.to_local(p),
                lse_h.to_local(p),
            )
            each.append(
                (p, _eval_fa_backward(dot, qt, kt, vt, lset, _query_positions(q_h, p, qt.shape[1], qt.device)))
            )
        held = tuple(tuple((p, out[i]) for p, out in each) for i in range(len(fields)))
    return evaluator.TupleValue(
        tuple(
            evaluator.TensorValue(rt_core.ShardTensor(field, data))
            for field, data in zip(fields, held, strict=True)
        )
    )


def _flash_attention_rule(call: expr.Call, cotangent, ctx: autodiff.Context) -> tuple:
    """Module-level VJP rule for FlashAttention: reads only ``lse`` (field 1) from forward."""
    q, k, v = call.args
    do = cotangent[0]
    if do is None:
        return (None, None, None)
    lse = ctx.call("tuple_get_item", call, ctx.constant(1))
    grads = ctx.call("flash_attention_bwd", do, q, k, v, lse)
    return tuple(ctx.call("tuple_get_item", grads, ctx.constant(i)) for i in range(3))


def register_flash_attention(flash_module):
    """Register the FlashAttention backward rule on *flash_module* if not yet registered."""
    if not autodiff.registry.has(flash_module):
        autodiff.register(flash_module)(_flash_attention_rule)
    return flash_module


def mesh_of(config: Config):
    return Mesh((TOPOLOGIES[0],), Layout(tuple(config.size_of(axis) for axis in AXES)), AXES)


def placed(config: Config, s: int, shape, split=None, dtype=DType.f32):
    """*shape* on stage *s*; *split* maps a dim to the axes that split it, major first.

    An axis of size 1 splits nothing, so it is left out: the layout is the one a
    configuration without that axis would write.
    """
    split = {
        dim: tuple(a for a in axes if config.size_of(a) > 1) for dim, axes in (split or {}).items()
    }
    attrs = []
    for axis in AXES:
        dims = [dim for dim, axes in split.items() if axis in axes]
        attrs.append(Split(dims[0]) if dims else Broadcast())
    layout = ShardLayout.from_logical(
        shape, mesh_of(config)[s], tuple(attrs), storage="gmem", owners=TARGET.storage_owners
    )
    return TensorType(shape, dtype, layout, "gmem")


@dataclasses.dataclass(frozen=True)
class Shapes:
    """Every type of stage *s*: activations, gathered weights, sharded weights."""

    config: Config
    size: Size
    s: int

    @property
    def dims(self):
        c, z = self.config, self.size
        local = z.tokens // c.cp
        return dict(
            B=c.data * c.ep,
            T=z.tokens,
            C=z.hidden,
            H=z.q_heads,
            KV=z.kv_heads,
            D=z.head_dim,
            G=z.q_heads // z.kv_heads,
            E=z.experts,
            K=z.top_k,
            F=z.expert_hidden,
            V=z.vocab,
            L=z.layers // c.pp,
            DA=c.data,
            EP=c.ep,
            CP=c.cp,
            NL=local,
            CAP=local * z.top_k // z.experts,
            EL=z.experts // c.ep,
        )

    def types(self):
        c, s = self.config, self.s
        d = self.dims
        B, T, C, H, KV, D = d["B"], d["T"], d["C"], d["H"], d["KV"], d["D"]
        E, F, V, L = d["E"], d["F"], d["V"], d["L"]
        DA, EP, CP, CAP, EL = d["DA"], d["EP"], d["CP"], d["CAP"], d["EL"]
        tokens = {0: ("data", "ep"), 1: ("cp",)}
        dense = c.dense

        def on(shape, split=None, dtype=DType.f32):
            return placed(c, s, shape, split, dtype)

        def weight(shape, split, kept=None):
            """The gathered weight (still split by *kept*), the stored shard, the stacked shards."""
            stacked = {dim + 1: axes for dim, axes in split.items()}
            return on(shape, kept), on(shape, split), on((L,) + shape, stacked)

        t = dict(
            Hid=on((B, T, C), tokens),
            Q=on((B, T, H, D), tokens),
            KVt=on((B, T, KV, D), tokens),
            KVall=on((B, T, KV, D), {0: ("data", "ep")}),
            O=on((B, T, H * D), tokens),
            LSE=on((B, H, T), {0: ("data", "ep"), 2: ("cp",)}),
            Cos=on((T, D)),
            Pos=on((T,), {0: ("cp",)}, DType.i32),
            Rows=on((T,), {0: ("cp",)}, DType.i64),
            Cols=on((T,), None, DType.i64),
            Slots=on((E * CAP,), None, DType.i64),
            Route=on((E * CAP,), None, DType.i64),
            Sent=on((DA, EP, CP, EP, EL * CAP, C), {0: ("data",), 1: ("ep",), 2: ("cp",)}),
            Recv=on((DA, EP, CP, EP, EL * CAP, C), {0: ("data",), 2: ("cp",), 3: ("ep",)}),
            Gate=on((DA, EP, CP, E * CAP), {0: ("data",), 1: ("ep",), 2: ("cp",)}),
            Ids=on((B * T,), None, DType.i32),
            Targets=on((B, T), tokens, DType.i64),
            Vocab=on((V,), None, DType.i64),
        )
        experts = {0: ("ep",)}
        for name, shape, split, kept in (
            ("Norm", (C,), {0: dense}, None),
            ("QNorm", (D,), {0: dense}, None),
            ("Wq", (H * D, C), {0: dense}, None),
            ("Wk", (KV * D, C), {0: dense}, None),
            ("Wo", (C, H * D), {0: dense}, None),
            ("Wr", (E, C), {0: dense}, None),
            ("Wg", (E, F, C), {**experts, 1: c.expert}, experts),
            ("Wd", (E, C, F), {**experts, 2: c.expert}, experts),
            ("Table", (V, C), {0: dense}, None),
        ):
            t[name + "F"], t[name], t[name + "S"] = weight(shape, split, kept)
        return t


def build_kernels(config: Config, size: Size, s: int) -> dict:
    """The fused kernels of stage *s*, named ``<Kernel><s>``."""
    d = Shapes(config, size, s).dims
    t = Shapes(config, size, s).types()
    B, T, C, H, KV, D, G = d["B"], d["T"], d["C"], d["H"], d["KV"], d["D"], d["G"]
    E, K, F, V = d["E"], d["K"], d["F"], d["V"]
    DA, EP, CP, NL, CAP, EL = d["DA"], d["EP"], d["CP"], d["NL"], d["CAP"], d["EL"]
    Hid, Q, KVt, KVall, O = t["Hid"], t["Q"], t["KVt"], t["KVall"], t["O"]
    Cos, Pos, Rows, Cols, Slots, Route = (
        t["Cos"],
        t["Pos"],
        t["Rows"],
        t["Cols"],
        t["Slots"],
        t["Route"],
    )
    Sent, Recv, Gate, Ids, Targets, Vocab = (
        t["Sent"],
        t["Recv"],
        t["Gate"],
        t["Ids"],
        t["Targets"],
        t["Vocab"],
    )
    NormF, QNormF, WqF, WkF, WoF, WrF = (
        t["NormF"],
        t["QNormF"],
        t["WqF"],
        t["WkF"],
        t["WoF"],
        t["WrF"],
    )
    WgF, WdF, TableF = t["WgF"], t["WdF"], t["TableF"]
    scale = D**-0.5
    pp, data, ep, cp = config.pp, config.data, config.ep, config.cp

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class AttnIn:
        """RMSNorm, the Q/K/V projections, the per-head Q and K norms, and RoPE."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(
            h: Hid,
            wn: NormF,
            wq: WqF,
            wk: WkF,
            wv: WkF,
            gq: QNormF,
            gk: QNormF,
            cos: Cos,
            sin: Cos,
            pos: Pos,
        ):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    x = tf.rms_norm(h, wn, eps=EPS)
                    q = tf.rms_norm(
                        tf.reshape(tf.matmul(x, wq, b_layout="NK"), new_shape=(B, T, H, D)),
                        gq,
                        eps=EPS,
                    )
                    k = tf.rms_norm(
                        tf.reshape(tf.matmul(x, wk, b_layout="NK"), new_shape=(B, T, KV, D)),
                        gk,
                        eps=EPS,
                    )
                    v = tf.reshape(tf.matmul(x, wv, b_layout="NK"), new_shape=(B, T, KV, D))
                    rq, rk = tf.rope(q, k, cos, sin, pos)
                    return (
                        tf.reshard(rq, layout=Q.layout, storage="gmem"),
                        tf.reshard(rk, layout=KVt.layout, storage="gmem"),
                        tf.reshard(v, layout=KVt.layout, storage="gmem"),
                    )

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class FlashAttention:
        """Causal GQA FlashAttention over gathered K and V; returns ``(o, lse)``.

        Scores never reach gmem. A Module-level ``@autodiff.register`` rule differentiates
        calls to this kernel directly via ``tf.flash_attention_bwd``, reading only ``lse``
        (tuple field 1) so per-field tuple saving keeps one ``lse`` alongside ``Layer``'s
        single saved copy of ``o``.
        """

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(q: Q, k: KVall, v: KVall):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    return tf.flash_attention(q, k, v)

    FlashAttention = register_flash_attention(
        dataclasses.replace(FlashAttention, name=f"FlashAttention{s}")
    )

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class CPAttention:
        """The context-parallel K/V exchange and the attention kernel at one boundary."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
        attention = FlashAttention

        @func
        def forward(q: Q, k: KVt, v: KVt):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    k_all = tf.reshard(k, layout=KVall.layout, storage="gmem")
                    v_all = tf.reshard(v, layout=KVall.layout, storage="gmem")
                    o, _ = attention(q, k_all, v_all)
                    return o

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class AttnOut:
        """The output projection, the residual add, and the MoE's RMSNorm."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(o: O, h: Hid, wo: WoF, wn: NormF):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    h1 = h + tf.matmul(o, wo, b_layout="NK")
                    return h1, tf.reshard(
                        tf.rms_norm(h1, wn, eps=EPS), layout=Hid.layout, storage="gmem"
                    )

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class Router:
        """Router logits, softmax, top-k, the normalized gate of each slot, and the permute.

        Which local token fills each slot is the step's input ``route`` (fixed
        capacity, the same on every unit); the gate of a slot is its token's
        probability for the slot's expert over the sum of that token's top-k.
        """

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(x: Hid, wr: WrF, route: Route):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    tokens = tf.reshape(x, new_shape=(DA, EP, CP, NL, C))
                    probs = tf.softmax(tf.matmul(tokens, wr, b_layout="NK"), axis=-1)
                    top, _ = tf.topk(probs, k=K, axis=-1)
                    total = tf.reduce(top, axes=(4,), kind=ReduceKind.SUM, keepdim=False)
                    slot = route * E + tf.floor_div(tf.arange(type=Slots), CAP)
                    chosen = tf.index_select(
                        tf.reshape(probs, new_shape=(DA, EP, CP, NL * E)), slot, dim=3
                    )
                    gate = chosen / tf.index_select(total, route, dim=3)
                    sent = tf.reshape(
                        tf.index_select(tokens, route, dim=3),
                        new_shape=(DA, EP, CP, EP, EL * CAP, C),
                    )
                    return tf.reshard(sent, layout=Sent.layout, storage="gmem"), tf.reshard(
                        gate, layout=Gate.layout, storage="gmem"
                    )

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class Experts:
        """Each local expert's SwiGLU MLP over the slots every ep source sent it."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(x: Recv, wg: WgF, wu: WgF, wd: WdF):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    grouped = tf.transpose(
                        tf.reshape(x, new_shape=(DA, EP, CP, EP, EL, CAP, C)),
                        perm=(3, 4, 0, 2, 1, 5, 6),
                    )
                    rows = tf.reshape(grouped, new_shape=(EP, EL, DA, CP, EP * CAP, C))
                    wg_view = tf.reshape(wg, new_shape=(EP, EL, 1, 1, F, C))
                    wu_view = tf.reshape(wu, new_shape=(EP, EL, 1, 1, F, C))
                    wd_view = tf.reshape(wd, new_shape=(EP, EL, 1, 1, C, F))
                    g = tf.matmul(rows, wg_view, b_layout="NK")
                    u = tf.matmul(rows, wu_view, b_layout="NK")
                    y = tf.matmul(tf.silu(g) * u, wd_view, b_layout="NK")
                    back = tf.transpose(
                        tf.reshape(y, new_shape=(EP, EL, DA, CP, EP, CAP, C)),
                        perm=(2, 4, 3, 0, 1, 5, 6),
                    )
                    return tf.reshard(
                        tf.reshape(back, new_shape=(DA, EP, CP, EP, EL * CAP, C)),
                        layout=Recv.layout,
                        storage="gmem",
                    )

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class Combine:
        """Each slot's output times its gate, added back to its token with the residual."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(y: Sent, gate: Gate, route: Route, h: Hid):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    weighted = tf.reshape(y, new_shape=(DA, EP, CP, E * CAP, C)) * tf.reshape(
                        gate, new_shape=(DA, EP, CP, E * CAP, 1)
                    )
                    out = tf.index_add(
                        tf.reshape(h, new_shape=(DA, EP, CP, NL, C)), route, weighted, dim=3
                    )
                    return tf.reshard(
                        tf.reshape(out, new_shape=(B, T, C)), layout=Hid.layout, storage="gmem"
                    )

    CPAttention = dataclasses.replace(CPAttention, name=f"CPAttention{s}")

    AttnIn, AttnOut, Router, Experts, Combine = (
        dataclasses.replace(kernel, name=f"{kernel.name}{s}")
        for kernel in (AttnIn, AttnOut, Router, Experts, Combine)
    )

    moe = None
    if ep == 1:

        @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
        class MoE:
            """With ``ep == 1`` nothing is exchanged: router, experts and combine are one kernel."""

            mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
            router, experts, combine = Router, Experts, Combine

            @func
            def forward(x: Hid, h: Hid, wr: WrF, wg: WgF, wu: WgF, wd: WdF, route: Route):
                with mesh:
                    with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                        sent, gate = router(x, wr, route)
                        return combine(experts(sent, wg, wu, wd), gate, route, h)

        moe = dataclasses.replace(MoE, name=f"MoE{s}")

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class Embed:
        """Every unit looks up the whole stage's token ids, then keeps its own slice (D57)."""

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(ids: Ids, table: TableF):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    rows = tf.reshape(tf.index_select(table, ids, dim=0), new_shape=(B, T, C))
                    return tf.reshard(rows, layout=Hid.layout, storage="gmem")

    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class Head:
        """Final RMSNorm, LM head and cross-entropy; one fused kernel that never stores logits.

        The stage always recomputes this kernel. The loss is each unit's sum over its own
        tokens; the step does not average it.
        """

        mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)

        @func
        def forward(h: Hid, wn: NormF, head: TableF, targets: Targets):
            with mesh:
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    probs = tf.softmax(
                        tf.matmul(tf.rms_norm(h, wn, eps=EPS), head, b_layout="NK"), axis=-1
                    )
                    vocab = tf.reshape(tf.arange(type=Vocab), new_shape=(1, 1, V))
                    hit = tf.cast(tf.cmp_eq(tf.reshape(targets, new_shape=(B, T, 1)), vocab), "f32")
                    picked = tf.reduce(probs * hit, axes=(2,), kind=ReduceKind.SUM, keepdim=False)
                    return tf.reduce(
                        tf.neg(tf.log(picked)), axes=(0, 1), kind=ReduceKind.SUM, keepdim=False
                    )

    named = {
        kernel.name.rstrip("0123456789"): kernel
        for kernel in (AttnIn, FlashAttention, CPAttention, AttnOut, Router, Experts, Combine)
    }
    for kernel in (Embed, Head):
        named[kernel.name] = dataclasses.replace(kernel, name=f"{kernel.name}{s}")
    if moe is not None:
        named["MoE"] = moe
    return named


def build_stage(config: Config, size: Size, s: int):
    """The forward Module of stage *s*: ``Stage<s>``, with ``Layer<s>`` and its kernels."""
    size.check(config)
    shapes = Shapes(config, size, s)
    d, t = shapes.dims, shapes.types()
    kernels = build_kernels(config, size, s)
    L = d["L"]
    Hid, KVall, Recv, Sent, Cos, Pos, Route = (
        t[k] for k in ("Hid", "KVall", "Recv", "Sent", "Cos", "Pos", "Route")
    )
    Ids, Targets = t["Ids"], t["Targets"]
    NormF, QNormF, WqF, WkF, WoF, WrF, WgF, WdF, TableF = (
        t[k] for k in ("NormF", "QNormF", "WqF", "WkF", "WoF", "WrF", "WgF", "WdF", "TableF")
    )
    Norm, QNorm, Wq, Wk, Wo, Wr, Wg, Wd, Table = (
        t[k] for k in ("Norm", "QNorm", "Wq", "Wk", "Wo", "Wr", "Wg", "Wd", "Table")
    )
    NormS, QNormS, WqS, WkS, WoS, WrS, WgS, WdS = (
        t[k] for k in ("NormS", "QNormS", "WqS", "WkS", "WoS", "WrS", "WgS", "WdS")
    )
    C, H, KV, D, E, F = d["C"], d["H"], d["KV"], d["D"], d["E"], d["F"]
    pp, data, ep, cp = config.pp, config.data, config.ep, config.cp
    first = s == 0

    if ep > 1:

        @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
        class Layer:
            mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
            attn_in, cp_attention, attn_out = (
                kernels["AttnIn"],
                kernels["CPAttention"],
                kernels["AttnOut"],
            )
            router, experts, combine = kernels["Router"], kernels["Experts"], kernels["Combine"]

            @func
            def forward(
                h: Hid,
                wn1: Norm,
                wq: Wq,
                wk: Wk,
                wv: Wk,
                gq: QNorm,
                gk: QNorm,
                wo: Wo,
                wn2: Norm,
                wr: Wr,
                wg: Wg,
                wu: Wg,
                wd: Wd,
                cos: Cos,
                sin: Cos,
                pos: Pos,
                route: Route,
            ):
                with mesh:
                    with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                        wn1_full = tf.reshard(wn1, layout=NormF.layout, storage="gmem")
                        wq_full = tf.reshard(wq, layout=WqF.layout, storage="gmem")
                        wk_full = tf.reshard(wk, layout=WkF.layout, storage="gmem")
                        wv_full = tf.reshard(wv, layout=WkF.layout, storage="gmem")
                        gq_full = tf.reshard(gq, layout=QNormF.layout, storage="gmem")
                        gk_full = tf.reshard(gk, layout=QNormF.layout, storage="gmem")
                        q, k, v = attn_in(
                            h, wn1_full, wq_full, wk_full, wv_full, gq_full, gk_full, cos, sin, pos
                        )
                        o = cp_attention(q, k, v)
                        wo_full = tf.reshard(wo, layout=WoF.layout, storage="gmem")
                        wn2_full = tf.reshard(wn2, layout=NormF.layout, storage="gmem")
                        h1, x = attn_out(o, h, wo_full, wn2_full)
                        wr_full = tf.reshard(wr, layout=WrF.layout, storage="gmem")
                        sent, gate = router(x, wr_full, route)
                        received = tf.reshard(sent, layout=Recv.layout, storage="gmem")
                        wg_full = tf.reshard(wg, layout=WgF.layout, storage="gmem")
                        wu_full = tf.reshard(wu, layout=WgF.layout, storage="gmem")
                        wd_full = tf.reshard(wd, layout=WdF.layout, storage="gmem")
                        y = experts(received, wg_full, wu_full, wd_full)
                        returned = tf.reshard(y, layout=Sent.layout, storage="gmem")
                        return combine(returned, gate, route, h1)
    else:

        @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
        class Layer:
            mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
            attn_in, cp_attention, attn_out, moe = (
                kernels["AttnIn"],
                kernels["CPAttention"],
                kernels["AttnOut"],
                kernels["MoE"],
            )

            @func
            def forward(
                h: Hid,
                wn1: Norm,
                wq: Wq,
                wk: Wk,
                wv: Wk,
                gq: QNorm,
                gk: QNorm,
                wo: Wo,
                wn2: Norm,
                wr: Wr,
                wg: Wg,
                wu: Wg,
                wd: Wd,
                cos: Cos,
                sin: Cos,
                pos: Pos,
                route: Route,
            ):
                with mesh:
                    with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                        wn1_full = tf.reshard(wn1, layout=NormF.layout, storage="gmem")
                        wq_full = tf.reshard(wq, layout=WqF.layout, storage="gmem")
                        wk_full = tf.reshard(wk, layout=WkF.layout, storage="gmem")
                        wv_full = tf.reshard(wv, layout=WkF.layout, storage="gmem")
                        gq_full = tf.reshard(gq, layout=QNormF.layout, storage="gmem")
                        gk_full = tf.reshard(gk, layout=QNormF.layout, storage="gmem")
                        q, k, v = attn_in(
                            h, wn1_full, wq_full, wk_full, wv_full, gq_full, gk_full, cos, sin, pos
                        )
                        o = cp_attention(q, k, v)
                        wo_full = tf.reshard(wo, layout=WoF.layout, storage="gmem")
                        wn2_full = tf.reshard(wn2, layout=NormF.layout, storage="gmem")
                        h1, x = attn_out(o, h, wo_full, wn2_full)
                        wr_full = tf.reshard(wr, layout=WrF.layout, storage="gmem")
                        wg_full = tf.reshard(wg, layout=WgF.layout, storage="gmem")
                        wu_full = tf.reshard(wu, layout=WgF.layout, storage="gmem")
                        wd_full = tf.reshard(wd, layout=WdF.layout, storage="gmem")
                        return moe(x, h1, wr_full, wg_full, wu_full, wd_full, route)

    Layer = dataclasses.replace(Layer, name=f"Layer{s}")

    if first:

        @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
        class Stage:
            mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
            layers = ModuleList(Layer, L)
            embed = kernels["Embed"]

            @func
            def forward(
                ids: Ids,
                table: Table,
                wn1: NormS,
                wq: WqS,
                wk: WkS,
                wv: WkS,
                gq: QNormS,
                gk: QNormS,
                wo: WoS,
                wn2: NormS,
                wr: WrS,
                wg: WgS,
                wu: WgS,
                wd: WdS,
                cos: Cos,
                sin: Cos,
                pos: Pos,
                route: Route,
            ):
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    h = embed(ids, tf.reshard(table, layout=TableF.layout, storage="gmem"))
                    for t in range(L):
                        i = tf.reshape(t, new_shape=(1,))
                        h = layers[t](
                            h,
                            tf.reshard(
                                tf.reshape(tf.index_select(wn1, i, dim=0), new_shape=(C,)),
                                layout=Norm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wq, i, dim=0), new_shape=(H * D, C)),
                                layout=Wq.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wk, i, dim=0), new_shape=(KV * D, C)),
                                layout=Wk.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wv, i, dim=0), new_shape=(KV * D, C)),
                                layout=Wk.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(gq, i, dim=0), new_shape=(D,)),
                                layout=QNorm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(gk, i, dim=0), new_shape=(D,)),
                                layout=QNorm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wo, i, dim=0), new_shape=(C, H * D)),
                                layout=Wo.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wn2, i, dim=0), new_shape=(C,)),
                                layout=Norm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wr, i, dim=0), new_shape=(E, C)),
                                layout=Wr.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wg, i, dim=0), new_shape=(E, F, C)),
                                layout=Wg.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wu, i, dim=0), new_shape=(E, F, C)),
                                layout=Wg.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wd, i, dim=0), new_shape=(E, C, F)),
                                layout=Wd.layout,
                                storage="gmem",
                            ),
                            cos,
                            sin,
                            pos,
                            route,
                        )
                    return h
    else:

        @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
        class Stage:
            mesh = Mesh(("gpu",), (pp, data, ep, cp), names=AXES)
            layers = ModuleList(Layer, L)
            loss = kernels["Head"]

            @func
            def forward(
                h: Hid,
                wn1: NormS,
                wq: WqS,
                wk: WkS,
                wv: WkS,
                gq: QNormS,
                gk: QNormS,
                wo: WoS,
                wn2: NormS,
                wr: WrS,
                wg: WgS,
                wu: WgS,
                wd: WdS,
                cos: Cos,
                sin: Cos,
                pos: Pos,
                route: Route,
                norm: Norm,
                lm_head: Table,
                targets: Targets,
            ):
                with Mesh(mesh[s], layout=(data, ep, cp), names=INNER) as _stage:
                    for t in range(L):
                        i = tf.reshape(t, new_shape=(1,))
                        h = layers[t](
                            h,
                            tf.reshard(
                                tf.reshape(tf.index_select(wn1, i, dim=0), new_shape=(C,)),
                                layout=Norm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wq, i, dim=0), new_shape=(H * D, C)),
                                layout=Wq.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wk, i, dim=0), new_shape=(KV * D, C)),
                                layout=Wk.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wv, i, dim=0), new_shape=(KV * D, C)),
                                layout=Wk.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(gq, i, dim=0), new_shape=(D,)),
                                layout=QNorm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(gk, i, dim=0), new_shape=(D,)),
                                layout=QNorm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wo, i, dim=0), new_shape=(C, H * D)),
                                layout=Wo.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wn2, i, dim=0), new_shape=(C,)),
                                layout=Norm.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wr, i, dim=0), new_shape=(E, C)),
                                layout=Wr.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wg, i, dim=0), new_shape=(E, F, C)),
                                layout=Wg.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wu, i, dim=0), new_shape=(E, F, C)),
                                layout=Wg.layout,
                                storage="gmem",
                            ),
                            tf.reshard(
                                tf.reshape(tf.index_select(wd, i, dim=0), new_shape=(E, C, F)),
                                layout=Wd.layout,
                                storage="gmem",
                            ),
                            cos,
                            sin,
                            pos,
                            route,
                        )
                    norm_full = tf.reshard(norm, layout=NormF.layout, storage="gmem")
                    head_full = tf.reshard(lm_head, layout=TableF.layout, storage="gmem")
                    return loss(h, norm_full, head_full, targets)

    return dataclasses.replace(Stage, name=f"Stage{s}")
