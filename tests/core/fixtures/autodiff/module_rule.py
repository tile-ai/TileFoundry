"""A Module with an autodiff rule: one call, a loop, a ModuleList, and a copied element."""

from __future__ import annotations

from tests.core.autodiff._kcp_ops import MESH, SPLIT, TARGET, TOPOLOGIES
from tilefoundry.dsl import *
from tilefoundry.interfaces import autodiff
from tilefoundry.ir import expr


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class Kcp:
    mesh = MESH

    @func
    def forward(x: SPLIT):
        with mesh:
            hm = tf.mr_kcp_summary(x)
            hm_all = tf.reshard(hm, layout=(2, 4), storage="gmem")
            o = tf.mr_kcp_recur(x, hm_all)
            return o, tf.mr_kcp_compact(hm_all)


@autodiff.register(Kcp)
def kcp_rule(call: expr.Call, cotangent, ctx: autodiff.Context) -> tuple:
    (x,) = call.args
    do = cotangent[0]
    if do is None:
        return (None,)
    h0 = ctx.call("tuple_get_item", call, ctx.constant(1))
    dhm = ctx.call("mr_kcp_bwd_summary", do, x)
    dhm_all = ctx.call("reshard", dhm, layout=Layout((1, 4)), storage="gmem")
    return (ctx.call("mr_kcp_bwd_recur", do, x, h0, dhm_all),)


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class KcpBlock:
    mesh = MESH
    kcp = Kcp

    @func
    def forward(x: SPLIT, w: SPLIT):
        with mesh:
            h = x * w
            o, _ = kcp(h)
            return o + x


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class KcpLoop:
    mesh = MESH
    kcp = Kcp

    @func
    def forward(x: SPLIT):
        with mesh:
            h = x
            for _ in range(2):
                o, _ = kcp(h)
                h = o
            return h


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class KcpList:
    mesh = MESH
    kcps = ModuleList(Kcp, 2)

    @func
    def forward(x: SPLIT):
        with mesh:
            h = x
            for t in range(2):
                o, _ = kcps[t](h)
                h = o
            return h


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class KcpStack:
    mesh = MESH
    layers = ModuleList(KcpBlock, 2)

    @func
    def forward(x: SPLIT, w: SPLIT):
        with mesh:
            h = x
            for t in range(2):
                h = layers[t](h, w)
            return h
