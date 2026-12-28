# RUN: gradients %s:KcpBlock --wrt x,w --details | filecheck %s --check-prefix=CASE41 --match-full-lines
# RUN: tilefoundry autodiff %s:KcpBlock %t.case41.py --wrt x,w
# RUN: roundtrip %t.case41.py:KcpBlockForward
# RUN: roundtrip %t.case41.py:KcpBlockBackward
# RUN: as_script %t.case41.py:KcpBlockForward %t.case41.py:KcpBlockBackward > %t.printed
# RUN: diff %t.case41.py %t.printed
# RUN: gradients %s:KcpBlock --wrt x,w --recompute KcpBlock --details | filecheck %s --check-prefix=CASE42 --match-full-lines
# RUN: tilefoundry autodiff %s:KcpBlock %t.case42.py --wrt x,w --recompute KcpBlock
# RUN: roundtrip %t.case42.py:KcpBlockForward
# RUN: roundtrip %t.case42.py:KcpBlockBackward
# RUN: as_script %t.case42.py:KcpBlockForward %t.case42.py:KcpBlockBackward > %t.printed
# RUN: diff %t.case42.py %t.printed
# RUN: gradients %s:KcpList --wrt x --details | filecheck %s --check-prefix=CASE43 --match-full-lines
# RUN: tilefoundry autodiff %s:KcpList %t.case43.py --wrt x
# RUN: roundtrip %t.case43.py:KcpListForward
# RUN: roundtrip %t.case43.py:KcpListBackward
# RUN: as_script %t.case43.py:KcpListForward %t.case43.py:KcpListBackward > %t.printed
# RUN: diff %t.case43.py %t.printed
# RUN: gradients %s:KcpLoop --wrt x --details | filecheck %s --check-prefix=CASE44 --match-full-lines
# RUN: tilefoundry autodiff %s:KcpLoop %t.case44.py --wrt x
# RUN: roundtrip %t.case44.py:KcpLoopForward
# RUN: roundtrip %t.case44.py:KcpLoopBackward
# RUN: as_script %t.case44.py:KcpLoopForward %t.case44.py:KcpLoopBackward > %t.printed
# RUN: diff %t.case44.py %t.printed
# RUN: gradients %s:KcpStack --wrt x,w --recompute KcpStack.layers.1:h --details | filecheck %s --check-prefix=CASE45 --match-full-lines
# RUN: tilefoundry autodiff %s:KcpStack %t.case45.py --wrt x,w --recompute KcpStack.layers.1:h
# RUN: as_script %t.case45.py:KcpStackForward
# RUN: as_script %t.case45.py:KcpStackBackward
# RUN: not tilefoundry autodiff %s:KcpBlock --wrt x --recompute Kcp:hm 2>&1 | filecheck %s --check-prefix=REFUSED33
# RUN: not tilefoundry autodiff %s:KcpBlock --wrt x --recompute KcpBlock.kcp 2>&1 | filecheck %s --check-prefix=REFUSED34

# CASE41: reshards length = 1
# CASE41: reshards[0] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
# CASE41: saved keys = ["h", "kcp[1]", "w", "x"]
# CASE41: saved.h.shape length = 2
# CASE41: saved.h.shape[0] = 8
# CASE41: saved.h.shape[1] = 4
# CASE41: saved["kcp[1]"].shape length = 2
# CASE41: saved["kcp[1]"].shape[0] = 1
# CASE41: saved["kcp[1]"].shape[1] = 4
# CASE41: saved.w.shape length = 2
# CASE41: saved.w.shape[0] = 8
# CASE41: saved.w.shape[1] = 4
# CASE41: saved.x.shape length = 2
# CASE41: saved.x.shape[0] = 8
# CASE41: saved.x.shape[1] = 4
# CASE41: slots keys = ["kcp"]
# CASE41: slots.kcp length = 1
# CASE41: slots.kcp[0] = "Kcp"

# CASE42: reshards length = 1
# CASE42: reshards[0] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
# CASE42: saved keys = ["kcp[1]", "w", "x"]
# CASE42: saved["kcp[1]"].shape length = 2
# CASE42: saved["kcp[1]"].shape[0] = 1
# CASE42: saved["kcp[1]"].shape[1] = 4
# CASE42: saved.w.shape length = 2
# CASE42: saved.w.shape[0] = 8
# CASE42: saved.w.shape[1] = 4
# CASE42: saved.x.shape length = 2
# CASE42: saved.x.shape[0] = 8
# CASE42: saved.x.shape[1] = 4
# CASE42: slots keys = ["kcp"]
# CASE42: slots.kcp length = 1
# CASE42: slots.kcp[0] = "Kcp"

# CASE43: loops = 1
# CASE43: reshards length = 1
# CASE43: reshards[0] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
# CASE43: saved keys = ["h", "kcps.*[1]"]
# CASE43: saved.h.shape length = 3
# CASE43: saved.h.shape[0] = 2
# CASE43: saved.h.shape[1] = 8
# CASE43: saved.h.shape[2] = 4
# CASE43: saved["kcps.*[1]"].shape length = 3
# CASE43: saved["kcps.*[1]"].shape[0] = 2
# CASE43: saved["kcps.*[1]"].shape[1] = 1
# CASE43: saved["kcps.*[1]"].shape[2] = 4
# CASE43: slots keys = ["kcps"]
# CASE43: slots.kcps length = 2
# CASE43: slots.kcps[0] = "Kcp"
# CASE43: slots.kcps[1] = "Kcp"

# CASE44: loops = 1
# CASE44: reshards length = 1
# CASE44: reshards[0] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
# CASE44: saved keys = ["h", "kcp[1]"]
# CASE44: saved.h.shape length = 3
# CASE44: saved.h.shape[0] = 2
# CASE44: saved.h.shape[1] = 8
# CASE44: saved.h.shape[2] = 4
# CASE44: saved["kcp[1]"].shape length = 3
# CASE44: saved["kcp[1]"].shape[0] = 2
# CASE44: saved["kcp[1]"].shape[1] = 1
# CASE44: saved["kcp[1]"].shape[2] = 4
# CASE44: slots keys = ["kcp"]
# CASE44: slots.kcp length = 1
# CASE44: slots.kcp[0] = "Kcp"

# CASE45: loops = 2
# CASE45: reshards[{{[0-9]+}}] = "(Partial(reduction='sum'),) -> (Broadcast(),)"
# CASE45: slots keys = ["layers_0", "layers_1"]
# CASE45: slots.layers_0 length = 1
# CASE45: slots.layers_0[0] = "KcpBlockForward"
# CASE45: slots.layers_1 length = 1
# CASE45: slots.layers_1[0] = "KcpBlock_1Forward"

# REFUSED33: {{^}}tilefoundry: error: {{.*}}'Kcp' has an autodiff rule; differentiate does not enter it

# REFUSED34: {{^}}tilefoundry: error: {{.*}}'Kcp' has an autodiff rule; differentiate does not enter it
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
