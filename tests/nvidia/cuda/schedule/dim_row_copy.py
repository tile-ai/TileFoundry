# RUN: tilefoundry schedule finalize %s %t.bound.py --dim=rows=128 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# RUN: as_script %t.bound.py | filecheck %s --check-prefix=BOUND
# RUN: not tilefoundry schedule finalize %s %t.unbound.py 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: not diff %t.unbound.py %t.unbound.py
# CLIQUIET-NOT: {{.+}}
# BOUND: out: Tensor[(128,),
# UNBOUND: schedule finalize
# UNBOUND: bind it with --dim

# RUN: roundtrip %s:RowCopy

"""Finalize an explicitly scheduled copy after binding its row extent."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = DimVar("rows", 1, 256)


@module(
    entry="copy_rows",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class RowCopy:
    @func
    def copy_rows(x: Tensor[(ROWS,), "f32"]) -> Tensor[(ROWS,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                dst = tf.empty(Tensor[(ROWS,), "f32", (ROWS,), "rmem"])
                return tf.schedule((x, dst), op=T.copy())
