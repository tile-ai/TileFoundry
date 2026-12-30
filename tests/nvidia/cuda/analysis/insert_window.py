# RUN: roundtrip %s:SplitAxis
# RUN: tilefoundry analyze %s:SplitAxis %t.split.json --memory --json
# RUN: json_facts %t.split.json --key /functions/0/calls/2/memory | filecheck %s --check-prefix=SPLIT --match-full-lines
# RUN: tilefoundry analyze %s:NestedThreads %t.nested.json --memory --topology thread --json
# RUN: json_facts %t.nested.json --key /functions/0/calls/2/memory | filecheck %s --check-prefix=NESTED --match-full-lines

# SPLIT: $.operands[1].read = 16
# SPLIT: $.traffic.gmem.per_unit[0].read = 8
# SPLIT: $.traffic.gmem.total.read = 16

# NESTED: $.traffic.gmem.per_unit[1].read = 8

"""An insert reads its update only inside the window each unit holds."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")


@module(entry="f", target=_H200, topologies=(Topology("cta", 2),))
class SplitAxis:
    @func
    def f(dst: Tensor[(8,), "f32"], update: Tensor[(4,), "f32"]):
        with Mesh(("cta",), (2,), ("c",)) as cta:
            d = tf.reshard(dst, (8 @ cta.c,), "gmem")
            u = tf.reshard(update, (4 @ cta.c,), "gmem")
            return tf.insert_slice(d, u, 2)


@module(entry="f", target=_H200, topologies=(Topology("cta", 4), Topology("thread", 2)))
class NestedThreads:
    @func
    def f(dst: Tensor[(8,), "f32"], update: Tensor[(4,), "f32"]):
        with Mesh(("cta",), (4,), ("c",)) as _cta:
            with Mesh(("thread",), (2,), ("t",)) as thread:
                d = tf.reshard(dst, (8 @ thread.t,), "gmem")
                u = tf.reshard(update, (4 @ thread.t,), "gmem")
                return tf.insert_slice(d, u, 2)
