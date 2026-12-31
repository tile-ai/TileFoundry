# RUN: roundtrip %s:DeadActual
# RUN: tilefoundry analyze %s:DeadActual %t.dead.json --memory --json
# RUN: json_facts %t.dead.json --key /functions/0/calls | filecheck %s --check-prefix=DEAD --match-full-lines
# RUN: tilefoundry analyze %s:LiveActual %t.live.json --memory --json
# RUN: json_facts %t.live.json --key /functions/0/calls | filecheck %s --check-prefix=LIVE --match-full-lines

# DEAD: $[0].memory.buffer_bytes = 32
# DEAD: $[0].memory.offsets[0] = [[OFF:[0-9]+]]
# DEAD: $[0].value = "a:{{[0-9]+}}"
# DEAD: $[1].memory.buffer_bytes = 32
# DEAD: $[1].memory.offsets[0] = [[OFF]]
# DEAD: $[1].value = "v1:{{[0-9]+}}"

# LIVE: $[0].memory.buffer_bytes = 32
# LIVE: $[0].memory.offsets[0] = 32
# LIVE: $[0].value = "a:{{[0-9]+}}"
# LIVE: $[1].memory.buffer_bytes = 32
# LIVE: $[1].memory.offsets[0] = 0
# LIVE: $[1].value = "v1:{{[0-9]+}}"

"""A fresh callee result reuses its actual's bytes only when the actual is dead after the call."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 1), Topology("thread", 1))


@module(entry="gemm", target=_TARGET, topologies=_TOPOLOGIES)
class DeadActual:
    @func
    def doubled(x: Tensor[(2, 4), "f32"]):
        return x + x

    @func
    def gemm():
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            a = tf.zeros(Tensor[(2, 4), "f32"])
            return doubled(a)


@module(entry="gemm", target=_TARGET, topologies=_TOPOLOGIES)
class LiveActual:
    @func
    def doubled(x: Tensor[(2, 4), "f32"]):
        return x + x

    @func
    def gemm():
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            a = tf.zeros(Tensor[(2, 4), "f32"])
            return doubled(a), a
