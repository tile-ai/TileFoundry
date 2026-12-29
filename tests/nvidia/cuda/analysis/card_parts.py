# RUN: tilefoundry analyze %s:Gather %t.gather.json --memory --json
# RUN: json_facts %t.gather.json | filecheck %s --check-prefix=GATHER --match-full-lines
# RUN: tilefoundry analyze %s:Copied %t.copied.json --memory --json
# RUN: json_facts %t.copied.json | filecheck %s --check-prefix=FUNCTION --match-full-lines
# RUN: tilefoundry analyze %s:NextCard %t.next.json --memory --json
# RUN: json_facts %t.next.json | filecheck %s --check-prefix=NEXT --match-full-lines
# RUN: tilefoundry analyze %s:OwnCard %t.own.json --memory --json
# RUN: json_facts %t.own.json | filecheck %s --check-prefix=OWN --match-full-lines
# RUN: not tilefoundry analyze %s:ReadInCallee %t.callee.json --memory --json 2>&1 | filecheck %s --check-prefix=CALLEE

# GATHER-NOT: $.functions[0].calls[{{[0-7]}}].memory.communication.{{.*}}
# GATHER: $.functions[0].calls[8].memory.communication.gpu.per_unit[0].read = 8192
# GATHER: $.functions[0].calls[8].memory.communication.gpu.per_unit[0].write = 8192
# GATHER-NOT: $.functions[0].calls[{{9|[1-9][0-9]}}].memory.communication.{{.*}}
# GATHER: $.functions[0].function_records.memory.communication.gpu.per_unit[0].read = 16384

# FUNCTION: $.functions[0].function_records.memory.communication.gpu.per_unit[0].read = 16384
# FUNCTION: $.functions[0].function_records.memory.communication.gpu.per_unit[0].write = 16384

# NEXT: $.functions[0].function_records.memory.communication.gpu.per_unit[0].read = 16384
# NEXT: $.functions[0].function_records.memory.communication.gpu.per_unit[0].write = 16384

# OWN: $.functions[0].function_records.memory.communication.gpu.per_unit[0].read = 0

# CALLEE: operand 0 is a view of the parts of several units that its function gets as a parameter

"""How much each of two cards reads from the part of the other card.

``Gather`` and ``Copied`` are one all-gather: the first reads each part where it is, the second
moves the parts with a ``Reshard`` that copies. In ``Gather`` the ``Reshard`` joins the parts and
moves nothing. One ``T.copy`` reads 16384 bytes on each card, and half of them are of the peer.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)


@module(entry="gather", target=_CUDA, topologies=_TOPOLOGIES)
class Gather:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gather(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    out = tf.empty(Tensor[(128, 64), "f32"])
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    for u in range(2):
                        row = 64 * u + 16 * ctas.c
                        tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64) @ {ctas.c @ V()}, "rmem"])
                        rows = tf.schedule((whole[row:row + 16, :], tile), op=T.copy())
                        out = tf.insert_slice(out, rows, (row, 0))
                    return out


@module(entry="gather", target=_CUDA, topologies=_TOPOLOGIES)
class Copied:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gather(x: Tensor[(128, 64), "f32", (2 @ m.g, 64, 64)]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            return tf.reshard(x, (128, 64), "gmem")


@module(entry="read", target=_CUDA, topologies=_TOPOLOGIES)
class NextCard:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(64, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    row = 64 * ((card.g + 1) % 2) + 16 * ctas.c
                    tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64) @ {card.g @ V(), ctas.c @ V()}, "rmem"])
                    rows = tf.schedule((whole[row:row + 16, :], tile), op=T.copy())
                    out = tf.empty(Tensor[(64, 64), "f32", (64, 64) @ {card.g @ V()}])
                    return tf.bitcast(tf.insert_slice(out, rows, (16 * ctas.c, 0)), layout=(64, 64))


@module(entry="read", target=_CUDA, topologies=_TOPOLOGIES)
class OwnCard:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(64, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    row = 64 * card.g + 16 * ctas.c
                    tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64) @ {card.g @ V(), ctas.c @ V()}, "rmem"])
                    rows = tf.schedule((whole[row:row + 16, :], tile), op=T.copy())
                    out = tf.empty(Tensor[(64, 64), "f32", (64, 64) @ {card.g @ V()}])
                    return tf.bitcast(tf.insert_slice(out, rows, (16 * ctas.c, 0)), layout=(64, 64))


@module(entry="read", target=_CUDA, topologies=_TOPOLOGIES)
class ReadInCallee:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def rows(whole: Tensor[(128, 64), "f32", ((2, 64, 64), (S, 64, 1))]) -> Tensor[(16, 64), "f32"]:
        with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
            tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64), "rmem"])
            return tf.schedule((tf.schedule((whole[64:80, :], tile), op=T.copy()), tf.empty(Tensor[(16, 64), "f32"])), op=T.copy())

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(16, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            return rows(tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem"))
