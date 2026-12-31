# RUN: roundtrip %s:TripCount
# RUN: tilefoundry analyze %s:TripCount | filecheck %s --check-prefix=GPU
# RUN: tilefoundry analyze %s:OutsideBound | filecheck %s --check-prefix=CTA
# RUN: tilefoundry analyze %s:TupleField | filecheck %s --check-prefix=TUPLE
# RUN: not as_script %s:OtherSlice 2>&1 | filecheck %s --check-prefix=SLICE
# RUN: tilefoundry analyze %s:ThreadOnlyBroadcast | filecheck %s --check-prefix=REACHABLE
# RUN: not as_script %s:ThreadOnlySplit 2>&1 | filecheck %s --check-prefix=UNREACHABLE

# GPU-LABEL: def forward(
# GPU: ) -> Tensor[(8,), "f32",
# GPU: attrs=(V(),),
# GPU-NEXT: mesh=Mesh((Topology("gpu", 2),)

# CTA-LABEL: def forward(
# CTA: ) -> Tensor[(8,), "f32",
# CTA: attrs=(V(),),
# CTA-NEXT: mesh=Mesh((Topology("cta", 4),)

# TUPLE-LABEL: def forward(
# TUPLE: ) -> Tensor[(8,), "f32", "rmem"]:

# SLICE: {{^}}VerifyError: InsertSlice: input 0 is laid out more coarsely and kept in rmem, which does not reach the units this runs on

# REACHABLE: result = tf.reshape(x, new_shape=(4,))

# UNREACHABLE: {{^}}VerifyError: Reshape: input 0 is laid out more finely than the scope it runs in

"""Values a loop or a tuple field makes Varying or leaves Broadcast, and a lane-Varying tile.

``TripCount``: each GPU runs the loop a different number of times, so its result is
Varying. ``OutsideBound``: the bound is Varying on the CTA topology, which the loop's
thread scope does not name; the result is still Varying there. ``TupleField``: the
Broadcast field of a tuple with a Varying field is Broadcast. ``OtherSlice`` reads a
register tile Varying only on the lanes in a thread slice that holds none of its copies.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=2)
gpu, cta = Topology("gpu", 2), Topology("cta", 1)


@module(entry="forward", target=target, topologies=(gpu, cta))
class TripCount:
    mesh = Mesh(("gpu",), (2,), names=("g",))

    @func
    def forward(x: Tensor[(8,), "f32", "rmem"]):
        with mesh:
            n = mesh.g + 1
            acc = x
            for _i in range(n):
                acc = acc + x
            return acc


@module(entry="forward", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 4), Topology("thread", 32)))
class OutsideBound:
    ctas = Mesh(("cta",), (4,), names=("x",))
    threads = Mesh(("thread",), (32,), names=("t",))

    @func
    def forward(n: Tensor[(1,), "i64", (1,) @ {ctas.x @ V()}], x: Tensor[(8,), "f32", "rmem"]):
        with threads:
            acc = x
            for _i in range(n[0]):
                acc = acc + x
            return acc


@module(entry="forward", target=target, topologies=(gpu, cta))
class TupleField:
    mesh = Mesh(("gpu",), (2,), names=("g",))

    @func
    def pair(x: Tensor[(8,), "f32", "rmem"]):
        with mesh:
            v = x * tf.cast(mesh.g, "f32")
            return v, x

    @func
    def forward(x: Tensor[(8,), "f32", "rmem"]):
        with mesh:
            v, b = pair(x)
            return b


@module(entry="forward", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 64)))
class OtherSlice:
    @func
    def forward(x: Tensor[(1, 8), "bf16", "rmem"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(2, 32), names=("half", "lane")) as threads:
                with threads[0:1, :] as writer:
                    tile = tf.zeros(Tensor[(1, 8), "bf16", (1, 8) @ {writer.lane @ V()}, "rmem"])
                with threads[1:2, :] as _reader:
                    # SLICE: {{.*}}/varying_loops_and_fields.py:[[# @LINE + 1]]:
                    return tf.insert_slice(tile, x, (0, 0))




_CTA = Topology("cta", 4)
_THREADS = Topology("thread", 32)
_BOTH = Mesh((_CTA, _THREADS), layout=(4, 32), names=("c", "t"))
_BROADCAST_CTA = ShardLayout(Layout((4,)), (B(), V()), _BOTH)
_SPLIT_CTA = ShardLayout(Layout((4,)), (S(0), V()), _BOTH)


@module(entry="forward", target=cuda.Target("nvidia.h200_sxm"), topologies=(_CTA, _THREADS))
class ThreadOnlyBroadcast:
    @func
    def forward(x: Tensor[(4,), "f32", _BROADCAST_CTA, "smem"]):
        with Mesh(("thread",), layout=(32,), names=("t",)) as threads:
            result = tf.reshape(x, new_shape=(4,))
            return result


@module(entry="forward", target=cuda.Target("nvidia.h200_sxm"), topologies=(_CTA, _THREADS))
class ThreadOnlySplit:
    @func
    def forward(x: Tensor[(4,), "f32", _SPLIT_CTA, "smem"]):
        with Mesh(("thread",), layout=(32,), names=("t",)) as threads:
            return tf.reshape(x, new_shape=(4,))
