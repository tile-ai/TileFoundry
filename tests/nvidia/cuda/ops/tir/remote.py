# RUN: execute %s:Rotate %s:Reference --writes out
# RUN: roundtrip %s:Remote | filecheck %s
# RUN: not tilefoundry analyze %s:Unpaired 2>&1 | filecheck %s --check-prefix=UNPAIRED
# CHECK: part = T.remote(a, (
# CHECK-NEXT: u,
# CHECK-NEXT: ), axes=("g",))
# CHECK: row = T.remote(
# CHECK: 1,
# CHECK-NEXT: (_with{{.*}}.t + 3) % 16,
# CHECK: axes=("c", "t"),
# CHECK: tf.reshape(starts[u:u + 1], new_shape=())
# UNPAIRED: remote takes one coord for each mesh axis that it names, got 1 for axes=('c', 't')

"""A unit reads the part of a different unit, and the forms print as programs that parse."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_CARDS = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)


@module(entry="host", target=_CUDA, topologies=(Topology("cta", 2), Topology("thread", 16)))
class Rotate:
    """Each thread copies the row of the third thread after it, on the other CTA."""

    m = Mesh((Topology("cta", 2), Topology("thread", 16)), layout=(2, 16), names=("c", "t"))

    @prim_func(target=_CUDA)
    def rotate(
        a: Tensor[(32, 4), "f32", ((2 @ m.c, 16 @ m.t, 4), (64, 4, 1))],
        out: Tensor[(32, 4), "f32", ((2 @ m.c, 16 @ m.t, 4), (64, 4, 1))],
    ):
        with m:
            row = T.remote(a, (1 - m.c, (m.t + 3) % 16), axes=("c", "t"))
            own = T.remote(out, (m.c, m.t), axes=("c", "t"))
            T.copy(row, own)

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(32, 4), "f32", ((2 @ m.c, 16 @ m.t, 4), (64, 4, 1))],
        out: Tensor[(32, 4), "f32", ((2 @ m.c, 16 @ m.t, 4), (64, 4, 1))],
    ):
        launch(rotate, a, out, grid=(2, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(32, 4), "f32"]):
        return tf.concat([a[19:32, 0:4], a[16:19, 0:4], a[3:16, 0:4], a[0:3, 0:4]], axis=0)


@module(entry="device", target=_CARDS, topologies=_TOPOLOGIES)
class Remote:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CARDS)
    def device(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        starts: Tensor[(2,), "i64"],
        out: Tensor[(4,), "f32"],
    ):
        with m:
            for u in range(0, 2):
                part = T.remote(a, (u,), axes=("g",))
                row = T.remote(part, (1, (m.t + 3) % 16), axes=("c", "t"))
                third = T.tensor_view(starts[u], dtype="f32", storage="gmem", layout=((4,), (1,)), shape=(4,))
                T.copy(row, out)
                T.copy(third, out)


@module(entry="device", target=_CUDA, topologies=(Topology("cta", 2), Topology("thread", 16)))
class Unpaired:
    m = Mesh((Topology("cta", 2), Topology("thread", 16)), layout=(2, 16), names=("c", "t"))

    @prim_func(target=_CUDA)
    def device(a: Tensor[(32, 4), "f32", ((2 @ m.c, 16 @ m.t, 4), (64, 4, 1))], out: Tensor[(4,), "f32"]):
        with m:
            row = T.remote(a, (0,), axes=("c", "t"))
            T.copy(row, out)
