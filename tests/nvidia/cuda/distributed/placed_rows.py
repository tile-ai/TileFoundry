# RUN: execute %s:PlacedRows %s:Reference --writes out

"""Each card copies its own rows out of a tensor that every card holds whole.

One mesh names the cards, the CTAs and the threads. A CTA reads ``blockIdx`` and a thread
reads ``threadIdx``, but only the launch can tell a card which one it is. A card that got
the wrong id copies the rows of a different card.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class PlacedRows:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CUDA)
    def device(
        a: Tensor[(128, 4), "f32"],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ):
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            rows = T.tensor_view(
                T.ptr_of(a[m.g * 64 : m.g * 64 + 1, 0:1]),
                layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
            )
            own = T.tensor_view(T.ptr_of(out), layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4))
            T.copy(rows, own)

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(128, 4), "f32"],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ):
        launch(device, a, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(128, 4), "f32"]):
        return a
