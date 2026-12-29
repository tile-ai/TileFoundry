"""Five forms that read the part of every card. They differ in what a card holds.

Each kernel writes the part of card ``u`` to ``out[u]``.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class Forms:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CUDA)
    def from_type(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(2, 64, 4), "f32"],
    ):
        """The type of ``a`` states the distance."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            for u in range(0, 2):
                part = a.remote(g=u)
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_base(p: Tensor[(64, 4), "f32"], s: Tensor[(), "i64"], out: Tensor[(2, 64, 4), "f32"]):
        """``p`` is the part of card 0."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            cards = T.tensor_view(T.ptr_of(p), layout=((2, 64, 4), (s, 4, 1)), shape=(2, 64, 4))
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[u : u + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_own(p: Tensor[(64, 4), "f32"], s: Tensor[(), "i64"], out: Tensor[(2, 64, 4), "f32"]):
        """``p`` is the own part."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            cards = T.tensor_view(T.ptr_of(p), layout=((2, 64, 4), (s, 4, 1)), shape=(2, 64, 4))
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[(u - m.g) : (u - m.g) + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_ring(p: Tensor[(64, 4), "f32"], s: Tensor[(), "i64"], out: Tensor[(2, 64, 4), "f32"]):
        """``p`` is the own part, and the next card is at ``p + s``."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            cards = T.tensor_view(T.ptr_of(p), layout=((2, 64, 4), (s, 4, 1)), shape=(2, 64, 4))
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[((u - m.g + 2) % 2) : ((u - m.g + 2) % 2) + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_table(starts: Tensor[(2,), "i64"], out: Tensor[(2, 64, 4), "f32"]):
        """``starts`` holds the address of each part."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            for u in range(0, 2):
                part = T.tensor_view(
                    starts[u],
                    dtype="f32", storage="gmem",
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((64 @ m.c @ m.t, 4), (4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=cpu.Target(), output_count=5)
    def host(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        first: Tensor[(64, 4), "f32"],
        own: Tensor[(64, 4), "f32"],
        s: Tensor[(), "i64"],
        to_next: Tensor[(), "i64"],
        starts: Tensor[(2,), "i64"],
        type_out: Tensor[(2, 64, 4), "f32"],
        base_out: Tensor[(2, 64, 4), "f32"],
        own_out: Tensor[(2, 64, 4), "f32"],
        ring_out: Tensor[(2, 64, 4), "f32"],
        table_out: Tensor[(2, 64, 4), "f32"],
    ):
        launch(from_type, a, type_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_base, first, s, base_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_own, own, s, own_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_ring, own, to_next, ring_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_table, starts, table_out, grid=(4, 1, 1), block=(16, 1, 1))
