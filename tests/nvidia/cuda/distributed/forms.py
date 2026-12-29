# RUN: execute %s:Forms %s:Reference --writes type_out,base_out,own_out,ring_out,table_out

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

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/ring.cuh")
    def addresses(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        starts: Tensor[(2,), "i64", None, "smem"],
    ): ...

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
    def from_base(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(2, 64, 4), "f32"],
    ):
        """``cards`` starts at the part of card 0."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            own = T.tensor_view(T.ptr_of(a), layout=((2, 64, 4), (S, 4, 1)), shape=(2, 64, 4))
            cards = T.tensor_view(
                T.ptr_of(own[(0 - m.g) : (0 - m.g) + 1, 0:1, 0:1]), layout=((2, 64, 4), (S, 4, 1)), shape=(2, 64, 4)
            )
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[u : u + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_own(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(2, 64, 4), "f32"],
    ):
        """``cards`` starts at the own part, where the pointer of ``a`` is."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            cards = T.tensor_view(T.ptr_of(a), layout=((2, 64, 4), (S, 4, 1)), shape=(2, 64, 4))
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[(u - m.g) : (u - m.g) + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/ring.cuh")
    def distance_to_next(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        s: Tensor[(), "i64", "rmem"],
    ): ...

    @prim_func(target=_CUDA)
    def from_ring(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(2, 64, 4), "f32"],
    ):
        """``cards`` starts at the own part, and ``s`` goes to the next card of the ring."""
        with Mesh(
            (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)), layout=(2, 4, 16), names=("g", "c", "t")
        ) as m:
            s = T.alloc_tensor(tensor_type=Tensor[(), "i64", "rmem"])
            distance_to_next(a, s)
            cards = T.tensor_view(T.ptr_of(a), layout=((2, 64, 4), (s, 4, 1)), shape=(2, 64, 4))
            for u in range(0, 2):
                part = T.tensor_view(
                    T.ptr_of(cards[((u - m.g + 2) % 2) : ((u - m.g + 2) % 2) + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                mine = T.tensor_view(
                    T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                    layout=((4 @ m.c, 16 @ m.t, 4), (64, 4, 1)), shape=(64, 4),
                )
                T.copy(part, mine)

    @prim_func(target=_CUDA)
    def from_table(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(2, 64, 4), "f32"],
    ):
        """``starts`` holds the address of each part."""
        with Mesh((Topology("cta", 4),), layout=(4,), names=("c",)) as ctas:
            with Mesh((Topology("thread", 16),), layout=(16,), names=("t",)) as threads:
                starts = T.tensor_view(0, dtype="i64", storage="smem", layout=((2,), (1,)), shape=(2,))
                addresses(a, starts)
                T.sync(threads)
                for u in range(0, 2):
                    part = T.tensor_view(
                        starts[u],
                        dtype="f32", storage="gmem",
                        layout=((4 @ ctas.c, 16 @ threads.t, 4), (64, 4, 1)), shape=(64, 4),
                    )
                    mine = T.tensor_view(
                        T.ptr_of(out[u : u + 1, 0:1, 0:1]),
                        layout=((4 @ ctas.c, 16 @ threads.t, 4), (64, 4, 1)), shape=(64, 4),
                    )
                    T.copy(part, mine)

    @prim_func(target=cpu.Target(), output_count=5)
    def host(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        type_out: Tensor[(2, 64, 4), "f32"],
        base_out: Tensor[(2, 64, 4), "f32"],
        own_out: Tensor[(2, 64, 4), "f32"],
        ring_out: Tensor[(2, 64, 4), "f32"],
        table_out: Tensor[(2, 64, 4), "f32"],
    ):
        launch(from_type, a, type_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_base, a, base_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_own, a, own_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_ring, a, ring_out, grid=(4, 1, 1), block=(16, 1, 1))
        launch(from_table, a, table_out, grid=(4, 1, 1), block=(16, 1, 1), dynamic_smem=16)


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(128, 4), "f32"]):
        parts = tf.reshape(a, new_shape=(2, 64, 4))
        return (parts, parts, parts, parts, parts)
