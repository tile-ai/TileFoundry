# RUN: emit %s:Whole | filecheck %s --check-prefix WHOLE
# RUN: emit %s:Aligned | filecheck %s --check-prefix ALIGNED
# RUN: emit %s:Unaligned | filecheck %s --check-prefix UNALIGNED
# RUN: execute %s:Whole %s:WholeReference --reload
# RUN: execute %s:Aligned %s:AlignedReference --reload
# RUN: execute %s:Unaligned %s:UnalignedReference --reload

# WHOLE: auto [[TILE:tile_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<0>{},
# WHOLE-NEXT: tilefoundry::ops::copy(x_tensor, [[TILE]]);
# WHOLE-NEXT: tilefoundry::ops::copy([[TILE]], out_tensor);
# ALIGNED: auto [[FRAGMENT:fragment_[0-9]+]] = tilefoundry::make_shard_tensor(
# ALIGNED: auto [[WINDOW:value_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<16>{},
# ALIGNED-NEXT: tilefoundry::ops::copy([[WINDOW]], [[FRAGMENT]]);
# UNALIGNED: auto [[FRAGMENT:fragment_[0-9]+]] = tilefoundry::make_shard_tensor(
# UNALIGNED: auto [[WINDOW:value_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<17>{},
# UNALIGNED-NEXT: tilefoundry::ops::copy([[WINDOW]], [[FRAGMENT]]);

"""Whole and per-thread copies of an SW128 shared-memory tile.

Each thread owns eight consecutive columns. The window start selects whether
that thread's runtime offset is a multiple of the eight-element swizzle block.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 1)),
)
class Whole:
    @func
    def copy(x: Tensor[(8, 64), "bf16"]) -> Tensor[(8, 64), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                tile = tf.empty(Tensor[(8, 64), "bf16", (8, 64) | Swizzle(3, 3, 3), "smem"])
                tile = tf.schedule((x, tile), op=T.copy())
                out = tf.empty(Tensor[(8, 64), "bf16"])
                return tf.schedule((tile, out), op=T.copy())


@module(entry="copy", target=cpu.Target())
class WholeReference:
    @func
    def copy(x: Tensor[(8, 64), "bf16"]):
        return x


def _window(origin):
    @module(
        entry="copy",
        target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)),
    )
    class Window:
        @func
        def copy(x: Tensor[(8, 64), "bf16"]) -> Tensor[(8, 32), "bf16"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as warp:
                    tile = tf.empty(Tensor[(8, 64), "bf16", (8, 64) | Swizzle(3, 3, 3), "smem"])
                    tile = tf.schedule((x, tile), op=T.copy_async_tensor())
                    with Mesh(warp, layout=((8, 4), (4, 1)), names=("row", "col")) as m:
                        fragment = tf.empty(Tensor[(8, 32), "bf16", ((8 @ m.row, 4 @ m.col, 8), (32, 8, 1)), "rmem"])
                        fragment = tf.schedule((tile[:, origin : origin + 32], fragment), op=T.copy())
                        out = tf.empty(Tensor[(8, 32), "bf16"])
                        return tf.schedule((fragment, out), op=T.copy())

    return Window


def _reference(origin):
    @module(entry="copy", target=cpu.Target())
    class Reference:
        @func
        def copy(x: Tensor[(8, 64), "bf16"]):
            return x[:, origin : origin + 32]

    return Reference


Aligned = _window(16)
AlignedReference = _reference(16)
Unaligned = _window(17)
UnalignedReference = _reference(17)
