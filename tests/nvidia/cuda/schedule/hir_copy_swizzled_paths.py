# RUN: roundtrip %s:Whole
# RUN: emit %s:Whole | filecheck %s --check-prefix WHOLE
# RUN: emit %s:Aligned | filecheck %s --check-prefix ALIGNED
# RUN: emit %s:Unaligned | filecheck %s --check-prefix UNALIGNED
# RUN: emit %s:LoopWindow | filecheck %s --check-prefix LOOP
# RUN: emit %s:ChainedLoopWindow | filecheck %s --check-prefix CHAINED
# RUN: emit %s:ShardedCoordWindow | filecheck %s --check-prefix SHARDED
# RUN: execute %s:Whole %s:WholeReference
# RUN: execute %s:Aligned %s:AlignedReference
# RUN: execute %s:Unaligned %s:UnalignedReference
# RUN: execute %s:LoopWindow %s:LoopReference
# RUN: execute %s:ChainedLoopWindow %s:LoopReference
# RUN: execute %s:ShardedCoordWindow %s:ShardedCoordReference
# RUN: roundtrip %s:AuthoredCoordinateOffset
# RUN: not as_script %s:UnswizzledCoordinateOffset 2>&1 | filecheck %s --check-prefix=UNSWIZZLED-OFFSET
# RUN: not as_script %s:UnprovenSwizzleOffset 2>&1 | filecheck %s --check-prefix=UNPROVEN-OFFSET

# UNSWIZZLED-OFFSET: VerifyError: ScheduleOp: T.copy_async_tensor
# UNSWIZZLED-OFFSET: dst: swizzle has no matching branch
# UNSWIZZLED-OFFSET: offset=Mesh((Topology("cta", 2),), layout=(2,), names=("block",)).block,
# UNPROVEN-OFFSET: VerifyError: ScheduleOp: T.copy_async_tensor
# UNPROVEN-OFFSET-SAME: offset=Mesh((Topology("cta", 2),), layout=(2,), names=("block",)).block,
# UNPROVEN-OFFSET: could not satisfy {{.*}}offset{{.*}}128

# WHOLE: auto [[TILE:tile_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<0>{},
# WHOLE-NEXT: tilefoundry::ops::copy(x_tensor, [[TILE]]);
# WHOLE-NEXT: tilefoundry::ops::copy([[TILE]], out_tensor);
# ALIGNED: auto [[FRAGMENT:fragment_[0-9]+]] = tilefoundry::make_shard_tensor(
# ALIGNED: auto [[WINDOW:value_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<16>{},
# ALIGNED-NEXT: tilefoundry::ops::copy([[WINDOW]], [[FRAGMENT]]);
# UNALIGNED: auto [[FRAGMENT:fragment_[0-9]+]] = tilefoundry::make_shard_tensor(
# UNALIGNED: auto [[WINDOW:value_[0-9]+]] = {{.*}}make_composed_layout(cute::Swizzle<3, 3, 3>{}, cute::Int<17>{},
# UNALIGNED-NEXT: tilefoundry::ops::copy([[WINDOW]], [[FRAGMENT]]);
# LOOP: for (int [[ROW:row_[0-9]+]] = 0; [[ROW]] < 16; [[ROW]] += 8)
# LOOP: make_composed_layout(cute::Swizzle<3, 3, 3>{}, (64 * [[ROW]]),
# LOOP-NEXT: tilefoundry::ops::copy(
# CHAINED: for (int [[CROW:row_[0-9]+]] = 0; [[CROW]] < 16; [[CROW]] += 8)
# CHAINED: for (int [[CCOL:col_[0-9]+]] = 0; [[CCOL]] < 64; [[CCOL]] += 32)
# CHAINED: make_composed_layout(cute::Swizzle<3, 3, 3>{}, ((64 * [[CROW]]) + [[CCOL]]),
# CHAINED-NEXT: tilefoundry::ops::copy(
# SHARDED: make_composed_layout(cute::Swizzle<3, 3, 3>{}, {{.*}}mesh_coords(cta_{{.*}}_mesh,
# SHARDED: tilefoundry::ops::copy(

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
                        fragment = tf.empty(
                            Tensor[(8, 32), "bf16", ((8 @ m.row, 4 @ m.col, 8), (32, 8, 1)), "rmem"]
                        )
                        fragment = tf.schedule(
                            (tile[:, origin : origin + 32], fragment), op=T.copy()
                        )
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


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LoopWindow:
    @func
    def copy(x: Tensor[(16, 64), "bf16"]) -> Tensor[(16, 64), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as warp:
                out = tf.empty(Tensor[(16, 64), "bf16"])
                tile = tf.empty(Tensor[(16, 64), "bf16", (16, 64) | Swizzle(3, 3, 3), "smem"])
                tile = tf.schedule((x, tile), op=T.copy_async_tensor())
                for row in range(0, 16, 8):
                    with Mesh(warp, layout=((8, 4), (4, 1)), names=("r", "c")) as m:
                        frag = tf.empty(
                            Tensor[(8, 64), "bf16", ((8 @ m.r, 4 @ m.c, 16), (64, 16, 1)), "rmem"]
                        )
                        frag = tf.schedule((tile[row : row + 8, :], frag), op=T.copy())
                        part = tf.empty(Tensor[(8, 64), "bf16"])
                        part = tf.schedule((frag, part), op=T.copy())
                        out = tf.insert_slice(out, part, (row, 0))
                return out


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class ChainedLoopWindow:
    @func
    def copy(x: Tensor[(16, 64), "bf16"]) -> Tensor[(16, 64), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as warp:
                out = tf.empty(Tensor[(16, 64), "bf16"])
                tile = tf.empty(Tensor[(16, 64), "bf16", (16, 64) | Swizzle(3, 3, 3), "smem"])
                tile = tf.schedule((x, tile), op=T.copy_async_tensor())
                for row in range(0, 16, 8):
                    band = tile[row : row + 8, :]
                    for col in range(0, 64, 32):
                        with Mesh(warp, layout=((8, 4), (4, 1)), names=("r", "c")) as m:
                            frag = tf.empty(
                                Tensor[
                                    (8, 32),
                                    "bf16",
                                    ((8 @ m.r, 4 @ m.c, 8), (32, 8, 1)),
                                    "rmem",
                                ]
                            )
                            frag = tf.schedule((band[:, col : col + 32], frag), op=T.copy())
                            part = tf.empty(Tensor[(8, 32), "bf16"])
                            part = tf.schedule((frag, part), op=T.copy())
                            out = tf.insert_slice(out, part, (row, col))
                return out


@module(entry="copy", target=cpu.Target())
class LoopReference:
    @func
    def copy(x: Tensor[(16, 64), "bf16"]) -> Tensor[(16, 64), "bf16"]:
        return x


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2), Topology("thread", 32)),
)
class ShardedCoordWindow:
    @func
    def copy(x: Tensor[(8, 64), "bf16"]) -> Tensor[(2, 8, 32), "bf16"]:
        with Mesh(("cta",), layout=(2,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as warp:
                out = tf.empty(Tensor[(2, 8, 32), "bf16"])
                tile = tf.empty(
                    Tensor[
                        (8, 64),
                        "bf16",
                        ((8, 64) | Swizzle(3, 3, 3)) @ {cta.block @ V()},
                        "smem",
                    ]
                )
                tile = tf.schedule((x, tile), op=T.copy_async_tensor())
                window = tile[:, cta.block : cta.block + 32]
                with Mesh(warp, layout=((8, 4), (4, 1)), names=("r", "c")) as m:
                    frag = tf.empty(
                        Tensor[
                            (8, 32),
                            "bf16",
                            ((8 @ m.r, 4 @ m.c, 8), (32, 8, 1)) @ {cta.block @ V()},
                            "rmem",
                        ]
                    )
                    frag = tf.schedule((window, frag), op=T.copy())
                    part = tf.empty(Tensor[(1, 8, 32), "bf16", (1, 8, 32) @ {cta.block @ V()}])
                    part = tf.schedule((tf.reshape(frag, (1, 8, 32)), part), op=T.copy())
                    return tf.insert_slice(out, part, (cta.block, 0, 0))


@module(entry="copy", target=cpu.Target())
class ShardedCoordReference:
    @func
    def copy(x: Tensor[(8, 64), "bf16"]) -> Tensor[(2, 8, 32), "bf16"]:
        return tf.concat(
            (tf.reshape(x[:, 0:32], (1, 8, 32)), tf.reshape(x[:, 1:33], (1, 8, 32))),
            axis=0,
        )


@module(entry="window", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 32)))
class AuthoredCoordinateOffset:
    @func
    def window():
        with Mesh(("cta",), layout=(2,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                window = tf.empty(Tensor[
                    (8, 32), "bf16", (((8, 32), (64, 1)) + (cta.block * 8)) @ {cta.block @ V()}, "smem",
                ])
                return tf.schedule((window, tf.empty(Tensor[(8, 32), "bf16"])), op=T.copy())


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 32)))
class UnswizzledCoordinateOffset:
    @func
    def copy(x: Tensor[(8, 32), "bf16"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                window = tf.empty(Tensor[
                    (8, 32), "bf16", (((8, 32), (64, 1)) + cta.block) @ {cta.block @ V()}, "smem",
                ])
                return tf.schedule((x, window), op=T.copy_async_tensor())


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 32)))
class UnprovenSwizzleOffset:
    @func
    def copy(x: Tensor[(8, 32), "bf16"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                window = tf.empty(Tensor[
                    (8, 32), "bf16", (((8, 32), (64, 1)) + cta.block | Swizzle(3, 3, 3)) @ {cta.block @ V()}, "smem",
                ])
                return tf.schedule((x, window), op=T.copy_async_tensor())
