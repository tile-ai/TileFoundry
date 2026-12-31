# RUN: roundtrip %s:TypePrinterSugar | filecheck %s --match-full-lines --strict-whitespace
# RUN: roundtrip %s:TypePrinterSugar
# RUN: tilefoundry analyze %s %t.annotated.json --compute-cost --memory --json
# RUN: json_facts %t.annotated.json --key /source | filecheck %s --match-full-lines --check-prefix=ANALYZED --strict-whitespace

# CHECK-NOT:{{.+}}
# CHECK:from __future__ import annotations
# CHECK-EMPTY:
# CHECK-NEXT:from tilefoundry.dsl import *
# CHECK-NEXT:from tilefoundry_nvidia import cuda
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:@module(
# CHECK-NEXT:    entry="composed_mesh_pipeline",
# CHECK-NEXT:    target=cuda.Target("nvidia.h200_sxm"),
# CHECK-NEXT:    topologies=(Topology("cta", 4), Topology("thread", 8),),
# CHECK-NEXT:)
# CHECK-NEXT:class TypePrinterSugar:
# CHECK-NEXT:    thread = Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane"))
# CHECK-NEXT:    cta = Mesh((Topology("cta", 4),), layout=(4,), names=("tile",))
# CHECK-NEXT:    cta_2 = Mesh((Topology("cta", 4), Topology("thread", 8)), layout=(4, 2, 4), names=("tile", "warp", "lane"))
# CHECK-EMPTY:
# CHECK-NEXT:    @func
# CHECK-NEXT:    def nested_loop_tuple(
# CHECK-NEXT:        x: Tensor[(8, 16), "f32"],
# CHECK-NEXT:        weight: Tensor[(8, 16), "f32", (8, 16) @ {thread.lane @ P("max")}]
# CHECK-NEXT:    ):
# CHECK-NEXT:        with Mesh(("thread",), layout=(8,), names=("lane",)) as thread_2:
# CHECK-NEXT:            split = tf.reshard(x, layout=(8 @ thread_2.lane, 16), storage="rmem")
# CHECK-NEXT:            whole = tf.reshard(x, layout=(8, 16), storage="rmem")
# CHECK-NEXT:            for _ in range(3):
# CHECK-NEXT:                whole_2 = tf.add(whole, whole)
# CHECK-NEXT:                split_2 = tf.square(split)
# CHECK-NEXT:                split = split_2
# CHECK-NEXT:                whole = whole_2
# CHECK-NEXT:            v7 = tf.reshard(split, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            v10 = tf.reshard(whole, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            with thread:
# CHECK-NEXT:                per_warp = tf.reshard(weight, layout=(2 @ thread.warp, 4, 16), storage="rmem")
# CHECK-NEXT:                unfolded = tf.reshard(per_warp, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            return (v7, v10, unfolded)
# CHECK-EMPTY:
# CHECK-NEXT:    @func
# CHECK-NEXT:    def named_and_out_of_scope(
# CHECK-NEXT:        x: Tensor[(8, 16), "f32"],
# CHECK-NEXT:        held: Tensor[(8, 16), "f32", (4 @ cta.tile, 2, 16), "rmem"],
# CHECK-NEXT:        frag: Tensor[(16,), "f32", ((2 @ thread.warp, 4 @ thread.lane, 2), (8, 2, 1)), "rmem"]
# CHECK-NEXT:    ):
# CHECK-NEXT:        with cta:
# CHECK-NEXT:            mine = tf.reshard(x, layout=(4 @ cta.tile, 2, 16), storage="rmem")
# CHECK-NEXT:            v1 = tf.reshard(mine, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            escaped = tf.reshard(x, layout=ShardLayout(
# CHECK-NEXT:                layout=Layout((2, 4, 16), (0, 16, 1)),
# CHECK-NEXT:                attrs=(S(0), B()),
# CHECK-NEXT:                mesh=thread,
# CHECK-NEXT:            ), storage="rmem")
# CHECK-NEXT:            return (v1, held, frag, escaped)
# CHECK-EMPTY:
# CHECK-NEXT:    @func
# CHECK-NEXT:    def composed_mesh_pipeline(
# CHECK-NEXT:        x: Tensor[(8, 4, 16), "f32"],
# CHECK-NEXT:        seed: Tensor[(16,), "f32"],
# CHECK-NEXT:        acc: Tensor[(8, 16), "f32", (2 @ thread.warp, 4, 16) @ {thread.lane @ P("sum")}, "rmem"],
# CHECK-NEXT:        mixed: Tensor[(8, 16), "f32", (4 @ cta_2.tile, 2, 16) @ {cta_2.lane @ P("sum")}, "rmem"]
# CHECK-NEXT:    ):
# CHECK-NEXT:        with thread:
# CHECK-NEXT:            with cta:
# CHECK-NEXT:                composed = tf.reshard(x, layout=(4 @ cta.tile, 2, 2 @ thread.warp, 2, 4 @ thread.lane, 4), storage="rmem")
# CHECK-NEXT:                v1 = tf.square(composed)
# CHECK-NEXT:                staged = tf.reshard(v1, layout=(4 @ cta.tile, 2, 4, 16), storage="smem")
# CHECK-NEXT:                narrowed = tf.cast(staged, dtype="bf16")
# CHECK-NEXT:                swapped = tf.transpose(narrowed, perm=(0, 2, 1))
# CHECK-NEXT:                gathered = tf.reshard(swapped, layout=(8, 16, 4), storage="gmem")
# CHECK-NEXT:                seeded = tf.reshard(seed, layout=((2 @ thread.warp, 4 @ thread.lane, 2), (8, 2, 1)), storage="rmem")
# CHECK-NEXT:            folded = tf.reshard(acc, layout=(2 @ thread.warp, 4, 4 @ thread.lane, 4), storage="rmem")
# CHECK-NEXT:            summed = tf.reshard(mixed, layout=(8, 16), storage="rmem")
# CHECK-NEXT:            for _ in range(3):
# CHECK-NEXT:                summed_2 = tf.add(summed, summed)
# CHECK-NEXT:                folded_2 = tf.square(folded)
# CHECK-NEXT:                folded = folded_2
# CHECK-NEXT:                summed = summed_2
# CHECK-NEXT:            v18 = tf.reshard(folded, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            v21 = tf.reshard(summed, layout=(8, 16), storage="gmem")
# CHECK-NEXT:            v24 = tf.reshard(seeded, layout=(16,), storage="gmem")
# CHECK-NEXT:            return (gathered, v18, v21, v24)
# CHECK-NOT:{{.+}}

# ANALYZED-NOT:{{.+}}
# ANALYZED:from __future__ import annotations
# ANALYZED-EMPTY:
# ANALYZED-NEXT:from tilefoundry.dsl import *
# ANALYZED-NEXT:from tilefoundry_nvidia import cuda
# ANALYZED-EMPTY:
# ANALYZED-NEXT:@module(
# ANALYZED-NEXT:    entry="composed_mesh_pipeline",
# ANALYZED-NEXT:    target=cuda.Target("nvidia.h200_sxm"),
# ANALYZED-NEXT:    topologies=(Topology("cta", 4), Topology("thread", 8),),
# ANALYZED-NEXT:)
# ANALYZED-NEXT:class TypePrinterSugar:
# ANALYZED-NEXT:    thread = Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane"))
# ANALYZED-NEXT:    cta = Mesh((Topology("cta", 4), Topology("thread", 8)), layout=(4, 2, 4), names=("tile", "warp", "lane"))
# ANALYZED-EMPTY:
# ANALYZED-NEXT:    @func
# ANALYZED-NEXT:    def composed_mesh_pipeline(
# ANALYZED-NEXT:        x: Tensor[(8, 4, 16), "f32"],
# ANALYZED-NEXT:        seed: Tensor[(16,), "f32"],
# ANALYZED-NEXT:        acc: Tensor[(8, 16), "f32", (2 @ thread.warp, 4, 16) @ {thread.lane @ P("sum")}, "rmem"],
# ANALYZED-NEXT:        mixed: Tensor[(8, 16), "f32", (4 @ cta.tile, 2, 16) @ {cta.lane @ P("sum")}, "rmem"]
# ANALYZED-NEXT:    ):
# ANALYZED-NEXT:        with thread:  # memory peak=gmem:2.06KiB;rmem:1.69KiB persistent=rmem:640B
# ANALYZED-NEXT:            with Mesh(("cta",), layout=(4,), names=("tile",)) as cta_2:  # memory peak=gmem:2.06KiB;rmem:640B;smem:512B persistent=rmem:128B
# ANALYZED-NEXT:                composed = tf.reshard(x, layout=(4 @ cta_2.tile, 2, 2 @ thread.warp, 2, 4 @ thread.lane, 4), storage="rmem")  # Tensor[(8, 4, 16), "f32", (4 @ cta_2.tile, 2, 2 @ thread.warp, 2, 4 @ thread.lane, 4), "rmem"]; compute-cost precision=exact; memory traffic=gmem:r2.00KiB/w0@logical,r2.00KiB/w0@total,r512B/w0@cta,r64B/w0@thread;rmem:r0/w2.00KiB@logical,r0/w2.00KiB@total,r0/w512B@cta,r0/w64B@thread footprint=x:2.00KiB footprint-precision=exact
# ANALYZED-NEXT:                v1 = tf.square(composed)  # Tensor[(8, 4, 16), "f32", (4 @ cta_2.tile, 2, 2 @ thread.warp, 2, 4 @ thread.lane, 4), "rmem"]; compute-cost flops=f32:512@logical,512@total,128@cta,16@thread precision=exact; memory traffic=rmem:r2.00KiB/w2.00KiB@logical,r2.00KiB/w2.00KiB@total,r512B/w512B@cta,r64B/w64B@thread footprint-precision=exact
# ANALYZED-NEXT:                staged = tf.reshard(v1, layout=(4 @ cta_2.tile, 2, 4, 16), storage="smem")  # Tensor[(8, 4, 16), "f32", (4 @ cta_2.tile, 2, 4, 16), "smem"]; compute-cost precision=exact; memory traffic=rmem:r2.00KiB/w0@logical,r2.00KiB/w0@total,r512B/w0@cta,r64B/w0@thread;smem:r0/w2.00KiB@logical,r0/w2.00KiB@total,r0/w512B@cta,r0/w64B@thread footprint-precision=exact
# ANALYZED-NEXT:                narrowed = tf.cast(staged, dtype="bf16")  # Tensor[(8, 4, 16), "bf16", ShardLayout( layout=Layout((4, 2, 4, 16), (0, 64, 16, 1)), attrs=(S(0),), mesh=cta_2, ), "smem"]; compute-cost flops=bf16:512@logical,512@total,128@cta,128@thread precision=exact; memory traffic=smem:r2.00KiB/w1.00KiB@logical,r2.00KiB/w1.00KiB@total,r512B/w256B@cta,r512B/w256B@thread footprint-precision=exact
# ANALYZED-NEXT:                swapped = tf.transpose(narrowed, perm=(0, 2, 1))  # Tensor[(8, 16, 4), "bf16", ShardLayout( layout=Layout((4, 2, 16, 4), (0, 64, 4, 1)), attrs=(S(0),), mesh=cta_2, ), "smem"]; compute-cost precision=exact; memory traffic=smem:r1.00KiB/w1.00KiB@logical,r1.00KiB/w1.00KiB@total,r256B/w256B@cta,r256B/w256B@thread footprint-precision=exact
# ANALYZED-NEXT:                gathered = tf.reshard(swapped, layout=(8, 16, 4), storage="gmem")  # Tensor[(8, 16, 4), "bf16"]; compute-cost precision=exact; memory traffic=gmem:r0/w1.00KiB@logical,r0/w1.00KiB@total,r0/w256B@cta,r0/w256B@thread;smem:r1.00KiB/w0@logical,r1.00KiB/w0@total,r256B/w0@cta,r256B/w0@thread footprint=gathered:1.00KiB footprint-precision=exact
# ANALYZED-NEXT:                seeded = tf.reshard(seed, layout=((2 @ thread.warp, 4 @ thread.lane, 2), (8, 2, 1)), storage="rmem")  # Tensor[(16,), "f32", ((2 @ thread.warp, 4 @ thread.lane, 2), (8, 2, 1)), "rmem"]; compute-cost precision=exact; memory traffic=gmem:r64B/w0@logical,r256B/w0@total,r64B/w0@cta,r8B/w0@thread;rmem:r0/w64B@logical,r0/w256B@total,r0/w64B@cta,r0/w8B@thread footprint=seed:64B footprint-precision=exact
# ANALYZED-NEXT:            folded = tf.reshard(acc, layout=(2 @ thread.warp, 4, 4 @ thread.lane, 4), storage="rmem")  # Tensor[(8, 16), "f32", (2 @ thread.warp, 4, 4 @ thread.lane, 4), "rmem"]; compute-cost precision=exact; memory traffic=rmem:r512B/w512B@logical,r512B/w512B@total,r512B/w512B@cta,r256B/w64B@thread communication=thread:r384B/w384B@logical,r1.50KiB/w1.50KiB@total,r384B/w384B@cta,r192B/w192B@thread footprint-precision=exact
# ANALYZED-NEXT:            summed = tf.reshard(mixed, layout=(8, 16), storage="rmem")  # Tensor[(8, 16), "f32", "rmem"]; compute-cost precision=exact; memory traffic=rmem:r512B/w512B@logical,r128B/w512B@total,r128B/w512B@cta,r128B/w512B@thread communication=cta:r384B/w384B@logical,r384B/w384B@total,r384B/w384B@cta,r0/w0@thread;thread:r768B/w768B@logical,r3.75KiB/w3.75KiB@total,r480B/w480B@cta,r480B/w480B@thread footprint-precision=exact
# ANALYZED-NEXT:            for _ in range(3):
# ANALYZED-NEXT:                summed_2 = tf.add(summed, summed)  # Tensor[(8, 16), "f32", "rmem"]; compute-cost flops=f32:128@logical,128@total,128@cta,128@thread precision=exact; memory traffic=rmem:r1.00KiB/w512B@logical,r1.00KiB/w512B@total,r1.00KiB/w512B@cta,r1.00KiB/w512B@thread footprint-precision=exact
# ANALYZED-NEXT:                folded_2 = tf.square(folded)  # Tensor[(8, 16), "f32", (2 @ thread.warp, 4, 4 @ thread.lane, 4), "rmem"]; compute-cost flops=f32:128@logical,128@total,128@cta,16@thread precision=exact; memory traffic=rmem:r512B/w512B@logical,r512B/w512B@total,r512B/w512B@cta,r64B/w64B@thread footprint-precision=exact
# ANALYZED-NEXT:                folded = folded_2
# ANALYZED-NEXT:                summed = summed_2
# ANALYZED-NEXT:            v18 = tf.reshard(folded, layout=(8, 16), storage="gmem")  # Tensor[(8, 16), "f32"]; compute-cost precision=exact; memory traffic=gmem:r0/w512B@logical,r0/w512B@total,r0/w512B@cta,r0/w64B@thread;rmem:r512B/w0@logical,r512B/w0@total,r512B/w0@cta,r64B/w0@thread footprint=v18:512B footprint-precision=exact
# ANALYZED-NEXT:            v21 = tf.reshard(summed, layout=(8, 16), storage="gmem")  # Tensor[(8, 16), "f32"]; compute-cost precision=exact; memory traffic=gmem:r0/w512B@logical,r0/w512B@total,r0/w512B@cta,r0/w512B@thread;rmem:r512B/w0@logical,r512B/w0@total,r512B/w0@cta,r512B/w0@thread footprint=v21:512B footprint-precision=exact
# ANALYZED-NEXT:            v24 = tf.reshard(seeded, layout=(16,), storage="gmem")  # Tensor[(16,), "f32"]; compute-cost precision=exact; memory traffic=gmem:r0/w64B@logical,r0/w64B@total,r0/w64B@cta,r0/w8B@thread;rmem:r64B/w0@logical,r64B/w0@total,r64B/w0@cta,r8B/w0@thread footprint=v24:64B footprint-precision=exact
# ANALYZED-NEXT:            return (gathered, v18, v21, v24)
# ANALYZED-NOT:{{.+}}

"""Placed values covering every shape the printer's layout sugar can take.

One entry per combination the sugar has to survive: a mesh level alone and two
levels composed on one value, splits on one and on several tensor axes, every
value state a mesh axis can hold, contiguous and explicitly strided layouts
over the same logical shape, and a loop whose carried fields are placed
differently. The same fragment arrangement is referenced by two entries:
one binds its mesh for layout sugar, while the other keeps it in a signature.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 4), Topology("thread", 8))


@module(entry="composed_mesh_pipeline", target=_H200, topologies=_TOPOLOGIES)
class TypePrinterSugar:
    threads = Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane"))
    ctas = Mesh((Topology("cta", 4),), layout=(4,), names=("tile",))

    @func
    def composed_mesh_pipeline(
        x: Tensor[(8, 4, 16), "f32"],
        seed: Tensor[(16,), "f32"],
        acc: Tensor[
            (8, 16), "f32",
            (2 @ threads.warp, 4, 16) @ {threads.lane @ P("sum")},
            "rmem",
        ],
        mixed: Tensor[(8, 16), "f32", ShardLayout(layout=Layout((4, 2, 16), None), attrs=(S(0), B(), P("sum")), mesh=Mesh((Topology("cta", 4), Topology("thread", 8)), layout=(4, 2, 4), names=("tile", "warp", "lane"))), "rmem"],
    ):
        with threads:
            with Mesh(("cta",), layout=(4,), names=("tile",)) as cta:
                composed = tf.reshard(
                    x, (8 @ cta.tile, 4 @ threads.warp, 16 @ threads.lane), "rmem"
                )
                staged = tf.reshard(tf.square(composed), (8 @ cta.tile, 4, 16), "smem")
                narrowed = tf.cast(staged, dtype="bf16")
                swapped = tf.transpose(narrowed, perm=(0, 2, 1))
                gathered = tf.reshard(swapped, (8, 16, 4), "gmem")
                seeded = tf.reshard(
                    seed, ((2 @ threads.warp, 4 @ threads.lane, 2), (8, 2, 1)), "rmem"
                )
            folded = tf.reshard(acc, (8 @ threads.warp, 16 @ threads.lane), "rmem")
            summed = tf.reshard(
                mixed, (8, 16), "rmem"
            )
            for _ in range(3):
                folded = tf.square(folded)
                summed = tf.add(summed, summed)
            return (
                gathered,
                tf.reshard(folded, (8, 16), "gmem"),
                tf.reshard(summed, (8, 16), "gmem"),
                tf.reshard(seeded, (16,), "gmem"),
            )

    @func
    def nested_loop_tuple(
        x: Tensor[(8, 16), "f32"],
        weight: Tensor[(8, 16), "f32", ShardLayout(layout=Layout((8, 16), None), attrs=(B(), P("max")), mesh=Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane")))],
    ):
        with Mesh(("thread",), layout=(8,), names=("lane",)) as lanes:
            split = tf.reshard(x, (8 @ lanes.lane, 16), "rmem")
            whole = tf.reshard(x, (8, 16), "rmem")
            for _ in range(3):
                split = tf.square(split)
                whole = tf.add(whole, whole)
            with Mesh(("thread",), layout=(2, 4), names=("warp", "lane")) as thr:
                per_warp = tf.reshard(weight, (8 @ thr.warp, 16), "rmem")
                unfolded = tf.reshard(
                    per_warp, (8, 16), "gmem"
                )
            return (
                tf.reshard(split, (8, 16), "gmem"),
                tf.reshard(whole, (8, 16), "gmem"),
                unfolded,
            )

    @func
    def named_and_out_of_scope(
        x: Tensor[(8, 16), "f32"],
        held: Tensor[(8, 16), "f32", (8 @ ctas.tile, 16), "rmem"],
        frag: Tensor[(16,), "f32", ShardLayout(layout=Layout((2, 4, 2), (8, 2, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane"))), "rmem"],
    ):
        """The two placements sugar cannot state.

        ``frag`` holds the same layout `composed_mesh_pipeline` reshards to,
        but this function never enters that layout's mesh, so nothing here
        binds a name sugar could use. ``escaped`` is authored outside a
        lexical with body and explicitly names a thread ctas. Complete
        constructors preserve those meshes where no lexical alias is available.
        """
        with ctas:
            mine = tf.reshard(x, (8 @ ctas.tile, 16), "rmem")
            escaped = tf.reshard(x, ShardLayout(layout=Layout((2, 4, 16), None), attrs=(S(0), B()), mesh=Mesh((Topology("thread", 8),), layout=(2, 4), names=("warp", "lane"))), "rmem")
            return tf.reshard(mine, (8, 16), "gmem"), held, frag, escaped
