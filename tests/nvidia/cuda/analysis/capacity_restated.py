# RUN: roundtrip %s:Tight
# RUN: tilefoundry analyze %s:Tight %t.tight.json --memory --performance --json
# RUN: json_facts %t.tight.json | filecheck %s --check-prefix=TIGHT --match-full-lines
# RUN: tilefoundry analyze %s:Tight --memory | filecheck %s --check-prefix=TEXT
# RUN: tilefoundry analyze %s:Roomy %t.roomy.json --memory --performance --json
# RUN: json_facts %t.roomy.json --key /functions/0/function_records/memory/lifetimes > %t.roomy.lifetimes
# RUN: json_facts %t.roomy.json | filecheck %s --check-prefix=ROOMY --match-full-lines
# RUN: tilefoundry analyze %s:Roomier %t.roomier.json --memory --json
# RUN: json_facts %t.roomier.json --key /functions/0/function_records/memory/lifetimes > %t.roomier.lifetimes
# RUN: diff %t.roomy.lifetimes %t.roomier.lifetimes

# TIGHT: $.functions[0].function_records.memory.errors[0] = "smem peak 206.25KiB exceeds capacity 103.12KiB"
# TIGHT: $.functions[0].function_records.memory.peaks[1].peak_bytes = 211200
# TIGHT: $.functions[0].function_records.performance.timeline.end_ns = {{[1-9][0-9]*}}
# TEXT: #   error="smem peak 206.25KiB exceeds capacity 103.12KiB"
# ROOMY: $.functions[0].function_records.memory.errors = []
# ROOMY: $.functions[0].function_records.memory.solver_status = "feasible"
# ROOMY: $.functions[0].function_records.performance.timeline.end_ns = {{[1-9][0-9]*}}

"""One shared tile per CTA, on H200s that state three shared-memory capacities."""

from dataclasses import replace

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")


def _shared(capacity):
    return cuda.Target(_H200.device, architecture=replace(_H200.architecture, shared_memory_per_cta_bytes=capacity))



@module(entry="split", target=_shared(105_600), topologies=(Topology("cta", 132),))
class Tight:
    @func
    def split(source: Tensor[(1056, 6600), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            local = tf.reshard(source, (1056 @ cta.tile, 6600), "smem")
            return tf.add(local, local)


@module(entry="split", target=_shared(422_400), topologies=(Topology("cta", 132),))
class Roomy:
    @func
    def split(source: Tensor[(1056, 6600), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            local = tf.reshard(source, (1056 @ cta.tile, 6600), "smem")
            return tf.add(local, local)


@module(entry="split", target=_shared(845_000), topologies=(Topology("cta", 132),))
class Roomier:
    @func
    def split(source: Tensor[(1056, 6600), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            local = tf.reshard(source, (1056 @ cta.tile, 6600), "smem")
            return tf.add(local, local)
