# RUN: tilefoundry analyze %s:MoEMegaKernel.experts %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:MoEMegaKernel.routed_expert %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:MoEMegaKernel.shared_expert %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 92160

# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 30976

# CASE2: $.functions[0].function_records.memory.peaks length = 1
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 33280

"""Two same-Module experts on disjoint slices of one CTA topology."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
_CTA = (Topology("cta", 132),)


@module(entry="experts", target=_H200, topologies=_CTA)
class MoEMegaKernel:
    """Two same-Module experts on disjoint slices of one CTA topology.

    Each branch names its slice with a nested ``Mesh`` scope and reshards into
    it, so the slice reaches the branch primitive's result type rather than
    staying a lexical scope nothing recorded. Each reshards back to the whole
    topology outside its slice, so the two values the join consumes are placed
    the same way and their combination means something.
    """

    @func
    def routed_expert(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            with cta[:120] as routed:
                local = tf.reshard(tokens, (120 @ routed.tile, 64), "gmem")
                placed = tf.relu(local)
            return tf.reshard(placed, (120, 64), "gmem")

    @func
    def shared_expert(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            with cta[120:] as shared:
                local = tf.reshard(tokens, (120 @ shared.tile, 64), "gmem")
                placed = tf.square(local)
            return tf.reshard(placed, (120, 64), "gmem")

    @func
    def experts(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as _whole:
            return tf.add(routed_expert(tokens), shared_expert(tokens))
