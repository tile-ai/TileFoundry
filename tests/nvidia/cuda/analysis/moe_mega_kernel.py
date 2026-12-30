# BRANCH: def routed_expert(
# BRANCH: with cta[:120] as [[R:[a-z_0-9]+]]:
# BRANCH: placed = tf.relu(local)  # Tensor[(120, 64), "f32", (120 @ [[R]].tile, 64)]
# BRANCH: def shared_expert(
# BRANCH: with cta[120:] as [[S:[a-z_0-9]+]]:
# BRANCH: placed = tf.square(local)  # Tensor[(120, 64), "f32", (12 @ [[S]].tile, 10, 64)]

# RUN: roundtrip %s:MoEMegaKernel.experts
# RUN: tilefoundry analyze %s:MoEMegaKernel.experts %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json --key /source | filecheck %s --check-prefix=BRANCH
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:MoEMegaKernel.routed_expert %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:MoEMegaKernel.shared_expert %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# RUN: tilefoundry analyze %s:MoEMegaKernel --compute-cost --memory --roofline --performance | filecheck %s --check-prefix=TEXT
# RUN: tilefoundry analyze %s:MoEMegaKernel --compute-cost --memory --roofline --performance --operands | filecheck %s --check-prefix=OPERANDS
# RUN: json_facts %t.analysis1.json --key /functions/0/totals | filecheck %s --check-prefix=TOTALS --match-full-lines
# RUN: json_facts %t.analysis1.json --key /functions/0/calls/0/value | filecheck %s --check-prefix=V0

# TEXT: # analysis target=nvidia.h200_sxm module=MoEMegaKernel function=experts topology=cta
# TEXT-NEXT: # selection requested=compute-cost,memory,roofline,performance executed=compute-cost,memory,roofline,performance
# TEXT-NEXT: # compute-cost flops=f32:23040@logical,1029120@total,8384@cta precision=exact
# TEXT-NEXT: # memory traffic=gmem:r120.00KiB/w90.00KiB@logical,r7.79MiB/w3.93MiB@total,r62.75KiB/w32.75KiB@cta footprint=tokens:2.50KiB;routed_expert::placed:30.25KiB;shared_expert::placed:32.50KiB;v2:30.00KiB footprint-precision=exact peak=gmem:90.00KiB persistent=gmem:30.00KiB
# TEXT-NOT: operands=
# TEXT: v0 = routed_expert(tokens)  # Tensor[(120, 64), "f32"]; {{.*}}; performance=[0,1)
# TEXT: # analysis target=nvidia.h200_sxm module=MoEMegaKernel function=routed_expert topology=cta
# TEXT: # memory traffic=gmem:r30.00KiB/w30.00KiB@logical,r30.00KiB/w30.00KiB@total,r256B/w256B@cta
# OPERANDS: operands=0:r30.00KiB/w0;result:r0/w30.00KiB
# TOTALS: $.flops.f32 = 1029120
# V0: v0:{{[0-9]+}}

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
