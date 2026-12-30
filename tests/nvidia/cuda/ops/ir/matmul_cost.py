# RUN: roundtrip %s:KmKn
# RUN: tilefoundry analyze %s:KmKn %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: json_facts %t.0.json --key /source | filecheck %s --check-prefix=TYPE0
# RUN: tilefoundry analyze %s:KmNk %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines
# RUN: json_facts %t.1.json --key /source | filecheck %s --check-prefix=TYPE1
# RUN: tilefoundry analyze %s:MkKn %t.2.json --compute-cost --memory --json
# RUN: json_facts %t.2.json | filecheck %s --check-prefix=COST2 --match-full-lines
# RUN: json_facts %t.2.json --key /source | filecheck %s --check-prefix=TYPE2
# RUN: tilefoundry analyze %s:MkNk %t.3.json --compute-cost --memory --json
# RUN: json_facts %t.3.json | filecheck %s --check-prefix=COST3 --match-full-lines
# RUN: json_facts %t.3.json --key /source | filecheck %s --check-prefix=TYPE3
# RUN: tilefoundry analyze %s:BatchFromBroadcastRhs %t.4.json --compute-cost --memory --json
# RUN: json_facts %t.4.json | filecheck %s --check-prefix=COST4 --match-full-lines
# RUN: tilefoundry analyze %s:CtaProjectionUsesSplitRhsBatch %t.5.json --compute-cost --memory --json
# RUN: json_facts %t.5.json | filecheck %s --check-prefix=COST5 --match-full-lines
# RUN: tilefoundry analyze %s:Fp8OperandsCountTheirFlopsAndWriteTheWiderResult %t.6.json --compute-cost --memory --json
# RUN: json_facts %t.6.json | filecheck %s --check-prefix=COST6 --match-full-lines
# RUN: tilefoundry analyze %s:KmNkProjectionReadsTheMappedKAxis %t.7.json --compute-cost --memory --json
# RUN: json_facts %t.7.json | filecheck %s --check-prefix=COST7 --match-full-lines
# RUN: tilefoundry analyze %s:ReplicatedRectangularProjectionCountsTheWholeResult %t.8.json --compute-cost --memory --json
# RUN: json_facts %t.8.json | filecheck %s --check-prefix=COST8 --match-full-lines

# TYPE0: result =
# TYPE0: # Tensor[(2, 4), "f32"]{{(;.*)?}}{{$}}
# TYPE0-NEXT: return result
# COST0: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 48
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 48
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 48
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 3
# COST0: $.functions[0].calls[0].memory.operands[0].read = 24
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 48
# COST0: $.functions[0].calls[0].memory.operands[1].write = 0
# COST0: $.functions[0].calls[0].memory.operands[2].read = 0
# COST0: $.functions[0].calls[0].memory.operands[2].write = 32
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 72
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 72
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 72
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# TYPE1: result =
# TYPE1: # Tensor[(2, 4), "f32"]{{(;.*)?}}{{$}}
# TYPE1-NEXT: return result
# COST1: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 48
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 48
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 48
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST1: $.functions[0].calls[0].memory.operands length = 3
# COST1: $.functions[0].calls[0].memory.operands[0].read = 24
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 48
# COST1: $.functions[0].calls[0].memory.operands[1].write = 0
# COST1: $.functions[0].calls[0].memory.operands[2].read = 0
# COST1: $.functions[0].calls[0].memory.operands[2].write = 32
# COST1: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 72
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 72
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.read = 72
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# TYPE2: result =
# TYPE2: # Tensor[(2, 4), "f32"]{{(;.*)?}}{{$}}
# TYPE2-NEXT: return result
# COST2: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 48
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 48
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 48
# COST2: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST2: $.functions[0].calls[0].memory.operands length = 3
# COST2: $.functions[0].calls[0].memory.operands[0].read = 24
# COST2: $.functions[0].calls[0].memory.operands[0].write = 0
# COST2: $.functions[0].calls[0].memory.operands[1].read = 48
# COST2: $.functions[0].calls[0].memory.operands[1].write = 0
# COST2: $.functions[0].calls[0].memory.operands[2].read = 0
# COST2: $.functions[0].calls[0].memory.operands[2].write = 32
# COST2: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST2: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 72
# COST2: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 72
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST2: $.functions[0].calls[0].memory.traffic.gmem.total.read = 72
# COST2: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# TYPE3: result =
# TYPE3: # Tensor[(2, 4), "f32"]{{(;.*)?}}{{$}}
# TYPE3-NEXT: return result
# COST3: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST3: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 48
# COST3: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST3: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 48
# COST3: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 48
# COST3: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST3: $.functions[0].calls[0].memory.operands length = 3
# COST3: $.functions[0].calls[0].memory.operands[0].read = 24
# COST3: $.functions[0].calls[0].memory.operands[0].write = 0
# COST3: $.functions[0].calls[0].memory.operands[1].read = 48
# COST3: $.functions[0].calls[0].memory.operands[1].write = 0
# COST3: $.functions[0].calls[0].memory.operands[2].read = 0
# COST3: $.functions[0].calls[0].memory.operands[2].write = 32
# COST3: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST3: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 72
# COST3: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST3: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST3: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 72
# COST3: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST3: $.functions[0].calls[0].memory.traffic.gmem.total.read = 72
# COST3: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# COST4: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST4: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 120
# COST4: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST4: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 120
# COST4: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 120
# COST4: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST4: $.functions[0].calls[0].memory.operands length = 3
# COST4: $.functions[0].calls[0].memory.operands[0].read = 16
# COST4: $.functions[0].calls[0].memory.operands[0].write = 0
# COST4: $.functions[0].calls[0].memory.operands[1].read = 240
# COST4: $.functions[0].calls[0].memory.operands[1].write = 0
# COST4: $.functions[0].calls[0].memory.operands[2].read = 0
# COST4: $.functions[0].calls[0].memory.operands[2].write = 60
# COST4: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST4: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 256
# COST4: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 60
# COST4: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST4: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 256
# COST4: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 60
# COST4: $.functions[0].calls[0].memory.traffic.gmem.total.read = 256
# COST4: $.functions[0].calls[0].memory.traffic.gmem.total.write = 60
# COST5: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST5: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 120
# COST5: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST5: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 24
# COST5: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 24
# COST5: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST5: $.functions[0].calls[0].memory.operands length = 3
# COST5: $.functions[0].calls[0].memory.operands[0].read = 16
# COST5: $.functions[0].calls[0].memory.operands[0].write = 0
# COST5: $.functions[0].calls[0].memory.operands[1].read = 240
# COST5: $.functions[0].calls[0].memory.operands[1].write = 0
# COST5: $.functions[0].calls[0].memory.operands[2].read = 0
# COST5: $.functions[0].calls[0].memory.operands[2].write = 60
# COST5: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST5: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 256
# COST5: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 60
# COST5: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST5: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 64
# COST5: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 12
# COST5: $.functions[0].calls[0].memory.traffic.gmem.total.read = 64
# COST5: $.functions[0].calls[0].memory.traffic.gmem.total.write = 12
# COST6: $.functions[0].calls[0]["compute-cost"].flops keys = ["fp8e4m3"]
# COST6: $.functions[0].calls[0]["compute-cost"].flops.fp8e4m3.logical = 48
# COST6: $.functions[0].calls[0]["compute-cost"].flops.fp8e4m3.per_unit length = 1
# COST6: $.functions[0].calls[0]["compute-cost"].flops.fp8e4m3.per_unit[0] = 48
# COST6: $.functions[0].calls[0]["compute-cost"].flops.fp8e4m3.total = 48
# COST6: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST6: $.functions[0].calls[0].memory.operands length = 3
# COST6: $.functions[0].calls[0].memory.operands[0].read = 6
# COST6: $.functions[0].calls[0].memory.operands[0].write = 0
# COST6: $.functions[0].calls[0].memory.operands[1].read = 12
# COST6: $.functions[0].calls[0].memory.operands[1].write = 0
# COST6: $.functions[0].calls[0].memory.operands[2].read = 0
# COST6: $.functions[0].calls[0].memory.operands[2].write = 32
# COST6: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST6: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 18
# COST6: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST6: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST6: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 18
# COST6: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST6: $.functions[0].calls[0].memory.traffic.gmem.total.read = 18
# COST6: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# COST7: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST7: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 240
# COST7: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST7: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 48
# COST7: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 48
# COST7: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST7: $.functions[0].calls[0].memory.operands length = 3
# COST7: $.functions[0].calls[0].memory.operands[0].read = 160
# COST7: $.functions[0].calls[0].memory.operands[0].write = 0
# COST7: $.functions[0].calls[0].memory.operands[1].read = 120
# COST7: $.functions[0].calls[0].memory.operands[1].write = 0
# COST7: $.functions[0].calls[0].memory.operands[2].read = 0
# COST7: $.functions[0].calls[0].memory.operands[2].write = 48
# COST7: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST7: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 280
# COST7: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 48
# COST7: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST7: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 56
# COST7: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 48
# COST7: $.functions[0].calls[0].memory.traffic.gmem.total.read = 56
# COST7: $.functions[0].calls[0].memory.traffic.gmem.total.write = 48
# COST8: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST8: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 96
# COST8: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST8: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 96
# COST8: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 96
# COST8: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST8: $.functions[0].calls[0].memory.operands length = 3
# COST8: $.functions[0].calls[0].memory.operands[0].read = 32
# COST8: $.functions[0].calls[0].memory.operands[0].write = 0
# COST8: $.functions[0].calls[0].memory.operands[1].read = 48
# COST8: $.functions[0].calls[0].memory.operands[1].write = 0
# COST8: $.functions[0].calls[0].memory.operands[2].read = 0
# COST8: $.functions[0].calls[0].memory.operands[2].write = 96
# COST8: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST8: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 80
# COST8: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 96
# COST8: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST8: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 80
# COST8: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 96
# COST8: $.functions[0].calls[0].memory.traffic.gmem.total.read = 80
# COST8: $.functions[0].calls[0].memory.traffic.gmem.total.write = 96

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class KmKn:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(3, 4), 'f32']):
        result = tf.matmul(x0, x1, a_layout='KM')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class KmNk:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(4, 3), 'f32']):
        result = tf.matmul(x0, x1, a_layout='KM', b_layout='NK')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class MkKn:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(3, 4), 'f32']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class MkNk:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(4, 3), 'f32']):
        result = tf.matmul(x0, x1, b_layout='NK')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class BatchFromBroadcastRhs:

    @func
    def run(x0: Tensor[(1, 1, 4), 'f32'], x1: Tensor[(5, 4, 3), 'f32']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 5),))
class CtaProjectionUsesSplitRhsBatch:
    cta = Mesh(('cta',), layout=(5,), names=('g',))

    @func
    def run(x0: Tensor[(1, 1, 4), 'f32'], x1: Tensor[(5, 4, 3), 'f32', (5 @ cta.g, 4, 3)]):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Fp8OperandsCountTheirFlopsAndWriteTheWiderResult:

    @func
    def run(x0: Tensor[(2, 3), 'fp8e4m3'], x1: Tensor[(3, 4), 'fp8e4m3']):
        result = tf.matmul(x0, x1, out_dtype='f32')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 5),))
class KmNkProjectionReadsTheMappedKAxis:
    cta = Mesh(('cta',), layout=(5,), names=('g',))

    @func
    def run(x0: Tensor[(10, 4), 'f32', (5 @ cta.g, 2, 4)], x1: Tensor[(3, 10), 'f32', (3, 5 @ cta.g, 2)]):
        result = tf.matmul(x0, x1, a_layout='KM', b_layout='NK')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 5),))
class ReplicatedRectangularProjectionCountsTheWholeResult:
    cta = Mesh(('cta',), layout=(5,), names=('g',))

    @func
    def run(x0: Tensor[(4, 2), 'f32', ShardLayout(layout=Layout((4, 2), (2, 1)), attrs=(B(),), mesh=cta)], x1: Tensor[(2, 6), 'f32', ShardLayout(layout=Layout((2, 6), (6, 1)), attrs=(B(),), mesh=cta)]):
        result = tf.matmul(x0, x1)
        return result
