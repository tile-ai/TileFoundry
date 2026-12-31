# RUN: roundtrip %s:AlignedContractionCtaProjection
# RUN: tilefoundry analyze %s:AlignedContractionCtaProjection %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: tilefoundry analyze %s:GroupedCtaBatchProjection %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines
# RUN: tilefoundry analyze %s:GroupedGlobal %t.2.json --compute-cost --memory --json
# RUN: json_facts %t.2.json | filecheck %s --check-prefix=COST2 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 10368
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 5184
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 5184
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 4
# COST0: $.functions[0].calls[0].memory.operands[0].read = 1024
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 576
# COST0: $.functions[0].calls[0].memory.operands[1].write = 0
# COST0: $.functions[0].calls[0].memory.operands[2].read = 16
# COST0: $.functions[0].calls[0].memory.operands[2].write = 0
# COST0: $.functions[0].calls[0].memory.operands[3].read = 0
# COST0: $.functions[0].calls[0].memory.operands[3].write = 576
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 1616
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 576
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 816
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 576
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 816
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 576
# COST1: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 8640
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 4320
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 4320
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST1: $.functions[0].calls[0].memory.operands length = 4
# COST1: $.functions[0].calls[0].memory.operands[0].read = 1568
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 432
# COST1: $.functions[0].calls[0].memory.operands[1].write = 0
# COST1: $.functions[0].calls[0].memory.operands[2].read = 24
# COST1: $.functions[0].calls[0].memory.operands[2].write = 0
# COST1: $.functions[0].calls[0].memory.operands[3].read = 0
# COST1: $.functions[0].calls[0].memory.operands[3].write = 960
# COST1: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 2024
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 960
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 1240
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 480
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.read = 1240
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.write = 480
# COST2: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 8640
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 8640
# COST2: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 8640
# COST2: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST2: $.functions[0].calls[0].memory.operands length = 4
# COST2: $.functions[0].calls[0].memory.operands[0].read = 1568
# COST2: $.functions[0].calls[0].memory.operands[0].write = 0
# COST2: $.functions[0].calls[0].memory.operands[1].read = 432
# COST2: $.functions[0].calls[0].memory.operands[1].write = 0
# COST2: $.functions[0].calls[0].memory.operands[2].read = 24
# COST2: $.functions[0].calls[0].memory.operands[2].write = 0
# COST2: $.functions[0].calls[0].memory.operands[3].read = 0
# COST2: $.functions[0].calls[0].memory.operands[3].write = 960
# COST2: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST2: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 2024
# COST2: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 960
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 2024
# COST2: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 960
# COST2: $.functions[0].calls[0].memory.traffic.gmem.total.read = 2024
# COST2: $.functions[0].calls[0].memory.traffic.gmem.total.write = 960

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 2),))
class AlignedContractionCtaProjection:
    cta = Mesh(('cta',), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 2 @ cta.g, 2, 8, 8)], x1: Tensor[(4, 4, 3, 3), 'f32', (4, 2 @ cta.g, 2, 3, 3)], x2: Tensor[(4,), 'f32', (4,) @ {cta.g @ P('sum')}]):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 2),))
class GroupedCtaBatchProjection:
    cta = Mesh(('cta',), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32', (2 @ cta.g, 4, 7, 7)], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class GroupedGlobal:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result
