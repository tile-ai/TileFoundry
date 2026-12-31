# RUN: roundtrip %s:OneCta
# RUN: tilefoundry analyze %s %t.json --compute-cost --performance --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK-DAG: $.functions[0].calls[0].performance.timeline.end_ns = 66108
# CHECK-DAG: $.functions[0].calls[1].performance.timeline.end_ns = 66625
# CHECK-DAG: $.functions[0].calls[1].performance.timeline.start_ns = 66108
# CHECK-DAG: $.functions[0].calls[2].performance.timeline.end_ns = 67142
# CHECK-DAG: $.functions[0].calls[2].performance.timeline.start_ns = 66625
# CHECK-DAG: $.functions[0].calls[3].performance.timeline.end_ns = 67659
# CHECK-DAG: $.functions[0].calls[3].performance.timeline.start_ns = 67142
# CHECK-DAG: $.functions[0].calls[4].performance.timeline.end_ns = 69725
# CHECK-DAG: $.functions[0].calls[4].performance.timeline.start_ns = 67659

"""CTA rates projected from the H200 device facts.

2 * 256**3 f32 FLOPs at floor(67e12 / 132) FLOP/s take 66108 ns.
256**2 integer, predicate and select ops at 126893939394 op/s each take 517 ns.
256**2 special ops at 31723484848 op/s take 2066 ns.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class OneCta:
    @func
    def run(a: Tensor[(256, 256), "f32"], b: Tensor[(256, 256), "f32"], x: Tensor[(256, 256), "i32", "rmem"], y: Tensor[(256, 256), "f32", "rmem"]):
        with Mesh(("cta",), layout=(1,)):
            product = tf.matmul(a, b)
            integer = x + x
            mask = tf.cmp_gt(integer, x)
            selected = tf.where(mask, integer, x)
            special = tf.exp2(y)
            return product, selected, special
