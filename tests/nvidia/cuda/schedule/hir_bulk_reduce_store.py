# RUN: roundtrip %s:BulkReduceStore
# RUN: tilefoundry analyze %s:BulkReduceStore %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:BulkReduceStore %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:BulkReduceStore %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}Fill tensor and Fill tensor reach one global element

"""Reduce two CTA partial sums from shared memory into an explicit global destination."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2), Topology("thread", 32)))
class BulkReduceStore:
    @func
    def gemm():
        with Mesh(("cta",), layout=(2,), names=("k",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                part_s = tf.zeros(Tensor[(64, 64), "f32", (64, 64) @ {cta.k @ P("sum")}, "smem"])
                dq0 = tf.zeros(Tensor[(64, 64), "f32"])
                return tf.schedule((part_s, dq0), op=T.copy_reduce_async_tensor())
