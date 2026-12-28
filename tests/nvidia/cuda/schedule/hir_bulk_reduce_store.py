# RUN: analyze %s:BulkReduceStore --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not lower %s:BulkReduceStore --contracts 2>&1 | filecheck %s --check-prefix=REFUSAL

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 16384

# REFUSAL: {{^}}Error: {{.*}}Fill tensor and Fill tensor reach one global element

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
