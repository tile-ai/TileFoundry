# RUN: roundtrip %s:MeshCaptureOutside
# RUN: not tilefoundry schedule finalize %s:MeshCaptureOutside %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL
# RUN: not tilefoundry schedule candidates %s:MeshCaptureOutside %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# RUN: tilefoundry analyze %s:MeshCaptureOutside %t.memory.json --memory --json
# RUN: json_facts %t.memory.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# REFUSAL: {{^}}tilefoundry: error: {{.*}}Copy dst and Copy dst reach one global element

"""Capture storage written by a two-CTA region in a later one-CTA region."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 32)))
class MeshCaptureOutside:
    @func
    def gemm(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(2,), names=("block",)) as _first:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _writer:
                shared = tf.schedule((x, tf.empty(Tensor[(32,), "f32"])), op=T.copy())
        with Mesh(("cta",), layout=(1,), names=("block",)) as _second:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _reader:
                return tf.schedule((shared, tf.empty(Tensor[(32,), "f32"])), op=T.copy())
