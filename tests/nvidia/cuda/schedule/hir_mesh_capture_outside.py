# RUN: analyze %s:MeshCaptureOutside --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not lower %s:MeshCaptureOutside --contracts 2>&1 | filecheck %s --check-prefix=REFUSAL

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = null

# REFUSAL: {{^}}Error: {{.*}}Copy dst and Copy dst reach one global element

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
