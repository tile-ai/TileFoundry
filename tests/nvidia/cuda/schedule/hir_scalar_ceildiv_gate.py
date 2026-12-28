# RUN: analyze %s:ScalarCeildivGate --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:ScalarCeildivGate --contracts > %t.lowered.py

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["cta@0:4#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:4#0"] = 32
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 32
# SCHEDULE: details.smem_peak = null

"""Round-trip a scalar ceildiv whose numerator is a mesh coordinate."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

NB = 2


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 4), Topology("thread", 1)))
class ScalarCeildivGate:
    @func
    def gemm(x: Tensor[(64,), "f32"]) -> Tensor[(8,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(4,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                gate = ceildiv(cta.b, NB)
                return tf.schedule((x[gate:gate + 8], tf.empty(Tensor[(8,), "f32", (8,) @ {cta.b @ V()}, "rmem"])), op=T.copy())
