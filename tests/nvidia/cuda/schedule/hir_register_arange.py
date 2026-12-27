# RUN: analyze %s:RegisterArange --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:RegisterArange --contracts > %t.lowered.py

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 64
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 64
# SCHEDULE: details.smem_peak = null

"""Materialize a register Arange before copying it to its output."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RegisterArange:
    @func
    def gemm(x: Tensor[(8,), "i32"]) -> Tensor[(8,), "i32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                indices = tf.arange(Tensor[(8,), "i32", "rmem"])
                return tf.schedule((indices, tf.empty(Tensor[(8,), "i32", (8,), "rmem"])), op=T.copy())
