# RUN: analyze %s:LoopVariableRebound --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:LoopVariableRebound --contracts > %t.lowered.py

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 64
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 64
# SCHEDULE: details.smem_peak = null

"""Keep a tensor alive across a loop which reuses its authored name."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class LoopVariableRebound:
    @func
    def gemm(x: Tensor[(2, 4), "f32"]) -> Tensor[(2, 4), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _threads:
                u = tf.zeros(Tensor[(2, 4), "f32", (2, 4), "rmem"])
                acc = tf.schedule((x, tf.empty(Tensor[(2, 4), "f32", (2, 4), "rmem"])), op=T.copy())
                for u in range(2):
                    part = tf.schedule((x, tf.empty(Tensor[(2, 4), "f32", (2, 4), "rmem"])), op=T.copy())
                    acc = tf.schedule((acc[:, :], part, acc), op=T.binary(kind=BinaryKind.ADD))
                return tf.insert_slice(u, acc, (0, 0))
