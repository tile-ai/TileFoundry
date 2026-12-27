# RUN: analyze %s:ChildWeight --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:ChildWeight --contracts > %t.lowered.py

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:32#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 384
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 384
# SCHEDULE: details.smem_peak = null

"""Inline a child whose captured weight remains a ConstTensor parameter.

Only the parent is a file-level Module; it retains the child in its slot.
"""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run")
class Child:
    @func
    def run(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]) -> Tensor[(32,), "f32", "rmem"]:
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _threads:
            held = tf.schedule((x, tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
            wr = tf.schedule((w, tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
            result = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
            return tf.schedule((held, wr, result), op=T.binary(kind=BinaryKind.MUL))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class ChildWeight:
    scaled = Child

    @func
    def gemm(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _a:
            with Mesh(("thread",), layout=(32,), names=("l",)) as _t:
                return scaled(x)


del Child
