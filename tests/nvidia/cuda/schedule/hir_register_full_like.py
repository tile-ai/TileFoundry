# RUN: analyze %s:RegisterFullLike --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:RegisterFullLike --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:RegisterFullLike --reload

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 65
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 65
# SCHEDULE: details.smem_peak = null

"""Materialize a register FullLike consumed by Where and a copy."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RegisterFullLike:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(8,), "f32", "gmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                held = tf.schedule((x, tf.empty(Tensor[(8,), "f32", (8,), "rmem"])), op=T.copy())
                low = tf.full_like(held, value=-1e999)
                selected = tf.where(held > 0.0, held, low)
                return tf.schedule((selected, tf.empty(Tensor[(8,), "f32", (8,), "gmem"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
