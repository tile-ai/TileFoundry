# RUN: analyze %s:CtaSubmeshThreadScope --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:CtaSubmeshThreadScope --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["thread@0:128#0"]
# SCHEDULE: details.rmem_peaks["thread@0:128#0"] = 512
# SCHEDULE: details.smem_peak = null

"""A thread scope inside a CTA submesh retains the same thread positions."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 4), Topology("thread", 128)))
class CtaSubmeshThreadScope:
    @func
    def gemm(x: Tensor[(4, 32), "f32"]) -> Tensor[(4, 32), "f32"]:
        with Mesh(("cta",), layout=(2, 2), names=("b", "c")) as cta:
            with cta[:1, :1] as _part:
                with Mesh(("thread",), layout=(4, 32), names=("w", "t")) as threads:
                    held = tf.schedule((x, tf.empty(Tensor[(4, 32), "f32", (4 @ threads.w, 32 @ threads.t), "rmem"])), op=T.copy())
                    return tf.schedule((held, tf.empty(Tensor[(4, 32), "f32"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
