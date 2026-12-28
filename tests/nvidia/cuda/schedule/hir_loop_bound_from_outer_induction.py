# RUN: analyze %s:LoopStart --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:LoopStart --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["thread@0:32#0"]
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 256
# SCHEDULE: details.smem_peak = null

"""Start an inner range with arithmetic on the outer induction variable."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = 8
R = 32


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", R)))
class LoopStart:
    @func
    def gemm(x: Tensor[(2 * N * R,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("one",)) as _cta:
            with Mesh(("thread",), layout=(R,), names=("lane",)) as th:
                acc = tf.zeros(Tensor[(R,), "f32", ((R @ th.lane,), (1,)), "rmem"])
                for t in range(N):
                    for n in range((t * 3) // 2, 2 * N):
                        u = tf.schedule((x[n * R : n * R + R], tf.empty(Tensor[(R,), "f32", ((R @ th.lane,), (1,)), "rmem"])), op=T.copy())
                        acc = acc + u
                return tf.schedule((acc, tf.empty(Tensor[(R,), "f32", (R,)])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
