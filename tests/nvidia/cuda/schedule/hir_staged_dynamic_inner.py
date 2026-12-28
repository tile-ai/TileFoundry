# RUN: analyze %s:StagedDynamicInner --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not lower %s:StagedDynamicInner --contracts 2>&1 | filecheck %s --check-prefix=REFUSAL

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:32#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 16
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 16
# SCHEDULE: details.smem_peak = 32

# REFUSAL: {{^}}Error: {{.*}}a barrier is needed inside loop 'j'

"""Keep a continuous staged ordinal when the inner loop depends on its thread."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class StagedDynamicInner:
    @func
    def gemm(x: Tensor[(1, 8), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(1, 8), "bf16", (1, 8) @ {threads.lane @ V()}, "rmem"])
                for i in range(2):
                    for j in range(threads.lane):
                        ring = tf.empty(
                            Tensor[(1, 8), "bf16", Layout((1, 8), (8, 1)), "smem"], buffers=2
                        )
                        with threads[0:1] as _writer:
                            row = tf.schedule((x, ring), op=T.copy_async())
                        held = tf.schedule(
                            (row, tf.empty(Tensor[(1, 8), "bf16", (1, 8), "rmem"])), op=T.copy()
                        )
                        acc = tf.insert_slice(acc, held, (0, 0))
                return acc
