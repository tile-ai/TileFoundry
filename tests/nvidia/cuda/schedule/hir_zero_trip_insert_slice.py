# RUN: analyze %s:ZeroTripInsertSlice --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:ZeroTripInsertSlice --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:                for {{.*}} in range(0, 0, 1):
# GUARD-NOT:{{.*}}for {{.*}}

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 16
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 16
# SCHEDULE: details.smem_peak = null

"""Keep a zero-trip loop while giving its InsertSlice the destination's address."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 1)))
class ZeroTripInsertSlice:
    @func
    def gemm(x: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                out = tf.zeros(Tensor[(2, 4), "f32"])
                for _i in range(0):
                    row = tf.schedule((x, tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                    out = tf.insert_slice(out, row, (0, 0))
                return out

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
