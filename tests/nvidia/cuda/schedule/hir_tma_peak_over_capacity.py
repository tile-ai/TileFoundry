# RUN: analyze %s:TmaPeakOverCapacity --details schedule-sync | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:TmaPeakOverCapacity --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 233472
# SCHEDULE: details.sync_errors = []
# SCHEDULE: functions[0].function_records.memory.errors length = 1
# SCHEDULE: functions[0].function_records.memory.errors[0] = "smem peak 228.00KiB exceeds capacity 227.00KiB"

# LAUNCH: launch(round_trip,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=233480{{[,)]}}

"""A tensor-map round trip whose staging tile alone exceeds shared memory.

The memory family reports the placed peak above the 227 KiB a CTA may use; the
mbarrier word after it adds no second error.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="round_trip",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class TmaPeakOverCapacity:
    @func
    def round_trip(x: Tensor[(2, 228, 256), "bf16"]) -> Tensor[(2, 228, 256), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                staged = tf.schedule(
                    (x, tf.empty(Tensor[(2, 228, 256), "bf16", (2, 228, 256), "smem"])),
                    op=T.copy_async_tensor(),
                )
                return tf.schedule(
                    (staged, tf.empty(Tensor[(2, 228, 256), "bf16", (2, 228, 256)])),
                    op=T.copy_async_tensor(),
                )
