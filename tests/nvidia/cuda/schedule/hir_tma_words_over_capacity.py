# RUN: analyze %s:TmaWordsOverCapacity --details schedule-sync | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:TmaWordsOverCapacity --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 232448
# SCHEDULE: details.sync_errors length = 1
# SCHEDULE: details.sync_errors[0] = "the mbarrier words end smem at 227.01KiB, above capacity 227.00KiB"
# SCHEDULE: functions[0].function_records.memory.errors = []

# LAUNCH: launch(round_trip,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=232456{{[,)]}}

"""A tensor-map round trip whose staging tile fills shared memory exactly.

The tile alone fits the 227 KiB a CTA may use; the mbarrier word its load
completes on does not.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="round_trip",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class TmaWordsOverCapacity:
    @func
    def round_trip(x: Tensor[(2, 227, 256), "bf16"]) -> Tensor[(2, 227, 256), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                staged = tf.schedule(
                    (x, tf.empty(Tensor[(2, 227, 256), "bf16", (2, 227, 256), "smem"])),
                    op=T.copy_async_tensor(),
                )
                return tf.schedule(
                    (staged, tf.empty(Tensor[(2, 227, 256), "bf16", (2, 227, 256)])),
                    op=T.copy_async_tensor(),
                )
