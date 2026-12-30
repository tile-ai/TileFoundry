# RUN: tilefoundry analyze %s:TmaWordsOverCapacity %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaWordsOverCapacity %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].peak_bytes = 232448

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:TmaWordsOverCapacity %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE-DAG: $.functions[0].function_records.memory.errors = []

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
