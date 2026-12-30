# RUN: roundtrip %s:StagedDynamicInner
# RUN: tilefoundry analyze %s:StagedDynamicInner %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:StagedDynamicInner %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 16
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 16
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:StagedDynamicInner %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}a barrier is needed inside loop 'j'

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
