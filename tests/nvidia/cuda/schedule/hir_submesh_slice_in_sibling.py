# REQUIRES: sm89
# RUN: execute %s:Sm89SubmeshSliceInSibling
# RUN: not tilefoundry schedule candidates %s:SubmeshSliceInSibling %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32

# RUN: tilefoundry analyze %s:SubmeshSliceInSibling %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:SubmeshSliceInSibling %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

"""A shared slice produced in one thread submesh remains usable in its sibling."""
from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 64)))
class SubmeshSliceInSibling:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(4,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(64,), names=("t",)) as threads:
                with threads[:1] as _producer:
                    shared = tf.schedule((x, tf.empty(Tensor[(8,), "f32", (8,), "smem"])), op=T.copy())
                    tile = shared[:4]
                with threads[32:] as _consumer:
                    return tf.schedule((tile, tf.empty(Tensor[(4,), "f32"])), op=T.copy())


Sm89SubmeshSliceInSibling = _replace_target(SubmeshSliceInSibling, target=cuda.Target("nvidia.rtx_6000_ada"))

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=32{{[,)]}}
