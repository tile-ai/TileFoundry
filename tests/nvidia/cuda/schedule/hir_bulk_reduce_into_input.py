# RUN: tilefoundry analyze %s:BulkReduceIntoInput %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:BulkReduceIntoInput %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:BulkReduceIntoInput %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:BulkReduceIntoInput --reload
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD-NOT:{{.*}}T.cuda.copy_reduce_async_tensor_store({{.*}}
# GUARD:            with Mesh((Topology("thread", 32),), layout=(32,), names={{.*}}) as {{.*}}:
# GUARD:                T.cuda.copy_reduce_async_tensor_store({{.*}})
# GUARD-NOT:{{.*}}T.cuda.copy_reduce_async_tensor_store({{.*}}

"""Reduce two CTA partial sums into a global destination the caller zeroes and passes in."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2), Topology("thread", 32)),
)
class BulkReduceIntoInput:
    @func
    def gemm(dq0: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("k",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                part_s = tf.zeros(Tensor[(64, 64), "f32", (64, 64) @ {cta.k @ P("sum")}, "smem"])
                return tf.schedule((part_s, dq0), op=T.copy_reduce_async_tensor())

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=16384{{[,)]}}
