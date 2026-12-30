# RUN: tilefoundry analyze %s:ZeroTripInsertSlice %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:ZeroTripInsertSlice %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 16
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 16
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:ZeroTripInsertSlice %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:                for {{.*}} in range(0, 0, 1):
# GUARD-NOT:{{.*}}for {{.*}}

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
