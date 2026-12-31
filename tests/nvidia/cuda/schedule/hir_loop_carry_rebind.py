# RUN: tilefoundry analyze %s:LoopCarryWindow %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:LoopCarryWindow %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 96
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 96
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:LoopCarryWindow %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

"""Retain the inner accumulator tie when its initializer adopts an output window."""

from tilefoundry import func, module
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LoopCarryWindow:
    @func
    def gemm(x: Tensor[(4, 4), "f32"]) -> Tensor[(4, 4), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                out = tf.zeros(Tensor[(4, 4), "f32", "rmem"])
                for m in range(2):
                    acc = tf.zeros(Tensor[(2, 4), "f32", "rmem"])
                    for k in range(3):
                        part = tf.schedule(
                            (x[2 * m : 2 * m + 2, :], tf.empty(Tensor[(2, 4), "f32", "rmem"])),
                            op=T.copy(),
                        )
                        acc = acc + part
                    out = tf.insert_slice(out, acc, (2 * m, 0))
                output = tf.zeros(Tensor[(4, 4), "f32"])
                return tf.insert_slice(output, out, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
