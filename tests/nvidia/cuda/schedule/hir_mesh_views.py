# RUN: tilefoundry analyze %s:MeshViews %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 4
# RUN: tilefoundry schedule candidates %s:MeshViews %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 256
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 256
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 256
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:MeshViews %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

"""Materialize captured slice, sharded bitcast and transpose in their consumer."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class MeshViews:
    @func
    def gemm(x: Tensor[(4, 8), "f32"]) -> Tensor[(8, 4), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8), names=("row", "col")) as producer:
                held = tf.schedule(
                    (x, tf.empty(Tensor[(4, 8), "f32", ((4 @ producer.row, 8 @ producer.col), (8, 1)), "rmem"])),
                    op=T.copy(),
                )
                sliced = held[:, :]
                recast = tf.bitcast(sliced, ((4 @ producer.row, 8 @ producer.col), (8, 1)))
                transposed = tf.transpose(recast, perm=(1, 0))
            with Mesh(("thread",), layout=(4, 8), names=("row", "col")) as _reader:
                mixed = sliced + recast
                moved = tf.transpose(mixed, perm=(1, 0))
            with Mesh(("thread",), layout=(8, 4), names=("row", "col")) as _consumer:
                output = tf.zeros(Tensor[(8, 4), "f32"])
                result = transposed + moved
                return tf.insert_slice(output, result, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
