# RUN: tilefoundry analyze %s:RegisterFullLike %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 2
# RUN: tilefoundry schedule candidates %s:RegisterFullLike %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 65
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 65
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:RegisterFullLike %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:RegisterFullLike
# RUN: roundtrip %s:NonzeroBF16 --prepare lower
# RUN: roundtrip %s:NonzeroF16 --prepare lower
# RUN: execute %s:NonzeroF16
# RUN: roundtrip %s:NonzeroF32 --prepare lower
# RUN: roundtrip %s:NonzeroI32 --prepare lower
# RUN: execute %s:NonzeroI32

"""Materialize a register FullLike consumed by Where and a copy."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RegisterFullLike:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(8,), "f32", "gmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                held = tf.schedule((x, tf.empty(Tensor[(8,), "f32", (8,), "rmem"])), op=T.copy())
                low = tf.full_like(held, value=-1e999)
                selected = tf.where(held > 0.0, held, low)
                return tf.schedule((selected, tf.empty(Tensor[(8,), "f32", (8,), "gmem"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}


def nonzero_full_like(dtype, value):
    @module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
            topologies=(Topology("cta", 1), Topology("thread", 1)))
    class NonzeroFullLike:
        @func
        def gemm(x: Tensor[(8,), dtype]):
            with Mesh(("cta",), layout=(1,), names=("b",)):
                with Mesh(("thread",), layout=(1,), names=("t",)):
                    held = tf.schedule((x, tf.empty(Tensor[(8,), dtype, "rmem"])), op=T.copy())
                    filled = tf.full_like(held, value=value)
                    return tf.schedule((filled, tf.empty(Tensor[(8,), dtype])), op=T.copy())

    return NonzeroFullLike


NonzeroBF16 = nonzero_full_like("bf16", 1.5)
NonzeroF16 = nonzero_full_like("f16", 0.1)
NonzeroF32 = nonzero_full_like("f32", 1)
NonzeroI32 = nonzero_full_like("i32", -1.5)
