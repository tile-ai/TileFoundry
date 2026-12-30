# RUN: tilefoundry analyze %s:ChildWeight %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:ChildWeight %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 384
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 384
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:ChildWeight %t.lowered.py
# RUN: roundtrip %t.lowered.py

"""Inline a child whose captured weight remains a ConstTensor parameter.

Only the parent is a file-level Module; it retains the child in its slot.
"""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run")
class Child:
    @func
    def run(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]) -> Tensor[(32,), "f32", "rmem"]:
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _threads:
            held = tf.schedule((x, tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
            wr = tf.schedule((w, tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
            result = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
            return tf.schedule((held, wr, result), op=T.binary(kind=BinaryKind.MUL))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class ChildWeight:
    scaled = Child

    @func
    def gemm(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _a:
            with Mesh(("thread",), layout=(32,), names=("l",)) as _t:
                return scaled(x)


del Child
