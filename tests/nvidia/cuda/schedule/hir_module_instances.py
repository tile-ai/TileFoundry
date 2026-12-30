# RUN: tilefoundry analyze %s:ModuleInstances %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:ModuleInstances %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 384
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:ModuleInstances %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=FUNCTIONS --match-full-lines --strict-whitespace
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=CALLS --match-full-lines --strict-whitespace
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=CALLCOUNT --match-full-lines --strict-whitespace

# FUNCTIONS-NOT:{{.*}}@{{(prim_func|func)}}({{.*}}
# FUNCTIONS:    @prim_func({{.*}})
# FUNCTIONS-NOT:{{.*}}@{{(prim_func|func)}}({{.*}}
# FUNCTIONS:    @prim_func({{.*}})
# FUNCTIONS-NOT:{{.*}}@{{(prim_func|func)}}({{.*}}
# FUNCTIONS:    @prim_func({{.*}})
# FUNCTIONS-NOT:{{.*}}@{{(prim_func|func)}}({{.*}}
# FUNCTIONS:    @prim_func({{.*}})
# FUNCTIONS-NOT:{{.*}}@{{(prim_func|func)}}({{.*}}

# GUARD:    layers = ModuleList([[CHILD:[a-zA-Z_0-9]+]], 3)
# GUARD-NEXT:    mm = [[CHILD]]
# GUARD:    def gemm(
# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:            for [[INDEX:[a-zA-Z_0-9]+]] in range({{.*}}):
# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:                layers[[[INDEX]]]({{.*}})
# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:    @prim_func(target=cpu.Target())
# CALLS:    def gemm(
# CALLS-DAG:{{ +}}layers[{{[a-zA-Z_][a-zA-Z_0-9]*}}]({{.*}})
# CALLS-DAG:{{ +}}mm({{.*}})
# CALLS-DAG:{{ +}}mm({{.*}})
# CALLS-DAG:{{ +}}layers[0]({{.*}})
# CALLS-DAG:{{ +}}helper({{.*}})
# CALLS:    @prim_func(target=cpu.Target())
# CALLCOUNT:    def gemm(
# CALLCOUNT-COUNT-5:{{ *}}{{(?!T\.)[a-zA-Z_][a-zA-Z_0-9.]*(\[.*\])?}}({{.*}}
# CALLCOUNT-NOT:{{ *}}{{(?!T\.)[a-zA-Z_][a-zA-Z_0-9.]*(\[.*\])?}}({{.*}}
# CALLCOUNT:    @prim_func(target=cpu.Target())

"""Retain indexed, repeated, constant-index, and local calls to scheduled definitions."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


def _program():
    @module(
        entry="run",
        target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)),
    )
    class ScheduledScale:
        @func
        def run(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                    value_dst = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
                    value = tf.schedule((x, value_dst), op=T.copy())
                    weight_dst = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
                    weight = tf.schedule((w, weight_dst), op=T.copy())
                    scaled_dst = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
                    scaled = tf.schedule((value, weight, scaled_dst), op=T.binary(kind=BinaryKind.MUL))
                    out = tf.zeros(Tensor[(32,), "f32", None, "gmem"])
                    return tf.insert_slice(out, scaled, (0,))

    @module(
        entry="gemm",
        target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)),
    )
    class ModuleInstances:
        layers = ModuleList(ScheduledScale, 3)
        mm = ScheduledScale

        @func
        def helper(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
            """A local call passes even an unused constant parameter explicitly."""
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                    value_dst = tf.empty(Tensor[(32,), "f32", (32,), "rmem"])
                    value = tf.schedule((x, value_dst), op=T.copy())
                    out = tf.zeros(Tensor[(32,), "f32", None, "gmem"])
                    return tf.insert_slice(out, value, (0,))

        @func
        def gemm(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                    out = tf.empty(Tensor[(32,), "f32", None, "gmem"])
                    state = tf.schedule((x, out), op=T.copy())
                for i in range(3):
                    updated = layers[i](state)
                    with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                        state = tf.schedule((updated, state), op=T.copy())
                x = mm(mm(state))
                x = layers[0](x)
                return helper(x, w)


    return ModuleInstances


ModuleInstances = _program()

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
