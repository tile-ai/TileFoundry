# RUN: analyze %s:ModuleInstances --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:ModuleInstances --contracts > %t.lowered.py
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

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 384
# SCHEDULE: details.smem_peak = null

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
