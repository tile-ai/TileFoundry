# RUN: roundtrip %s --prepare lower > %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LOOP --strict-whitespace --match-full-lines

# LOOP-NOT:{{.*}}for {{.*}}
# LOOP:                T.copy(x, [[CARRY:[a-zA-Z_][a-zA-Z0-9_]*]])
# LOOP-NEXT:                for {{.*}} in range(0, 0, 1):
# LOOP-NOT:{{.*}}for {{.*}}
# LOOP-NOT:{{ *}}T.copy({{.*}}
# LOOP:                    T.copy(x, [[CARRY]])
# LOOP-NOT:{{.*}}for {{.*}}
# LOOP-NOT:{{ *}}T.copy({{.*}})
# LOOP:                T.copy([[CARRY]], out)
# LOOP-NOT:{{.*}}for {{.*}}

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class ZeroTripCarry:
    @func
    def gemm(x: Tensor[(4,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as thread:
                acc = tf.schedule((x, tf.empty(Tensor[(4,), "f32", "rmem"])), op=T.copy())
                for k in range(0):
                    acc = tf.schedule((x, tf.empty(Tensor[(4,), "f32", "rmem"])), op=T.copy())
                return tf.schedule((acc, tf.empty(Tensor[(4,), "f32"])), op=T.copy())
