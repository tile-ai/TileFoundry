# RUN: analyze %s --details allocations | filecheck %s --check-prefix=ALIASES --match-full-lines
# RUN: roundtrip %s --prepare lower > %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LOOP --strict-whitespace --match-full-lines

# LOOP-NOT:{{.*}}for {{.*}}
# LOOP:                for {{.*}} in range(0, 0, 1):
# LOOP-NOT:{{.*}}for {{.*}}
# LOOP-NOT:{{ *}}T.copy({{.*}}
# LOOP:                    T.copy({{.*}})
# LOOP-NOT:{{.*}}for {{.*}}
# LOOP-NOT:{{ *}}T.copy({{.*}})
# LOOP:                T.copy({{.*}})
# LOOP-NOT:{{.*}}for {{.*}}

# ALIASES-NOT: details["ZeroTripCarry.gemm"]{{.*}}.aliases.CARRY_{{(INIT|YIELD)}}{{.*}}.is_identity = false
# ALIASES: details["ZeroTripCarry.gemm"].{{.*}}.aliases.CARRY_YIELD[0].is_identity = true
# ALIASES-NOT: details["ZeroTripCarry.gemm"]{{.*}}.aliases.CARRY_{{(INIT|YIELD)}}{{.*}}.is_identity = false
# ALIASES: details["ZeroTripCarry.gemm"].{{.*}}.aliases.CARRY_INIT[0].is_identity = true
# ALIASES-NOT: details["ZeroTripCarry.gemm"]{{.*}}.aliases.CARRY_{{(INIT|YIELD)}}{{.*}}.is_identity = false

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
