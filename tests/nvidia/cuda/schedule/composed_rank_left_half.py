# RUN: roundtrip %s --prepare lower > %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LOWER --match-full-lines

# LOWER: {{.*}}layout=(8, 8, 16, 4) | Swizzle(3, 3, 3), shape=(8, 8, 16, 4)

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class ComposedReshape:
    @func
    def gemm(x: Tensor[(64,128), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as thread:
                layout = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8,8),(2,4,16)), ((512,64),(4096,16,1))))
                shared = tf.schedule((x, tf.empty(Tensor[(64,128), "bf16", layout, "smem"])), op=T.copy())
                reshaped = tf.reshape(shared[:,0:0+64], (8,8,16,4))
                return tf.schedule((reshaped, tf.empty(Tensor[(8,8,16,4), "bf16", "rmem"])), op=T.copy())
