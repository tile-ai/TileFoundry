# RUN: roundtrip %s --prepare lower > %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LOWER --match-full-lines

# LOWER: {{ *}}[[BASE:[A-Za-z_][A-Za-z0-9_]*]] = T.alloc_tensor(
# LOWER-NEXT: {{ *}}tensor_type=Tensor[{{.*}}@ {{[A-Za-z_][A-Za-z0-9_]*}}.col), "rmem"]
# LOWER-NOT: {{.*}}T.ptr_of([[BASE]][{{[^,]*}}, {{(?![^+]*\+ 16\])[^\n]*}}
# LOWER: {{ *}}T.ptr_of([[BASE]][{{[^,]*}}, 0:0 + 16]),
# LOWER-NOT: {{.*}}T.ptr_of([[BASE]][{{[^,]*}}, {{(?![^+]*\+ 16\])[^\n]*}}

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 16)))
class RegisterRows:
    @func
    def gemm(x: Tensor[(16,16), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(16,), names=("col",)) as th:
                held = tf.schedule((x, tf.empty(Tensor[(16,16), "f32", (16,16 @ th.col), "rmem"])), op=T.copy())
                out = tf.zeros(Tensor[(16,16), "f32"])
                for i in range(16):
                    out = tf.insert_slice(out, held[i:i+1, :], (i,0))
                return out
