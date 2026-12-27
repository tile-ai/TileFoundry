# RUN: analyze %s:CallChain | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry autodiff %s:CallChain %t.py --wrt x,w
# RUN: as_script %t.py:CallChainForward %t.py:CallChainBackward > %t.reprinted.py
# RUN: diff %t.py %t.reprinted.py
# RUN: gradients %s:CallChain %t.py:CallChainForward %t.py:CallChainBackward --wrt x,w --rtol 0.0001 --atol 0.00001
# RUN: roundtrip %t.py:CallChainForward
# RUN: analyze %t.py:CallChainForward | filecheck %s --check-prefix=CASE0FORWARD --match-full-lines
# RUN: roundtrip %t.py:CallChainBackward
# RUN: analyze %t.py:CallChainBackward | filecheck %s --check-prefix=CASE0BACKWARD --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 2048
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE0FORWARD: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0FORWARD: functions[0].function_records.memory.peaks[0].peak_bytes = 2820

# CASE0BACKWARD: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0BACKWARD: functions[0].function_records.memory.peaks[0].peak_bytes = 5648

"""A function that calls a function that calls a function, on two H200s.

Differentiating it saves each callee's values inside its caller's, so the
generated Forward returns a tuple three levels deep.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="forward", target=cuda.Target("nvidia.h200_sxm", device_count=2), topologies=(Topology("gpu", 2), Topology("cta", 1)))
class CallChain:
    mesh = Mesh(("gpu",), (2,), names=("dp",))

    @func
    def inner(x: Tensor[(8 @ mesh.dp, 16), "f32", "gmem"], w: Tensor[(16, 16), "f32", (16, 16), "gmem"]):
        with mesh:
            return tf.silu(tf.matmul(x, w))

    @func
    def middle(x: Tensor[(8 @ mesh.dp, 16), "f32", "gmem"], w: Tensor[(16, 16), "f32", (16, 16), "gmem"]):
        with mesh:
            return inner(x, w) * inner(x * x, w)

    @func
    def forward(x: Tensor[(8 @ mesh.dp, 16), "f32", "gmem"], w: Tensor[(16, 16), "f32", (16, 16), "gmem"]):
        with mesh:
            return tf.reduce(middle(x, w) + x, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)
