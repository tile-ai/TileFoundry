# RUN: analyze %s:ExpertLocalIndex | filecheck %s --check-prefix=CASE0
# RUN: tilefoundry autodiff %s:ExpertLocalIndex %t.py --wrt x
# RUN: gradients %s:ExpertLocalIndex %t.py:ExpertLocalIndexForward %t.py:ExpertLocalIndexBackward --wrt x --rtol 0.0001 --atol 0.00001
# RUN: as_script %t.py:ExpertLocalIndexForward
# RUN: analyze %t.py:ExpertLocalIndexForward | filecheck %s --check-prefix=CASE0FORWARD
# RUN: as_script %t.py:ExpertLocalIndexBackward
# RUN: analyze %t.py:ExpertLocalIndexBackward | filecheck %s --check-prefix=CASE0BACKWARD

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 928,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE0FORWARD: "function_records": {
# CASE0FORWARD: "memory": {
# CASE0FORWARD: "peaks": [
# CASE0FORWARD-NOT: "memory_level":
# CASE0FORWARD: "memory_level": "gmem",
# CASE0FORWARD-NEXT: "peak_bytes": 928,

# CASE0BACKWARD: "function_records": {
# CASE0BACKWARD: "memory": {
# CASE0BACKWARD: "peaks": [
# CASE0BACKWARD-NOT: "memory_level":
# CASE0BACKWARD: "memory_level": "gmem",
# CASE0BACKWARD-NEXT: "peak_bytes": 1296,

"""Expert parallel with each GPU's own index: pick rows, then add them back.

Each GPU holds its own slots, so `tf.local` reads them as a Varying index. The
picked rows and the rows added back are then Varying too: every GPU computes
its own expert's part, and nothing moves between GPUs.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

P, E, C, K = 2, 8, 8, 4


@module(
    entry="forward",
    target=cuda.Target("nvidia.h200_sxm", device_count=P),
    topologies=(Topology("gpu", P), Topology("cta", 1)),
)
class ExpertLocalIndex:
    mesh = Mesh(("gpu",), (P,), names=("ep",))

    @func
    def forward(x: Tensor[(E, C), "f32", "gmem"], slot: Tensor[(P @ mesh.ep, K), "i32", "gmem"]):
        with mesh:
            idx = tf.reshape(tf.local(slot), (K,))
            rows = tf.zeros(Tensor[(E, C), "f32"])
            picked = tf.index_select(x, idx, dim=0)
            back = tf.index_add(rows, idx, picked, dim=0)
            return back * back
