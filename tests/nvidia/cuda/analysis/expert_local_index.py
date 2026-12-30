# RUN: roundtrip %s:ExpertLocalIndex
# RUN: tilefoundry analyze %s:ExpertLocalIndex %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry autodiff %s:ExpertLocalIndex %t.py --wrt x
# RUN: gradients %s:ExpertLocalIndex %t.py:ExpertLocalIndexForward %t.py:ExpertLocalIndexBackward --wrt x --rtol 0.0001 --atol 0.00001
# RUN: roundtrip %t.py:ExpertLocalIndexForward
# RUN: tilefoundry analyze %t.py:ExpertLocalIndexForward %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE0FORWARD --match-full-lines
# RUN: roundtrip %t.py:ExpertLocalIndexBackward
# RUN: tilefoundry analyze %t.py:ExpertLocalIndexBackward %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE0BACKWARD --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 928

# CASE0FORWARD: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0FORWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 928

# CASE0BACKWARD: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0BACKWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1296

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
