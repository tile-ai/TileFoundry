# RUN: tilefoundry analyze %s:SequentialCarries %t.json --memory --json
# RUN: json_facts %t.json --key /functions/0/calls | filecheck %s --match-full-lines
# RUN: tilefoundry schedule finalize %s:SequentialCarries %t.finalized.py
# RUN: roundtrip %t.finalized.py

# CHECK: $[0].memory.buffer_bytes = 96
# CHECK: $[0].value = "out:{{[0-9]+}}"
# CHECK: $[2].memory.buffer_bytes = null
# CHECK: $[2].memory.offsets = []
# CHECK: $[2].value = "out_2:{{[0-9]+}}"
# CHECK: $[5].memory.buffer_bytes = null
# CHECK: $[5].memory.offsets = []
# CHECK: $[5].value = "out_3:{{[0-9]+}}"
# CHECK: $[8].memory.buffer_bytes = null
# CHECK: $[8].memory.offsets = []
# CHECK: $[8].value = "out_4:{{[0-9]+}}"

"""An insert slice keeps its address through sequential carry loops."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='gemm', target=cuda.Target('nvidia.h200_sxm'),
        topologies=(Topology('cta', 1), Topology('thread', 1)))
class SequentialCarries:
    @func
    def gemm(x: Tensor[(2, 4), 'f32'], y: Tensor[(2, 4), 'f32'], z: Tensor[(2, 4), 'f32']):
        with Mesh(('cta',), layout=(1,), names=('block',)) as _cta:
            with Mesh(('thread',), layout=(1,), names=('lane',)) as _thread:
                out = tf.zeros(Tensor[(6, 4), 'f32'])
                for j in range(2):
                    out = tf.insert_slice(out, x[j:j + 1, :], (j, 0))
                for j in range(2):
                    out = tf.insert_slice(out, y[j:j + 1, :], (2 + j, 0))
                    out = tf.insert_slice(out, z[j:j + 1, :], (4 + j, 0))
                return out
