# RUN: tilefoundry analyze %s %t.memory.json --memory --json 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# SCHEDULE_CANDIDATES-DAG: $.lines length = 5
# RUN: tilefoundry schedule candidates %s:ReshardLocations %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[1].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[3].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[4].op = "tf.reshard"

# RUN: json_facts %t.memory.json | filecheck %s --check-prefix=CLIMEM --match-full-lines
# CLIQUIET-NOT: {{.+}}
# CLIMEM: $.functions[0].calls[1].memory.operands[0].read = 256
# CLIMEM: $.functions[0].calls[1].memory.operands[1].write = 256
# CLIMEM: $.functions[0].calls[1].value = "transposed{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[3].memory.traffic.rmem.logical keys = ["read", "write"]
# CLIMEM: $.functions[0].calls[3].memory.traffic.rmem.logical.read = 32
# CLIMEM: $.functions[0].calls[3].memory.traffic.rmem.logical.write = 32
# CLIMEM: $.functions[0].calls[3].value = "exchanged{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[4].memory.buffer_bytes = null
# CLIMEM: $.functions[0].calls[4].memory.communication = {}
# CLIMEM: $.functions[0].calls[4].memory.offsets = []
# CLIMEM: $.functions[0].calls[4].memory.traffic = {}
# CLIMEM: $.functions[0].calls[4].value = "repartitioned{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[5].memory.buffer_bytes = null
# CLIMEM: $.functions[0].calls[5].memory.communication = {}
# CLIMEM: $.functions[0].calls[5].memory.offsets = []
# CLIMEM: $.functions[0].calls[5].memory.traffic = {}
# CLIMEM: $.functions[0].calls[5].value = "same{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[6].memory.buffer_bytes = null
# CLIMEM: $.functions[0].calls[6].memory.communication = {}
# CLIMEM: $.functions[0].calls[6].memory.offsets = []
# CLIMEM: $.functions[0].calls[6].memory.traffic = {}
# CLIMEM: $.functions[0].calls[6].value = "agreed{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[7].memory.buffer_bytes = null
# CLIMEM: $.functions[0].calls[7].memory.communication = {}
# CLIMEM: $.functions[0].calls[7].memory.offsets = []
# CLIMEM: $.functions[0].calls[7].memory.traffic = {}
# CLIMEM: $.functions[0].calls[7].value = "shared_view{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[8].memory.buffer_bytes = null
# CLIMEM: $.functions[0].calls[8].memory.communication = {}
# CLIMEM: $.functions[0].calls[8].memory.offsets = []
# CLIMEM: $.functions[0].calls[8].memory.traffic = {}
# CLIMEM: $.functions[0].calls[8].value = "placed{{(:[0-9]+)?}}"
# CLIMEM: $.functions[0].calls[10].memory.buffer_bytes = 112
# CLIMEM: $.functions[0].calls[10].memory.offsets[0] = {{-?[0-9]+}}
# CLIMEM: $.functions[0].calls[10].memory.operands[0].read = 224
# CLIMEM: $.functions[0].calls[10].memory.operands[1].write = 224
# CLIMEM: $.functions[0].calls[10].value = "shifted{{(:[0-9]+)?}}"

# RUN: roundtrip %s:ReshardLocations

"""Reshards distinguish changed addresses, owners, and views."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 2)))
class ReshardLocations:
    @func
    def gemm(x: Tensor[(8, 8), "f32"], y: Tensor[(8,), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(2,), names=("t",)) as threads:
                shared = tf.reshard(x, Layout((8, 8), (8, 1)), "smem")
                transposed = tf.reshard(shared, Layout((8, 8), (1, 8)), "smem")
                held = tf.reshard(y, ((2 @ threads.t, 4), (4, 1)), "rmem")
                exchanged = tf.reshard(held, ((2, 2 @ threads.t, 2), (4, 2, 1)), "rmem")
                repartitioned = tf.reshard(y, ((2 @ cta.b, 4), (4, 1)), "gmem")
                same = tf.reshard(repartitioned, ((2 @ cta.b, 4), (4, 1)), "gmem")
                agreed = tf.bitcast(shared, Layout((8, 8), (8, 1)))
                shared_view = tf.reshard(agreed, ((2 @ threads.t, 4, 8), (32, 8, 1)), "smem")
                placed = tf.reshard(x, ((2 @ cta.b, 4, 8), (32, 8, 1)), "gmem")
                window = placed[:, 1:8]
                shifted = tf.reshard(window, ((2 @ cta.b, 4, 7), (32, 8, 1)), "gmem")
                return transposed, exchanged, repartitioned, same, shared_view, shifted
