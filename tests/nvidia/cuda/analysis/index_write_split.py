# INDEX: $.functions[0].function_records["compute-cost"].flops.f32.per_unit[0] = 9
# INDEX: $.functions[0].function_records["compute-cost"].topologies[0] = "gpu"

# RUN: roundtrip %s:IndexAddColumns.forward
# RUN: tilefoundry analyze %s:IndexAddColumns.forward %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=INDEX --match-full-lines
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:IndexCopyColumns.forward %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 204

# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 204

"""IndexAdd and IndexCopy into a table split on the axis the index does not address."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=2)
gpu = Topology("gpu", 2)


@module(entry="forward", target=target, topologies=(gpu, Topology("cta", 1)))
class IndexAddColumns:
    gpu = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(
        table: Tensor[(5, 6 @ gpu.shard), "f32"],
        index: Tensor[(3,), "i64"],
        rows: Tensor[(3, 6 @ gpu.shard), "f32"],
    ):
        return tf.index_add(table, index, rows, dim=0)


@module(entry="forward", target=target, topologies=(gpu, Topology("cta", 1)))
class IndexCopyColumns:
    gpu = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(
        table: Tensor[(5, 6 @ gpu.shard), "f32"],
        index: Tensor[(3,), "i64"],
        rows: Tensor[(3, 6 @ gpu.shard), "f32"],
    ):
        return tf.index_copy(table, index, rows, dim=0)
