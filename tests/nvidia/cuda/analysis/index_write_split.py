# RUN: analyze %s:IndexAddColumns.forward --cli-source %s:IndexAddColumns.forward | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:IndexCopyColumns.forward --cli-source %s:IndexCopyColumns.forward | filecheck %s --check-prefix=CASE1

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 204,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 204,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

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
