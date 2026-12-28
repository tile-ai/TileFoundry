# RUN: tilefoundry analyze %s:CapturedInsertUpdate %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:CapturedInsertUpdate %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 24
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 24

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:CapturedInsertUpdate %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=CARRY --strict-whitespace --match-full-lines
# CARRY:        x: Tensor[{{.*}}], idx: Tensor[{{.*}}], [[CARRY:[a-z_][a-z0-9_]*]]: Tensor[(2, 4), "bf16", "smem"]
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                    T.fill([[CARRY]], 0.0)
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                for [[ROW:[a-z_][a-z0-9_]*]] in range(0, 2, 1):
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                        [[UPDATE:[a-z_][a-z0-9_]*]] = T.tensor_view(
# CARRY-NEXT:                            [[OFFSET:[0-9]+]], dtype="bf16", storage="smem", layout=(1, 4), shape=(1, 4)
# CARRY-NEXT:                        )
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                        T.copy_async(x, [[UPDATE]], {{.*}})
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                            [[READ:[a-z_][a-z0-9_]*]] = T.tensor_view(
# CARRY-NEXT:                                [[OFFSET]], dtype="bf16", storage="smem", layout=(1, 4), shape=(1, 4)
# CARRY-NEXT:                            )
# CARRY:                            [[WINDOW:[a-z_][a-z0-9_]*]] = T.tensor_view(
# CARRY-NEXT:                                T.ptr_of([[CARRY]]{{\[}}[[ROW]]:[[ROW]] + 1, 0:0 + 4]), layout=(1, 4), shape=(1, 4)
# CARRY-NEXT:                            )
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}
# CARRY:                            T.copy([[READ]], [[WINDOW]])
# CARRY-NOT:{{ *}}T.copy{{(_async)?}}({{.*}}

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                for r in range(0, 2, 1):
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with [[MESH0]][:1] as scope_1:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])

"""Write a scheduled row captured by a nested scope into its carried tile.

Allocation binds the indexed copy to the tile's destination window. Lowering
uses that decision at the producer, before entering the capturing scope.
"""

from tilefoundry import func, module
from tilefoundry.dsl import Mesh, T, Tensor, Topology, tf
from tilefoundry.ir import types
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class CapturedInsertUpdate:
    @func
    def gemm(
        x: Tensor[(4, 4), "bf16"], idx: Tensor[(2,), "i64"]
    ) -> Tensor[(2, 4), "bf16", "smem"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                tile = tf.zeros(Tensor[(2, 4), "bf16", types.Layout((2, 4), (4, 1)), "smem"])
                for r in range(2):
                    row_dst = tf.empty(
                        Tensor[
                            (1, 4), "bf16",
                            (1, 4),
                            "smem",
                        ],
                    )
                    with threads[0:1] as _writer:
                        row = tf.schedule(
                            (x, row_dst, idx[r : r + 1]),
                            op=T.copy_async(fill=0),
                        )
                    with threads[:] as _carry:
                        tile = tf.insert_slice(tile, row, (r, 0))
                result = tile
        return result
