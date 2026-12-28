# RUN: analyze %s:StagedNested --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:StagedNested --contracts > %t.lowered.py

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:32#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 96
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 96
# SCHEDULE: details.smem_peak = 32

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for i in range(0, 2, 1):
# SYNC0:                    for j in range(0, 3, 1):
# SYNC0:                        T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with [[MESH0]][:1] as scope_1:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy({{.*}}

"""Own a staged ring outside both HIR loops and index by linear iteration."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class StagedNested:
    @func
    def gemm(x: Tensor[(6, 8), "bf16"]) -> Tensor[(6, 8), "bf16", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(6, 8), "bf16", "rmem"])
                for i in range(2):
                    for j in range(3):
                        ring = tf.empty(Tensor[(1, 8), "bf16", Layout((1, 8), (8, 1)), "smem"], buffers=2)
                        with threads[0:1] as _writer:
                            row = tf.schedule((x[3 * i + j:3 * i + j + 1, :], ring), op=T.copy_async())
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "bf16", (1, 8), "rmem"])), op=T.copy())
                        acc = tf.insert_slice(acc, held, (3 * i + j, 0))
                return acc
