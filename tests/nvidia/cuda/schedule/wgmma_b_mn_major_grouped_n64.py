# RUN: tilefoundry analyze %s:GroupedMnMajorB %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:GroupedMnMajorB %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 32768
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 18432

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:GroupedMnMajorB %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SLOTS

# SLOTS: [[LHS:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# SLOTS-NEXT: 10240,
# SLOTS-NEXT: dtype="bf16",
# SLOTS-NEXT: storage="smem",
# SLOTS-NEXT: layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
# SLOTS-NEXT: shape=(64, 16),
# SLOTS: T.copy(a, [[LHS]])
# SLOTS: [[RHS:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# SLOTS-NEXT: 0,
# SLOTS-NEXT: dtype="bf16",
# SLOTS-NEXT: storage="smem",
# SLOTS-NEXT: layout=Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 0, 1))) | Swizzle(3, 3, 3),
# SLOTS-NEXT: shape=(16, 128),

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                ("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                rhs_pointer = T.ptr_of({{.*}})
# SYNC0-NEXT:                [[ACC:[a-zA-Z_][a-zA-Z0-9_]*]] = T.tensor_view({{.*}}
# SYNC0-NEXT:                    acc_pointer,
# SYNC0-NEXT:                    layout=ShardLayout(
# SYNC0-NEXT:                    layout=Layout((4, 2, 8, 8, 4, 2), (16, 8, 1, 512, 128, 64)),
# SYNC0-NEXT:                    attrs=(V(), S(0), S(2), S(4)),
# SYNC0-NEXT:                    mesh=[[MESH0]],
# SYNC0:                T.tiled_mma({{.*}}
# SYNC0-NEXT:                    [[ACC]],

"""Preserve MN-major B unit modes when two groups issue n64 WGMMA tiles."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

A = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), 16), ((512, 64), 1)))
B = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 1024, 1))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 256)))
class GroupedMnMajorB:
    @func
    def gemm(a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 128), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as threads:
                with threads[0, 0, 0, 0] as _writer:
                    lhs = tf.schedule((a, tf.empty(Tensor[(64, 16), "bf16", A, "smem"])), op=T.copy())
                    rhs = tf.schedule((b, tf.empty(Tensor[(16, 128), "bf16", B, "smem"])), op=T.copy())
                acc = tf.zeros(Tensor[(64, 128), "f32", ((4 @ threads.warp, 2, 8 @ threads.lane8, 2 @ threads.group, 8, 4 @ threads.lane4, 2), (16, 8, 1, 4096, 512, 128, 64)), "rmem"])
                result = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=64, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN)))
                out = tf.zeros(Tensor[(64, 128), "f32"])
                return tf.insert_slice(out, result, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=18432{{[,)]}}
