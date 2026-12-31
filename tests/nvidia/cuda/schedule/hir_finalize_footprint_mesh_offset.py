# RUN: roundtrip %s:FootprintMeshCoord
# RUN: tilefoundry analyze %s:FootprintMeshCoord %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 2
# RUN: tilefoundry schedule candidates %s:FootprintMeshCoord %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 128
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 256
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:FootprintMeshCoord %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}Copy dst and Copy src reach one global element

"""Print a loop footprint reading rows other CTAs wrote, at mesh-coordinate offsets."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = 4
R = 32


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", N), Topology("thread", R)),
)
class FootprintMeshCoord:
    @func
    def gemm(x: Tensor[(N * R,), "f32"]):
        with Mesh(("cta",), layout=(N,), names=("m",)) as cta:
            out = tf.empty(Tensor[(N * R,), "f32"])
            with Mesh(("thread",), layout=(R,), names=("row",)) as rows:
                r0 = cta.m * R
                t = tf.schedule(
                    (x[r0 : r0 + R], tf.empty(Tensor[(R,), "f32", ((R @ rows.row,), (1,)) @ {cta.m @ V()}, "rmem"])),
                    op=T.copy(),
                )
                y = tf.schedule((t + t, tf.empty(Tensor[(R,), "f32", (R,)])), op=T.copy())
                out = tf.insert_slice(out, y, (r0,))
        with Mesh(("cta",), layout=(N,), names=("m",)) as cta2:
            res = tf.empty(Tensor[(N * R,), "f32"])
            with Mesh(("thread",), layout=(R,), names=("row",)) as rows2:
                acc = tf.zeros(Tensor[(R,), "f32", ((R @ rows2.row,), (1,)), "rmem"])
                for n in range(N):
                    u = tf.schedule(
                        (out[n * R : n * R + R], tf.empty(Tensor[(R,), "f32", ((R @ rows2.row,), (1,)), "rmem"])),
                        op=T.copy(),
                    )
                    acc = acc + u
                z = tf.schedule((acc, tf.empty(Tensor[(R,), "f32", (R,)])), op=T.copy())
                res = tf.insert_slice(res, z, (cta2.m * R,))
        return res
