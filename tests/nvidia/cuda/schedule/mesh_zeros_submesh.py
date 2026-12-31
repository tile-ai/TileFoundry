# RUN: tilefoundry analyze %s:MeshZerosSubmesh %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:MeshZerosSubmesh %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].peak_bytes = 128

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:MeshZerosSubmesh %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with [[MESH0]][:16] as scope_1:
# SYNC0:                    with Mesh(
# SYNC0-NEXT:                        ("thread",), layout=ComposedLayout(
# SYNC0-NEXT:    inner=None,
# SYNC0-NEXT:    offset=0,
# SYNC0-NEXT:    outer=Layout((1,), (1,)),
# SYNC0-NEXT:), names=("writer",)
# SYNC0-NEXT:                    ) as threads:
# SYNC0:                        T.fill({{.*}}

"""Fill shared storage only in the submesh containing its zeros operation."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class MeshZerosSubmesh:
    @func
    def gemm(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:16] as _half:
                    tile = tf.zeros(Tensor[(32,), "f32", Layout((32,), (1,)), "smem"])
                return tf.schedule((tile, tf.empty(Tensor[(32,), "f32"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=128{{[,)]}}
