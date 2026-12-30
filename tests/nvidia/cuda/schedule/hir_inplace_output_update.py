# RUN: roundtrip %s:InplaceOutputUpdate
# RUN: tilefoundry schedule finalize %s %t.storage.py
# RUN: not tilefoundry schedule candidates %s:InplaceOutputUpdate %t.candidates2.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 16
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: filecheck %s --input-file %t.storage.py --check-prefix=STORAGE --match-full-lines --strict-whitespace
# STORAGE:    def update([[SRC:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[X:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[DST:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}]):
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                [[VALUE:[a-z_][a-z0-9_]*]] = T.alloc_tensor(tensor_type=Tensor[(1, 4), "f32", "rmem"])
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                T.copy([[X]], [[VALUE]])
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                [[WINDOW:[a-z_][a-z0-9_]*]] = T.tensor_view(
# STORAGE-NEXT:                    T.ptr_of([[DST]][1:1 + 1, 0:0 + 4]), layout=(1, 4), shape=(1, 4)
# STORAGE-NEXT:                )
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                T.copy([[VALUE]], [[WINDOW]])
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:    def gemm([[GSRC:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[GX:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[GDST:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}]):
# STORAGE-NOT:            {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:            update([[GSRC]], [[GX]], [[GDST]])
# STORAGE-NOT:            {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:    def gemm_host(

# RUN: tilefoundry analyze %s %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=ALIASES --match-full-lines
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: filecheck %s --input-file %t.storage.py --check-prefix=LAUNCH

# ALIASES-DAG: $.functions[0].calls[0].memory.buffer_bytes = null
# ALIASES-DAG: $.functions[0].calls[0].memory.offsets = []
# ALIASES-DAG: $.functions[1].calls[2].memory.buffer_bytes = null
# ALIASES-DAG: $.functions[1].calls[2].memory.offsets = []
# ALIASES-DAG: $.functions[1].calls[2].memory.operands[0].name = "out"
# ALIASES-DAG: $.functions[1].calls[2].memory.operands[3].write = 16

"""Retain a callee update whose result shares its input output buffer."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class InplaceOutputUpdate:
    @func
    def update(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                row = tf.schedule((x, tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                updated = tf.insert_slice(out, row, (1, 0))
                return updated

    @func
    def gemm(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            result = update(out, x)
            return result

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
