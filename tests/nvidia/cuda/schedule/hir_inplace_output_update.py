# RUN: lower %s > %t.storage.py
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

# RUN: analyze %s --details allocations | filecheck %s --check-prefix=ALIASES --match-full-lines
# RUN: analyze %s:InplaceOutputUpdate --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:InplaceOutputUpdate --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# ALIASES: details["InplaceOutputUpdate.gemm"].result.address_alias.is_identity = true
# ALIASES: details["InplaceOutputUpdate.gemm"].result.address_alias.target = "out"
# ALIASES: details["InplaceOutputUpdate.update"].updated.address_alias.is_identity = true
# ALIASES: details["InplaceOutputUpdate.update"].updated.address_alias.target = "out"
# ALIASES: details["InplaceOutputUpdate.update"].updated.aliases.INSERT_SLICE[0].is_identity = true
# ALIASES: details["InplaceOutputUpdate.update"].updated.aliases.INSERT_SLICE[0].target = "out_3"
# ALIASES: functions[0].calls[0].memory.buffer_bytes = null
# ALIASES: functions[0].calls[0].memory.offsets = []
# ALIASES: functions[1].calls[2].memory.buffer_bytes = null
# ALIASES: functions[1].calls[2].memory.offsets = []

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 16
# SCHEDULE: details.smem_peak = null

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
