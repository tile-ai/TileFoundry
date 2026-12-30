# RUN: tilefoundry schedule finalize %s %t.storage.py
# RUN: filecheck %s --input-file %t.storage.py --check-prefix=STORAGE --match-full-lines --strict-whitespace
# STORAGE:    def update([[SRC:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[X:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[DST:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}]):
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE-NOT:                {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:                identity([[SRC]], [[SRC]])
# STORAGE-NOT:                {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:                [[VALUE:[a-z_][a-z0-9_]*]] = T.alloc_tensor(tensor_type=Tensor[(1, 4), "f32", "rmem"])
# STORAGE:                [[VIEW:[a-z_][a-z0-9_]*]] = T.tensor_view(T.ptr_of([[SRC]]), layout=(1, 4), shape=(1, 4))
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                T.copy([[VIEW]], [[VALUE]])
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                [[WINDOW:[a-z_][a-z0-9_]*]] = T.tensor_view(
# STORAGE-NEXT:                    T.ptr_of([[DST]][1:1 + 1, 0:0 + 4]), layout=(1, 4), shape=(1, 4)
# STORAGE-NEXT:                )
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE:                T.copy([[VALUE]], [[WINDOW]])
# STORAGE-NOT:{{ *}}T.copy({{.*}}
# STORAGE-NOT:                {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:    def gemm([[GSRC:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[GX:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}], [[GDST:[a-z_][a-z0-9_]*]]: Tensor[{{.*}}]):
# STORAGE-NOT:            {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:            update([[GSRC]], [[GX]], [[GDST]])
# STORAGE-NOT:            {{[a-z_][a-z0-9_]*}}({{.*}}
# STORAGE:    def gemm_host(

# RUN: roundtrip %s --prepare lower > %t.lowered.py
# RUN: roundtrip %t.lowered.py

"""Read the output through an identity call before the callee update."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class InplaceOutputUpdate:
    @func
    def identity(out: Tensor[(2, 4), "f32"]):
        return out

    @func
    def update(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                old = identity(out)
                row = tf.schedule((old[0:1, :], tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                return tf.insert_slice(old, row, (1, 0))

    @func
    def gemm(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            return update(out, x)
