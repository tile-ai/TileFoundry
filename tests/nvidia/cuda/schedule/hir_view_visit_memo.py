# RUN: analyze %s:ViewVisitMemo --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:ViewVisitMemo --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}
# GUARD:                {{.*}} = T.tensor_view({{.*}} shape=(1,))
# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}
# GUARD:                {{.*}} = T.tensor_view({{.*}} shape=())
# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}
# GUARD:                {{.*}} = T.tensor_view(T.ptr_of(x),{{.*}} shape=(16, 8))
# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}
# GUARD:                {{.*}} = T.tensor_view(
# GUARD-NEXT:                    {{.*}} shape=(1, 8)
# GUARD-NEXT:                )
# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}
# GUARD:                T.copy({{.*}}, out)
# GUARD-NOT:{{.*}}T.tensor_view({{.*}}
# GUARD-NOT:{{ *}}T.{{[a-z_]+}}({{.*}}

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 32
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 32
# SCHEDULE: details.smem_peak = null

"""Keep authored identity views while forwarding region operands without wrappers."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class ViewVisitMemo:
    @func
    def gemm(x: Tensor[(16, 8), "f32"], index: Tensor[(1,), "i64"]) -> Tensor[(1, 8), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                row = index[0]
                identity = tf.reshape(x, (16, 8))
                window = identity[row:row + 1, :]
                return tf.schedule((window, tf.empty(Tensor[(1, 8), "f32", "rmem"])), op=T.copy())
