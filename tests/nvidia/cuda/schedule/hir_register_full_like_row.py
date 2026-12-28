# RUN: analyze %s:RegisterFullLikeRow --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:RegisterFullLikeRow --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:RegisterFullLikeRow --reload
# RUN: as_script %t.lowered.py > %t.reprinted.py
# RUN: diff %t.lowered.py %t.reprinted.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STORAGE

# STORAGE: T.{{(tensor_view|alloc_tensor)}}(

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.rmem_peaks keys = ["cta@0:1#0", "thread@0:1#0"]
# SCHEDULE: details.rmem_peaks["cta@0:1#0"] = 97
# SCHEDULE: details.rmem_peaks["thread@0:1#0"] = 97
# SCHEDULE: details.smem_peak = null

"""Materialize a register FullLike over one row of a register tile; it is typed as that row."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="row", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RegisterFullLikeRow:
    @func
    def row(x: Tensor[(2, 8), "f32"]) -> Tensor[(1, 8), "f32", "gmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                held = tf.schedule((x, tf.empty(Tensor[(2, 8), "f32", (2, 8), "rmem"])), op=T.copy())
                top = held[0:1, :]
                low = tf.full_like(top, value=-1e999)
                selected = tf.where(top > 0.0, top, low)
                return tf.schedule((selected, tf.empty(Tensor[(1, 8), "f32", (1, 8), "gmem"])), op=T.copy())

# LAUNCH: launch(row,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
