# RUN: analyze %s:InplaceInputResult --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:InplaceInputResult --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:InplaceInputResult --reload

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 128

"""Return an input updated in place by one CTA; the caller's input stays unchanged."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="update", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class InplaceInputResult:
    @func
    def update(x: Tensor[(4, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                delta = tf.full_like(tf.empty(Tensor[(4, 4), "f32", (4, 4), "smem"]), value=1.0)
                return tf.schedule((delta, x), op=T.copy_reduce_async_tensor())

# LAUNCH: launch(update,
# LAUNCH: dynamic_smem=128{{[,)]}}
