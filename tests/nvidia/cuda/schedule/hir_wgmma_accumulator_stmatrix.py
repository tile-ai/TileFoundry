# RUN: analyze %s:StoreP --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:StoreP --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.rmem_peaks keys = ["thread@0:128#0"]
# SCHEDULE: details.rmem_peaks["thread@0:128#0"] = 12288
# SCHEDULE: details.smem_peak = 6144

"""Store a narrowed WGMMA accumulator into SW32 shared memory."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

P_SMEM = ComposedLayout(Swizzle(1, 3, 3), 0, Layout(((4, 2, 8), (3, 16)), ((256, 128, 16), (1024, 1))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 128)))
class StoreP:
    @func
    def gemm(s: Tensor[(64, 48), "f32"]) -> Tensor[(64, 48), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("one",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as g:
                acc = tf.schedule(
                    (s, tf.empty(Tensor[(64, 48), "f32", ((4 @ g.warp, 2, 8 @ g.lane8, 6, 4 @ g.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem"])),
                    op=T.copy(),
                )
                p = tf.cast(acc, dtype="bf16")
                p_s = tf.schedule((p, tf.empty(Tensor[(64, 48), "bf16", P_SMEM, "smem"])), op=T.stmatrix())
                return tf.schedule((p_s, tf.empty(Tensor[(64, 48), "bf16", (64, 48)])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=6144{{[,)]}}
