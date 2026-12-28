# RUN: lower %s:WindowedMnMajorB --details slots | filecheck %s --check-prefix=SLOTS --match-full-lines
# RUN: analyze %s:WindowedMnMajorB --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:WindowedMnMajorB --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["thread@0:256#0"]
# SCHEDULE: details.rmem_peaks["thread@0:256#0"] = 32768
# SCHEDULE: details.smem_peak = 34816

# SLOTS: aligned = true
# SLOTS: disjoint = true
# SLOTS: slot_count = 2
# SLOTS: within_peak = true

"""Preserve the unsplit unit mode in a sharded MN-major B window.

One thread copies A and the whole of B, which the WGMMA then reads as split by group.
"""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 256)))
class WindowedMnMajorB:
    @func
    def gemm(a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 256), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as threads:
                with threads[0, 0, 0, 0] as _writer:
                    lhs = tf.schedule((a, tf.empty(Tensor[(64, 16), "bf16", Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3), "smem"])), op=T.copy())
                    whole = tf.schedule((b, tf.empty(Tensor[(16, 256), "bf16", Layout(((2, 8), (2, 1, 2, 64)), ((512, 64), (8192, 1024, 4096, 1))) | Swizzle(3, 3, 3), "smem"])), op=T.copy())
                rhs = tf.reshard(
                    whole,
                    ShardLayout(
                        ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((2, 8), (2, 1, 2, 64)), ((512, 64), (8192, 1024, 4096, 1)))),
                        (Split(4), Broadcast(), Broadcast(), Broadcast()),
                        threads,
                    ),
                )
                rhs = rhs[:, 0:128]
                acc = tf.zeros(Tensor[(64, 128), "f32", ((4 @ threads.warp, 2, 8 @ threads.lane8, 2 @ threads.group, 8, 4 @ threads.lane4, 2), (16, 8, 1, 4096, 512, 128, 64)), "rmem"])
                result = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=64, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN)))
                out = tf.zeros(Tensor[(64, 128), "f32"])
                return tf.insert_slice(out, result, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=34816{{[,)]}}
