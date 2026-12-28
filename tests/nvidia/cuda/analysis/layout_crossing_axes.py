"""Reject a destination whose authored positions cross tensor axes."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 256)))
class LayoutCrossingAxes:
    @func
    def gemm(x: Tensor[(64, 128), "f16"]) -> Tensor[(64, 128), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(2, 8, 4, 4), names=("g", "lane8", "warp", "lane4")) as threads:
                dst = tf.empty(Tensor[(64, 128), "f16", ((2 @ threads.g, 8 @ threads.lane8, 2, 4 @ threads.warp, 2, 4 @ threads.lane4, 8), (4096, 1, 8, 16, 64, 128, 512)), "rmem"])
                held = tf.schedule((x, dst), op=T.copy())
                return tf.cast(held, dtype="f32")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Empty: layout modes (2, 8, 2, 4, 2, 4, 8) cross logical axes of (64, 128)
# CHECK: at {{.*}}/layout_crossing_axes.py:[[# @LINE - 6]]:23 variable 'dst'

# RUN: not tilefoundry schedule finalize %s %t.failed.py 2>&1 | filecheck %s --check-prefix=CLIFAIL
# RUN: not diff %t.failed.py %t.failed.py
# CLIFAIL: tilefoundry: error:
# CLIFAIL-SAME: layout modes (2, 8, 2, 4, 2, 4, 8) cross logical axes of (64, 128)
# CLIFAIL: at {{.*}}/layout_crossing_axes.py:[[# @LINE - 12]]:23
