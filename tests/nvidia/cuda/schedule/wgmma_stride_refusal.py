# RUN: not as_script %s:RowStride 2>&1 | filecheck %s --check-prefix=ROW
# RUN: not as_script %s:LeadingStride 2>&1 | filecheck %s --check-prefix=LEADING
# ROW: lhs:{{.*}}a_stride_00
# LEADING: lhs:{{.*}}a_stride_11

"""The WGMMA type rule names the stride that violates its shared A layout."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")


def wgmma(lhs_layout):
    @module(entry="gemm", target=_TARGET, topologies=(Topology("thread", 128),))
    class Wgmma:
        @prim_func(target=_TARGET, output_count=0)
        def gemm():
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as threads:
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (64, 32), "f32",
                        ((4 @ threads.warp, 2, 8 @ threads.lane8, 4, 4 @ threads.lane4, 2),
                         (16, 8, 1, 512, 128, 64)), "rmem",
                    ]
                )
                lhs = T.tensor_view(0, dtype="fp8e4m3", storage="smem", layout=lhs_layout, shape=(64, 32))
                rhs = T.tensor_view(
                    4096, dtype="fp8e4m3", storage="smem",
                    layout=Layout(((2, 16), (4, 8)), ((128, 1), (256, 16))), shape=(32, 32),
                )
                T.tiled_mma(acc, lhs, rhs, atom=T.cuda.sm90.Wgmma(n=32, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS))

    return Wgmma


RowStride = wgmma(Layout(((8, 8), (2, 16)), ((256, 32), (128, 1))))
LeadingStride = wgmma(Layout(((8, 8), (2, 16)), ((256, 16), (1, 1))))
