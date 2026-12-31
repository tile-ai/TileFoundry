# REQUIRES: sm89
# RUN: roundtrip %s:Fp8MmaTile
# RUN: execute %s:Fp8MmaTile %s:Reference --writes c --rtol 0.02 --atol 0.02
# RUN: execute %s:Fp8MmaTileAda %s:Reference --writes c --rtol 0.02 --atol 0.02

"""One sm89 E4M3 MMA atom on per-lane fragments gathered straight from global memory."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_MESH_LAYOUT = Layout(shape=(4, 8), strides=(1, 4))


def _program(target):
    @module(entry="fp8_host", target=target, topologies=(Topology("thread", 32),))
    class Fp8MmaTile:
        """A 16x32 by 32x8 E4M3 product done as one atom, accumulating in F32."""

        @prim_func(target=target)
        def fp8_device(
            a: Tensor[(16, 32), "fp8e4m3"],
            b: Tensor[(32, 8), "fp8e4m3"],
            c: Tensor[(16, 8), "f32"],
        ):
            with Mesh((Topology("thread", 32),), _MESH_LAYOUT, names=("warp", "lane")) as m:
                a_frag = T.alloc_tensor(
                    tensor_type=Tensor[
                        (16, 32),
                        "fp8e4m3",
                        ((2, 8 @ m.lane, 2, 4 @ m.warp, 4), (256, 32, 16, 4, 1)),
                        "rmem",
                    ]
                )
                b_frag = T.alloc_tensor(
                    tensor_type=Tensor[
                        (32, 8),
                        "fp8e4m3",
                        ((2, 4 @ m.warp, 4, 8 @ m.lane), (128, 32, 8, 1)),
                        "rmem",
                    ]
                )
                acc = T.alloc_tensor(
                    tensor_type=Tensor[
                        (16, 8), "f32", ((2, 8 @ m.lane, 4 @ m.warp, 2), (64, 8, 2, 1)), "rmem"
                    ]
                )
                a_view = T.tensor_view(
                    T.ptr_of(a), layout=((2, 8 @ m.lane, 2, 4 @ m.warp, 4), (256, 32, 16, 4, 1))
                )
                b_view = T.tensor_view(
                    T.ptr_of(b), layout=((2, 4 @ m.warp, 4, 8 @ m.lane), (128, 32, 8, 1))
                )
                T.copy(a_view, a_frag)
                T.copy(b_view, b_frag)
                T.fill(acc, 0.0)
                T.tiled_mma(acc, a_frag, b_frag, atom=T.cuda.sm89.Mma())
                c_view = T.tensor_view(
                    T.ptr_of(c), layout=((2, 8 @ m.lane, 4 @ m.warp, 2), (64, 8, 2, 1))
                )
                T.copy(acc, c_view)

        @prim_func(target=cpu.Target())
        def fp8_host(
            a: Tensor[(16, 32), "fp8e4m3"],
            b: Tensor[(32, 8), "fp8e4m3"],
            c: Tensor[(16, 8), "f32"],
        ):
            launch(fp8_device, a, b, c, grid=(1, 1, 1), block=(32, 1, 1))

    return Fp8MmaTile


Fp8MmaTile = _program(cuda.Target("nvidia.h200_sxm"))
Fp8MmaTileAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(16, 32), "fp8e4m3"], b: Tensor[(32, 8), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, "f32"), tf.cast(b, "f32"))
