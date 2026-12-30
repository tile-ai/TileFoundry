# REQUIRES: sm89
# RUN: roundtrip %s:OddRows
# RUN: execute %s:OddRows %s:Reference --writes b3,b6
# RUN: execute %s:OddRowsAda %s:Reference --writes b3,b6

"""Rows of three and of six floats, laid end to end, copied into shared tiles and back."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _program(target):
    @module(entry="odd_rows_host", target=target, topologies=(Topology("thread", 32),))
    class OddRows:
        """Both views share every element in one run, yet no row holds the move that run offers."""

        @prim_func(target=target)
        def odd_rows_device(
            a3: Tensor[(2, 3), "f32"],
            b3: Tensor[(2, 3), "f32"],
            a6: Tensor[(2, 6), "f32"],
            b6: Tensor[(2, 6), "f32"],
        ):
            with Mesh((Topology("thread", 32),), Layout(shape=(32,), strides=(1,)), ("t",)) as m:
                three = T.alloc_tensor(Tensor[(2, 3), "f32", "smem"])
                six = T.alloc_tensor(Tensor[(2, 6), "f32", "smem"])
                in3 = T.tensor_view(T.ptr_of(a3), layout=((2, 3), (3, 1)))
                in6 = T.tensor_view(T.ptr_of(a6), layout=((2, 6), (6, 1)))
                T.copy(in3, three)
                T.copy(in6, six)
                T.sync(m)
                out3 = T.tensor_view(T.ptr_of(b3), layout=((2, 3), (3, 1)))
                out6 = T.tensor_view(T.ptr_of(b6), layout=((2, 6), (6, 1)))
                T.copy(three, out3)
                T.copy(six, out6)

        @prim_func(target=cpu.Target())
        def odd_rows_host(
            a3: Tensor[(2, 3), "f32"],
            b3: Tensor[(2, 3), "f32"],
            a6: Tensor[(2, 6), "f32"],
            b6: Tensor[(2, 6), "f32"],
        ):
            launch(odd_rows_device, a3, b3, a6, b6, grid=(1, 1, 1), block=(32, 1, 1))

    return OddRows


OddRows = _program(cuda.Target("nvidia.h200_sxm"))
OddRowsAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a3: Tensor[(2, 3), "f32"], a6: Tensor[(2, 6), "f32"]):
        return a3, a6
