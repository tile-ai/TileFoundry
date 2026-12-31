# REQUIRES: sm89
# RUN: roundtrip %s:ViewIntoParameter
# RUN: execute %s:ViewIntoParameter %s:Reference --writes out
# RUN: execute %s:ColumnsIntoRows %s:Reference --writes out
# RUN: execute %s:ViewIntoParameterAda %s:Reference --writes out
# RUN: execute %s:ColumnsIntoRowsAda %s:Reference --writes out

"""One (2, 4) parameter copied into another, each side seen through a different layout."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _program(target):
    @module(
        entry="view_into_parameter_host",
        target=target,
        topologies=(Topology("thread", 1),),
    )
    class ViewIntoParameter:
        """Copy a rank-2 view into a parameter with the same typed layout."""

        @prim_func(target=target)
        def view_into_parameter_device(a: Tensor[(2, 4), "f32"], out: Tensor[(2, 4), "f32"]):
            with Mesh((Topology("thread", 1),), layout=(1,), names=("t",)) as _thread:
                rows = T.tensor_view(T.ptr_of(a), layout=((2, 4), (4, 1)))
                T.copy(rows, out)

        @prim_func(target=cpu.Target())
        def view_into_parameter_host(a: Tensor[(2, 4), "f32"], out: Tensor[(2, 4), "f32"]):
            launch(view_into_parameter_device, a, out, grid=(1, 1, 1), block=(1, 1, 1))


    @module(
        entry="columns_into_rows_host",
        target=target,
        topologies=(Topology("thread", 1),),
    )
    class ColumnsIntoRows:
        """Copy a parameter stored by columns into a parameter stored by rows."""

        @prim_func(target=target)
        def columns_into_rows_device(
            a: Tensor[(2, 4), "f32", Layout((2, 4), (1, 2))], out: Tensor[(2, 4), "f32"]
        ):
            with Mesh((Topology("thread", 1),), layout=(1,), names=("t",)) as _thread:
                T.copy(a, out)

        @prim_func(target=cpu.Target())
        def columns_into_rows_host(
            a: Tensor[(2, 4), "f32", Layout((2, 4), (1, 2))], out: Tensor[(2, 4), "f32"]
        ):
            launch(columns_into_rows_device, a, out, grid=(1, 1, 1), block=(1, 1, 1))

    return ViewIntoParameter, ColumnsIntoRows


ViewIntoParameter, ColumnsIntoRows = _program(cuda.Target("nvidia.h200_sxm"))
ViewIntoParameterAda, ColumnsIntoRowsAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(2, 4), "f32"]):
        return a
