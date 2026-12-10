"""Hand-written TIR kernels whose window starts at a literal, or at arithmetic that comes to it.

Each ``Staged`` kernel copies eight elements of row 4 of ``x``, from column 4, through shared memory
to ``out``; the launcher checks the byte where the asynchronous copy's window of ``x`` starts. Each
``Floored`` kernel doubles one element of ``x`` at a start that reads the loop index; its
``7 // (0 - 3)`` comes to ``-3``, as Python divides, where C's ``/`` would give ``-2``.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class StagedLiteral:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(x: Tensor[(6, 16), "bf16"], out: Tensor[(6, 16), "bf16"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as scope:
            stage = T.tensor_view(0, dtype="bf16", storage="smem", layout=(1, 8), shape=(1, 8))
            row = T.tensor_view(T.ptr_of(x[4:5, 4:5]), layout=((1, 8), (0, 1)), shape=(1, 8))
            T.copy_async(row, stage)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(scope)
            out_row = T.tensor_view(
                T.ptr_of(out[4:5, 4:5]), layout=((1, 8), (0, 1)), shape=(1, 8)
            )
            T.copy(stage, out_row)

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(6, 16), "bf16"], out: Tensor[(6, 16), "bf16"]):
        launch(device, x, out, grid=(1, 1, 1), block=(32, 1, 1), dynamic_smem=16)


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class StagedArithmetic:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(x: Tensor[(6, 16), "bf16"], out: Tensor[(6, 16), "bf16"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as scope:
            stage = T.tensor_view(0, dtype="bf16", storage="smem", layout=(1, 8), shape=(1, 8))
            row = T.tensor_view(
                T.ptr_of(x[4:5, 16 // 4 : 5]), layout=((1, 8), (0, 1)), shape=(1, 8)
            )
            T.copy_async(row, stage)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(scope)
            out_row = T.tensor_view(
                T.ptr_of(out[4:5, 4:5]), layout=((1, 8), (0, 1)), shape=(1, 8)
            )
            T.copy(stage, out_row)

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(6, 16), "bf16"], out: Tensor[(6, 16), "bf16"]):
        launch(device, x, out, grid=(1, 1, 1), block=(32, 1, 1), dynamic_smem=16)


@module(
    entry="host",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("thread", 128),),
)
class FlooredLiteral:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(x: Tensor[(256,), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            for index in range(thread.t + 8, 128, 128):
                view = T.tensor_view(
                    T.ptr_of(x[index + -3 + 3 : index + -3 + 4]), layout=(1,), shape=(1,)
                )
                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
                T.copy(view, reg)
                T.binary(reg, reg, reg, kind=BinaryKind.ADD)
                T.copy(reg, view)
            T.sync(thread)

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(256,), "f32"]):
        launch(device, x, grid=(1, 1, 1), block=(128, 1, 1))


@module(
    entry="host",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("thread", 128),),
)
class FlooredArithmetic:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(x: Tensor[(256,), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            for index in range(thread.t + 8, 128, 128):
                view = T.tensor_view(
                    T.ptr_of(x[index + 7 // (0 - 3) + 3 : index + 7 // (0 - 3) + 4]),
                    layout=(1,),
                    shape=(1,),
                )
                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
                T.copy(view, reg)
                T.binary(reg, reg, reg, kind=BinaryKind.ADD)
                T.copy(reg, view)
            T.sync(thread)

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(256,), "f32"]):
        launch(device, x, grid=(1, 1, 1), block=(128, 1, 1))
