# RUN: roundtrip %s:SyncSquare
# RUN: execute %s:SyncSquare %s:Reference --writes a

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(
    entry="sync_square_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("thread", 128),),
)
class SyncSquare:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def sync_square_device(a: Tensor[(4, 32), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(4, 32), names=("w", "t")) as m:
            view = T.tensor_view(T.ptr_of(a), layout=(4 @ m.w, 32 @ m.t))
            reg = T.alloc_tensor(
                tensor_type=Tensor[(4, 32), "f32", ((4 @ m.w, 32 @ m.t), (32, 1)), "rmem"]
            )
            T.copy(view, reg)
            T.sync(m)
            T.sync(m[:1])
            T.sync(m[:2])
            T.sync(m[2:])
            T.binary(reg, reg, reg, kind=BinaryKind.MUL)
            T.copy(reg, view)

    @prim_func(target=cpu.Target())
    def sync_square_host(a: Tensor[(4, 32), "f32"]):
        launch(
            sync_square_device,
            a,
            grid=(
                1,
                1,
                1,
            ),
            block=(
                128,
                1,
                1,
            ),
        )


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(4, 32), "f32"]):
        return a * a
