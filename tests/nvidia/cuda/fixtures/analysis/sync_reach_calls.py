"""A copy at the end of 19 calls, on threads that reach it through every one of them.

``LongCallChain`` calls ``hop1`` inside ``threads[0:64]``; each ``hop`` calls the next, and
``put`` copies on ``[0:32]`` of the 128 threads it declares anew, threads that reach there.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="rows", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 128)))
class LongCallChain:
    @func
    def put(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
            with flat[0:32] as _copier:
                return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())

    @func
    def hop18(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return put(x)

    @func
    def hop17(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop18(x)

    @func
    def hop16(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop17(x)

    @func
    def hop15(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop16(x)

    @func
    def hop14(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop15(x)

    @func
    def hop13(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop14(x)

    @func
    def hop12(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop13(x)

    @func
    def hop11(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop12(x)

    @func
    def hop10(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop11(x)

    @func
    def hop9(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop10(x)

    @func
    def hop8(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop9(x)

    @func
    def hop7(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop8(x)

    @func
    def hop6(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop7(x)

    @func
    def hop5(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop6(x)

    @func
    def hop4(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop5(x)

    @func
    def hop3(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop4(x)

    @func
    def hop2(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop3(x)

    @func
    def hop1(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return hop2(x)

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:64] as _first:
                return hop1(x)
