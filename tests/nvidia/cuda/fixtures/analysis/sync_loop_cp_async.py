"""One thread lands a row through cp.async on each trip of a loop, and all threads read it after."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rows",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LoopCpAsync:
    @func
    def rows(x: Tensor[(1, 8), "f32"]) -> Tensor[(1, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                row = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"])
                for _ in range(2):
                    with threads[0:1] as _writer:
                        row = tf.schedule((x, row), op=T.copy_async())
                held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                return tf.schedule((held, tf.empty(Tensor[(1, 8), "f32"])), op=T.copy())
