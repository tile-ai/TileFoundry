# RUN: roundtrip %s:Sound
# RUN: tilefoundry analyze %s:Sound --compute-cost --json > %t.sound.json
# RUN: json_facts %t.sound.json | filecheck %s --check-prefix=SOUND
# RUN: not tilefoundry analyze %s --compute-cost --json 2>&1 | filecheck %s --check-prefix=REFUSED

# SOUND: $.functions[0].totals.flops keys = ["f32"]
# SOUND: $.module = "Sound"
# REFUSED: nope

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = 132 * 128
_H200 = cuda.Target("nvidia.h200_sxm")


@module(entry="nope", target=_H200, topologies=(Topology("cta", 132),))
class Unsound:
    @func
    def kernel(x: Tensor[(N,), "f32"]) -> Tensor[(N,), "f32"]:
        return tf.square(x)


@module(entry="kernel", target=_H200, topologies=(Topology("cta", 132),))
class Sound:
    @func
    def kernel(x: Tensor[(N,), "f32"]) -> Tensor[(N,), "f32"]:
        with Mesh(("cta",), layout=(132,), names=("block",)) as m:
            placed = tf.reshard(x, (N @ m.block,), "gmem")
            return tf.reshard(tf.square(placed), (N @ m.block,), "gmem")
