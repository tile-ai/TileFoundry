# RUN: roundtrip %s:BroadcastView
# RUN: evaluate %s:BroadcastView %s:ViewReference
# RUN: evaluate %s:SplitView %s:ViewReference
# RUN: evaluate %s:InnerSplitView %s:InnerSplitReference
# RUN: evaluate %s:BroadcastSplitView %s:BroadcastSplitReference
# RUN: tilefoundry analyze %s:BroadcastView | filecheck %s

# CHECK: merged = tf.reshape({{.*}})  # Tensor[(1, 256, 16, 128), "f32"]{{$}}

"""A mesh-local zero materializes each piece before slicing. Its value agrees across units.

For the plain broadcast result, a size-one split gathers its only local piece.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_SINGLE = cuda.Target("nvidia.h200_sxm", device_count=1)
_PAIR = cuda.Target("nvidia.h200_sxm", device_count=2)
_ONE = Topology("gpu", 1)
_TWO = Topology("gpu", 2)


@module(entry="run", target=_SINGLE, topologies=(_ONE,))
class BroadcastView:
    @func
    def run(x: Tensor[(256, 8, 4, 128), "f32"]):
        with Mesh(("gpu",), layout=(1,), names=("g",)) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            window = placed[:, :, :2, :]
            rows = tf.reshape(window, new_shape=(256, 16, 128))
            merged = tf.reshape(rows, new_shape=(1, 256, 16, 128))
            return tf.reshard(merged, layout=(1 @ gpu.g, 256, 16, 128))


@module(entry="run", target=_PAIR, topologies=(_TWO,))
class SplitView:
    gpu = Mesh((_TWO,), layout=(2,), names=("g",))

    @func
    def run(x: Tensor[(256, 8, 4, 128), "f32", (2 @ gpu.g, 128, 8, 4, 128)]):
        with Mesh(("gpu",), layout=(2,), names=("g",)) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            window = placed[:, :, :2, :]
            rows = tf.reshape(window, new_shape=(256, 16, 128))
            merged = tf.reshape(rows, new_shape=(1, 256, 16, 128))
            return tf.reshard(merged, layout=(1, 256, 16, 128))


@module(entry="run", target=cpu.Target())
class ViewReference:
    @func
    def run(x: Tensor[(256, 8, 4, 128), "f32"]):
        half = tf.split(x, axis=2, num_splits=2)[0]
        parts = tf.split(half, axis=1, num_splits=8)
        rows = tf.concat([parts[i] for i in range(8)], axis=2)
        return tf.transpose(rows, perm=(1, 0, 2, 3))


@module(entry="run", target=_PAIR, topologies=(_TWO,))
class InnerSplitView:
    gpu = Mesh((_TWO,), layout=(2,), names=("g",))

    @func
    def run(x: Tensor[(3, 2), "f32", (3, 2 @ gpu.g)]):
        with Mesh(("gpu",), layout=(2,), names=("g",)) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            merged = tf.reshape(placed[1:2, :], new_shape=(2,))
            return tf.reshard(merged, layout=(2,))


@module(entry="run", target=cpu.Target())
class InnerSplitReference:
    @func
    def run(x: Tensor[(3, 2), "f32"]):
        row = tf.split(x, axis=0, num_splits=3)[1]
        return tf.reduce(row, axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=_PAIR, topologies=(_TWO,))
class BroadcastSplitView:
    gpu = Mesh((_TWO,), layout=(1, 2), names=("copy", "g"))

    @func
    def run(x: Tensor[(4, 2), "f32", (2 @ gpu.g, 2, 2)]):
        with Mesh(("gpu",), layout=(1, 2), names=("copy", "g")) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            return tf.reshard(placed[:, 1:2], layout=(4, 1))


@module(entry="run", target=cpu.Target())
class BroadcastSplitReference:
    @func
    def run(x: Tensor[(4, 2), "f32"]):
        return tf.split(x, axis=1, num_splits=2)[1]
