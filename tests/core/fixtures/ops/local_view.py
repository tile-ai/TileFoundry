"""Unit-local slicing and reshape across broadcast and split layouts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


def program(units):
    target = cuda.Target("nvidia.h200_sxm", device_count=units)
    gpu = Topology("gpu", units)
    mesh = Mesh((gpu,), Layout((units,)), ("g",))
    attr = Broadcast() if units == 1 else Split(0)
    layout = ShardLayout.from_logical(
        (256, 8, 4, 128), mesh, (attr,), storage="gmem", owners=target.storage_owners
    )

    @module(entry="f", target=target, topologies=(gpu,))
    class LocalView:
        @func
        def f(x: Tensor[(256, 8, 4, 128), "f32", layout]):
            q = x[:, :, 0:2, :]
            q = tf.reshape(q, new_shape=(256, 16, 128))
            return tf.reshape(q, new_shape=(1, 256, 16, 128))

    return LocalView


def inner_split_program():
    target = cuda.Target("nvidia.h200_sxm", device_count=2)
    gpu = Topology("gpu", 2)
    mesh = Mesh((gpu,), Layout((2,), (1,)), ("g",))
    layout = ShardLayout.from_logical(
        (3, 2), mesh, (Split(1),), storage="gmem", owners=target.storage_owners
    )

    @module(entry="f", target=target, topologies=(gpu,))
    class InnerSplitView:
        @func
        def f(x: Tensor[(3, 2), "f32", layout]):
            return tf.reshape(x[1:2, :], new_shape=(2,))

    return InnerSplitView


def broadcast_split_program():
    target = cuda.Target("nvidia.h200_sxm", device_count=2)
    gpu = Topology("gpu", 2)
    mesh = Mesh((gpu,), Layout((1, 2)), ("copy", "g"))
    layout = ShardLayout.from_logical(
        (4, 2), mesh, (Broadcast(), Split(0)), storage="gmem", owners=target.storage_owners
    )

    @module(entry="f", target=target, topologies=(gpu,))
    class BroadcastSplitView:
        @func
        def f(x: Tensor[(4, 2), "f32", layout]):
            return x[:, 1:2]

    return BroadcastSplitView


BroadcastView = program(1)
SplitView = program(2)
InnerSplitView = inner_split_program()
BroadcastSplitView = broadcast_split_program()
