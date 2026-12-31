# RUN: roundtrip %s:OffsetZero
# RUN: tilefoundry schedule finalize %s:OffsetZero %t.zero.py
# RUN: filecheck %s --input-file %t.zero.py --check-prefix=ZERO
# RUN: tilefoundry schedule finalize %s:OffsetEight %t.eight.py
# RUN: filecheck %s --input-file %t.eight.py --check-prefix=OFFSET
# RUN: tilefoundry schedule finalize %s:StrideTwo %t.stride.py
# RUN: filecheck %s --input-file %t.stride.py --check-prefix=STRIDE
# ZERO: layout=(1, 8) | Layout((1, 8), (8, 1)),
# ZERO-NEXT: {{ *}}shape=(1, 8),
# OFFSET: layout=(1, 8) + 8 | Layout((1, 8), (8, 1)),
# OFFSET-NEXT: {{ *}}shape=(1, 8),
# STRIDE: layout=((1, 8), (0, 2)) | Layout((1, 8), (8, 1)),
# STRIDE-NEXT: {{ *}}shape=(1, 8),

"""Copies preserve the inner layout, offset, and stride of a composed shared view."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


def window(offset, stride):
    layout = ComposedLayout(Layout((1, 8), (8, 1)), offset, Layout((1, 8), (0, stride)))

    @module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 1)))
    class Window:
        @func
        def run(x: Tensor[(1, 8), "f32"]):
            with Mesh(("cta",), (1,), ("b",)):
                with Mesh(("thread",), (1,), ("t",)):
                    tile = tf.schedule((x, tf.empty(Tensor[(1, 8), "f32", layout, "smem"])), op=T.copy())
                    return tf.schedule((tile, tf.empty(Tensor[(1, 8), "f32"])), op=T.copy())

    return Window


OffsetZero = window(0, 1)
OffsetEight = window(8, 1)
StrideTwo = window(0, 2)
