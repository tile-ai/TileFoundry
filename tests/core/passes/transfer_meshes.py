# RUN: roundtrip %s:NestedWriter
# RUN: not tilefoundry schedule finalize %s:CtaWithoutThreads %t.refused.py 2>&1 | filecheck %s --check-prefix=CTA
# CTA: sync: Fill is issued on a mesh not within its scope's
# RUN: tilefoundry schedule finalize %s:NestedWriter %t.nested.py
# RUN: filecheck %s --input-file %t.nested.py --check-prefix=NESTED
# RUN: tilefoundry schedule finalize %s:OneWriter %t.one.py
# RUN: filecheck %s --input-file %t.one.py --check-prefix=ONE
# NESTED: layout=((1,), (1,)) + 16, names=("writer",)
# NESTED: T.fill(
# ONE-NOT: names=("writer",)
# ONE: with {{\w+}}[16:17] as
# ONE-NEXT: {{.*}}T.tensor_view(
# ONE-NEXT: {{.*}}T.fill(
# ONE-NOT: names=("writer",)

"""Shared-memory fills pick the first thread in their innermost thread mesh."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPS = (Topology("cta", 1), Topology("thread", 32))
_TILE = Tensor[(8,), "f32", "smem"]


def writer(stop):
    @module(entry="run", target=_TARGET, topologies=_TOPS)
    class ScopedWriter:
        @func
        def run():
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                    with threads[16:stop] as _participants:
                        tile = tf.zeros(_TILE)
                        return tf.schedule((tile, tf.empty(Tensor[(8,), "f32"])), op=T.copy())

    return ScopedWriter


NestedWriter = writer(32)
OneWriter = writer(17)


@module(entry="run", target=_TARGET, topologies=_TOPS)
class CtaWithoutThreads:
    @func
    def run():
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            tile = tf.zeros(_TILE)
            return tf.reshard(tile, (8,), "gmem")
