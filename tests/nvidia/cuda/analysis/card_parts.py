# RUN: roundtrip %s:Gather
# RUN: tilefoundry analyze %s:Gather --memory --performance | filecheck %s
# RUN: tilefoundry analyze %s:Copied --memory --performance | filecheck %s

# CHECK: tf.reshard({{.*}}communication=gpu:r16.00KiB/w16.00KiB@logical,{{.*}}performance=[0,37)
# CHECK-NOT: communication=

"""Two cards gather a tensor through a view of its parts, or with a copy.

``Gather`` reads each part where it is, and ``Copied`` moves the parts. Both give the ``Reshard``
the communication and the time of the gather: each card receives 16384 bytes.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)


@module(entry="gather", target=_CUDA, topologies=_TOPOLOGIES)
class Gather:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gather(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    out = tf.empty(Tensor[(128, 64), "f32"])
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    for u in range(2):
                        row = 64 * u + 16 * ctas.c
                        tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64) @ {ctas.c @ V()}, "rmem"])
                        rows = tf.schedule((whole[row:row + 16, :], tile), op=T.copy())
                        out = tf.insert_slice(out, rows, (row, 0))
                    return out


@module(entry="gather", target=_CUDA, topologies=_TOPOLOGIES)
class Copied:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gather(x: Tensor[(128, 64), "f32", (2 @ m.g, 64, 64)]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            return tf.reshard(x, (128, 64), "gmem")
