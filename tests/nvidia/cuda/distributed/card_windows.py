# RUN: roundtrip %s:OneCardRows
# RUN: tilefoundry schedule finalize %s:OneCardRows %t.lowered.py
# RUN: execute %t.lowered.py:OneCardRows %s:RowsReference --writes out
# RUN: tilefoundry schedule finalize %s:CardColumns %t.columns.py
# RUN: execute %t.columns.py:CardColumns %s:ColumnsReference --writes out
# RUN: not tilefoundry analyze %s:OpenRows %t.open.json --memory --json 2>&1 | filecheck %s --check-prefix=OPEN
# RUN: not tilefoundry schedule finalize %s:TwoCardWindow %t.window.py 2>&1 | filecheck %s --check-prefix=WINDOW
# RUN: not tilefoundry schedule finalize %s:WholeRead %t.whole.py 2>&1 | filecheck %s --check-prefix=WHOLE
# RUN: not tilefoundry schedule finalize %s:TensorMapWindow %t.map.py 2>&1 | filecheck %s --check-prefix=MAP

# OPEN: analyze needs one EXTENT for every open dimension: N is declared as [1, 1024]; bind it with --dim N=EXTENT
# WINDOW: Slice narrows axis 0, and the window can cross a boundary there: the layout holds axis 0 in runs of 64.
# WHOLE: the parts of several units have no address as one tensor; read a Slice of the tensor that the Reshard joins
# MAP: reads the part of another unit with CopyAsyncTensor; only T.copy and T.copy_async can read it

"""Windows of a tensor that two cards hold in parts, and the programs that cannot read one.

``S`` is the distance between the parts of two cards, in elements. The Tensor states it, so no
command asks for it.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)
N = DimVar("N", 1, 1024)


@module(entry="copy_rows", target=_CUDA, topologies=_TOPOLOGIES)
class OneCardRows:
    """The register tile differs for each CTA, below a mesh of cards and above one of threads."""

    @func
    def copy_rows(x: Tensor[(128, 64), "f32"]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    out = tf.empty(Tensor[(128, 64), "f32"])
                    tile = tf.empty(Tensor[(32, 64), "f32", (16 @ threads.t, 2, 64) @ {ctas.c @ V()}, "rmem"])
                    rows = tf.schedule((x[32 * ctas.c:32 * ctas.c + 32, :], tile), op=T.copy())
                    return tf.insert_slice(out, rows, (32 * ctas.c, 0))


@module(entry="run", target=cpu.Target())
class RowsReference:
    @func
    def run(x: Tensor[(128, 64), "f32"]):
        return x


@module(entry="copy_columns", target=_CUDA, topologies=_TOPOLOGIES)
class CardColumns:
    """The cards split the columns of ``x``, and the CTAs split the rows of each part."""

    m = Mesh(_TOPOLOGIES[:2], (2, 4), names=("g", "c"))

    @func
    def copy_columns(
        x: Tensor[(8, 32), "f32", ((4 @ m.c, 2, 2 @ m.g, 16), (32, 16, S, 1))],
    ) -> Tensor[(8, 32), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=((2, 8), (8, 1)), names=("r", "l")) as threads:
                    out = tf.empty(Tensor[(8, 32), "f32"])
                    whole = tf.reshard(x, ((8, 2, 16), (16, S, 1)), "gmem")
                    for k in range(4):
                        row = 2 * ctas.c
                        tile = tf.empty(Tensor[(2, 8), "f32", (2 @ threads.r, 8 @ threads.l) @ {ctas.c @ V()}, "rmem"])
                        part = tf.schedule((whole[row:row + 2, 8 * k:8 * k + 8], tile), op=T.copy())
                        out = tf.insert_slice(out, part, (row, 8 * k))
                    return out


@module(entry="run", target=cpu.Target())
class ColumnsReference:
    @func
    def run(x: Tensor[(8, 32), "f32"]):
        return x


@module(entry="read", target=_CUDA, topologies=_TOPOLOGIES)
class OpenRows:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(2 * N, 64), "f32", ((2 @ m.g, N, 64), (S, 64, 1))]) -> Tensor[(2 * N, 64), "f32"]:
        return tf.reshard(x, ((2, N, 64), (S, 64, 1)), "gmem")


@module(entry="read", target=_CUDA, topologies=_TOPOLOGIES)
class TwoCardWindow:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(32, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as _ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    tile = tf.empty(Tensor[(32, 64), "f32", (16 @ threads.t, 2, 64), "rmem"])
                    rows = tf.schedule((whole[48:80, :], tile), op=T.copy())
                    return tf.schedule((rows, tf.empty(Tensor[(32, 64), "f32"])), op=T.copy())


@module(entry="read", target=_CUDA, topologies=(Topology("gpu", 2), Topology("cta", 1), Topology("thread", 16)))
class WholeRead:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(1,), names=("c",)) as _ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as _threads:
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    return tf.schedule((whole, tf.empty(Tensor[(128, 64), "f32"])), op=T.copy())


@module(entry="read", target=_CUDA, topologies=(Topology("gpu", 2), Topology("cta", 1), Topology("thread", 32)))
class TensorMapWindow:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def read(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(32, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(1,), names=("c",)) as _ctas:
                with Mesh(("thread",), layout=(32,), names=("t",)) as threads:
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    tile = tf.empty(Tensor[(32, 64), "f32", (32, 64), "smem"])
                    staged = tf.schedule((whole[64:96, :], tile), op=T.copy_async_tensor())
                    return tf.schedule((staged, tf.empty(Tensor[(32, 64), "f32", (32 @ threads.t, 64)])), op=T.copy())
