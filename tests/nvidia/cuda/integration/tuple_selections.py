# RUN: lower %s:ScalarRuntimePick > %t.first.py
# RUN: as_script %t.first.py:ScalarRuntimePick > %t.second.py
# RUN: as_script %t.second.py:ScalarRuntimePick > %t.third.py
# RUN: diff %t.second.py %t.third.py
# RUN: diff %t.first.py %t.second.py
# REQUIRES: sm89
# RUN: lower %s:RuntimePick > %t.RuntimePick.py
# RUN: verify %t.RuntimePick.py
# RUN: execute %s:RuntimePick %s:ReferenceRuntimePick
# RUN: lower %s:RuntimePickOfWindows > %t.RuntimePickOfWindows.py
# RUN: verify %t.RuntimePickOfWindows.py
# RUN: execute %s:RuntimePickOfWindows %s:ReferenceRuntimePickOfWindows
# RUN: lower %s:WindowOfRuntimePick > %t.WindowOfRuntimePick.py
# RUN: verify %t.WindowOfRuntimePick.py
# RUN: execute %s:WindowOfRuntimePick %s:ReferenceWindowOfRuntimePick
# RUN: lower %s:NestedRuntimePick > %t.NestedRuntimePick.py
# RUN: verify %t.NestedRuntimePick.py
# RUN: execute %s:NestedRuntimePick %s:ReferenceNestedRuntimePick
# RUN: lower %s:ScalarRuntimePick > %t.ScalarRuntimePick.py
# RUN: verify %t.ScalarRuntimePick.py
# RUN: execute %s:ScalarRuntimePick %s:ReferenceScalarRuntimePick
# RUN: lower %s:ParameterPicks > %t.ParameterPicks.py
# RUN: verify %t.ParameterPicks.py

"""Tuple elements selected where lowering cannot resolve them, for an sm_89 card.

The first four kernels select with a loop index from a tuple they write: of their inputs, of
windows of them, then a window of the element, and of pairs of them. ScalarRuntimePick selects
from row indices it computes from the loop index. ParameterPicks calls a function that selects a
tuple from its parameter, then a tensor from that tuple, and reads the tensor in two thread
subsets.
"""

from __future__ import annotations

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class RuntimePick:
    """Row k of the result is input k."""

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(2, 32), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                out = tf.zeros(Tensor[(2, 32), "f32", None, "gmem"])
                for k in range(2):
                    row = tf.schedule(((x, y)[k], tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
                    out = tf.insert_slice(out, tf.reshape(row, (1, 32)), (k, 0))
                return out


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class RuntimePickOfWindows:
    """Row 0 of the result is the first half of x, row 1 the second half of y."""

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(2, 16), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                out = tf.zeros(Tensor[(2, 16), "f32", None, "gmem"])
                for k in range(2):
                    row = tf.schedule(
                        ((x[0:16], y[16:32])[k], tf.empty(Tensor[(16,), "f32", (16,), "rmem"])), op=T.copy()
                    )
                    out = tf.insert_slice(out, tf.reshape(row, (1, 16)), (k, 0))
                return out


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class WindowOfRuntimePick:
    """Row k of the result is the second half of input k."""

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(2, 16), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                out = tf.zeros(Tensor[(2, 16), "f32", None, "gmem"])
                for k in range(2):
                    chosen = (x, y)[k]
                    row = tf.schedule((chosen[16:32], tf.empty(Tensor[(16,), "f32", (16,), "rmem"])), op=T.copy())
                    out = tf.insert_slice(out, tf.reshape(row, (1, 16)), (k, 0))
                return out


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class NestedRuntimePick:
    """Row k of the result is the second tensor of pair k, so row 0 is y and row 1 is x."""

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(2, 32), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                out = tf.zeros(Tensor[(2, 32), "f32", None, "gmem"])
                for k in range(2):
                    second = ((x, y), (y, x))[k][1]
                    row = tf.schedule((second, tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
                    out = tf.insert_slice(out, tf.reshape(row, (1, 32)), (k, 0))
                return out


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class ScalarRuntimePick:
    """Input k is row 1 - k of the result, picked from row indices computed from k."""

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(2, 32), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _thread:
                out = tf.zeros(Tensor[(2, 32), "f32", None, "gmem"])
                for k in range(2):
                    row = tf.schedule(((x, y)[k], tf.empty(Tensor[(32,), "f32", (32,), "rmem"])), op=T.copy())
                    out = tf.insert_slice(out, tf.reshape(row, (1, 32)), ((1 - k, k - 1)[k], 0))
                return out


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class ParameterPicks:
    """Each half of the result is that half of y, read by the threads that write it."""

    @func
    def halves(saved: Tuple[Tensor[(32,), "f32"], Tuple[Tensor[(32,), "f32"]]]) -> Tensor[(32,), "f32"]:
        with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
            inner = saved[1]
            second = inner[0]
            with threads[0:16] as _low:
                low = tf.schedule((second[0:16], tf.empty(Tensor[(16,), "f32", (16,), "rmem"])), op=T.copy())
            with threads[16:32] as _high:
                high = tf.schedule((second[16:32], tf.empty(Tensor[(16,), "f32", (16,), "rmem"])), op=T.copy())
            out = tf.zeros(Tensor[(32,), "f32", None, "gmem"])
            with threads[0:16] as _low:
                out = tf.insert_slice(out, low, (0,))
            with threads[16:32] as _high:
                out = tf.insert_slice(out, high, (16,))
            return out

    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            return halves((x, (y,)))


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceRuntimePick:
    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        return tf.stack((x, y), axis=0)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceRuntimePickOfWindows:
    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        return tf.stack((x[:16], y[16:]), axis=0)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceWindowOfRuntimePick:
    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        return tf.stack((x[16:], y[16:]), axis=0)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceNestedRuntimePick:
    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        return tf.stack((y, x), axis=0)


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceScalarRuntimePick:
    @func
    def run(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        return tf.stack((y, x), axis=0)
