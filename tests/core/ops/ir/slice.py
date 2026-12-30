# RUN: roundtrip %s:ReversedWindow
# RUN: tilefoundry analyze %s:ReversedWindow | filecheck %s --check-prefix=REVERSED
# RUN: tilefoundry analyze %s:UnboundAxis | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s:ScaledStride | filecheck %s --check-prefix=STEP
# RUN: tilefoundry analyze %s:ScaledSymbolicStride --dim slice_stride=3 | filecheck %s --check-prefix=SYMBOLIC
# RUN: tilefoundry analyze %s:RuntimeStart | filecheck %s --check-prefix=RUNTIME
# RUN: tilefoundry analyze %s:RuntimeWindowKeepsSplitTarget --dim slice_seq=131 | filecheck %s --check-prefix=SEQ
# RUN: tilefoundry analyze %s:QkvShards | filecheck %s --check-prefix=QKV
# RUN: tilefoundry analyze %s:NestedShardWindows | filecheck %s --check-prefix=NESTED
# RUN: tilefoundry analyze %s:RowsAndColumns | filecheck %s --check-prefix=ROWCOL
# RUN: not as_script %s:SplitAxisStatic 2>&1 | filecheck %s --check-prefix=SPLIT
# RUN: not as_script %s:SplitAxisRuntime 2>&1 | filecheck %s --check-prefix=SPLIT
# RUN: not as_script %s:NarrowSplitAxis 2>&1 | filecheck %s --check-prefix=NARROW

# REVERSED: result = {{.*}} # Tensor[(0, 4), {{.*}}]{{$}}
# UNBOUND: result = {{.*}} # Tensor[{{.*}}, ShardLayout( layout=Layout((4, 4, 16), (128, 32, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# STEP: result = {{.*}} # Tensor[{{.*}}, ShardLayout( layout=Layout((4, 4, 8), (128, 32, 2)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# SYMBOLIC: result = {{.*}} # Tensor[{{.*}}ShardLayout( layout=Layout({{.*}}, (12, {{.*}}]{{$}}
# RUNTIME: result = {{.*}} # Tensor[{{.*}}, ShardLayout( layout=Layout((4, 4, 16), (128, 32, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# SEQ: result = {{.*}} # Tensor[{{.*}}, ShardLayout( layout=Layout((1, 128, 16, 128), (0, 2048, 128, 1)), attrs=(S(2),), mesh=Mesh((Topology("gpu", 16),), layout=(16,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# QKV-DAG: q = {{.*}} # Tensor[{{.*}}, ShardLayout(
# QKV-DAG: q_used = {{.*}} # Tensor[{{.*}}, ShardLayout(
# QKV-DAG: k = {{.*}} # Tensor[{{.*}}, ShardLayout(
# QKV-DAG: v = {{.*}} # Tensor[{{.*}}, ShardLayout(
# QKV-DAG: kv_used = {{.*}} # Tensor[{{.*}}, ShardLayout(
# NESTED: result = {{.*}} # Tensor[{{.*}}, ShardLayout( layout=Layout((4, 4, 8), (128, 32, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# ROWCOL: rows = {{.*}} # Tensor[(256, 2048), "{{[^"]+}}"{{(?:, "[^"]+")?}}]{{$}}
# ROWCOL: cols = {{.*}} # Tensor[{{.*}}, ((1024, 512), (2048, 1)){{(?:, "[^"]+")?}}]{{$}}
# ROWCOL: dynamic = {{.*}} # Tensor[(256, 2048), "{{[^"]+}}"{{(?:, "[^"]+")?}}]{{$}}
# SPLIT: {{^}}VerifyError: {{.*}}Slice narrows axis 0, which mesh axis 0 splits{{.*}}Slice before placing, or reshard to a layout that leaves axis 0 whole
# NARROW: {{^}}VerifyError: {{.*}}Slice narrows axis 0

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_GPU = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))
_SPLIT_ROWS = ShardLayout(Layout((4, 4, 32), (128, 32, 1)), (S(0),), _GPU)
_STRIDE = DimVar("slice_stride", 1, 64)
_SEQ = DimVar("slice_seq", 1, 4096)
_GPU16 = Mesh((Topology("gpu", 16),), layout=(16,), names=("g",))
_GPU8 = Mesh((Topology("gpu", 8),), layout=(8,), names=("g",))
_GPU2 = Mesh((Topology("gpu", 2),), layout=(2,), names=("g",))


@module(entry="run", target=cpu.Target())
class ReversedWindow:
    @func
    def run(source: Tensor[(8, 4), "f32"]):
        result = source[8:4, :]
        return result


@module(entry="run", target=cpu.Target())
class UnboundAxis:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS]):
        result = source[:, :16]
        return result


@module(entry="run", target=cpu.Target())
class ScaledStride:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS]):
        result = source[:, :16:2]
        return result


@module(entry="run", target=cpu.Target())
class ScaledSymbolicStride:
    @func
    def run(
        source: Tensor[
            (16, 32), "f32", ShardLayout(Layout((16, 4, 8), (2 * _STRIDE, 8, 1)), (S(1),), _GPU)
        ],
    ):
        result = source[::2, :]
        return result


@module(entry="run", target=cpu.Target())
class SplitAxisStatic:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS]):
        return source[:8, :]


@module(entry="run", target=cpu.Target())
class SplitAxisRuntime:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS], rows: Tensor[(), "i64"]):
        return tf.slice(source, (0, 0), sizes=(rows, 32), strides=(1, 1))


@module(entry="run", target=cpu.Target())
class RuntimeStart:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS], start: Tensor[(), "i64"]):
        result = tf.slice(source, (0, start), sizes=(16, 16), strides=(1, 1))
        return result


@module(entry="run", target=cpu.Target())
class RuntimeWindowKeepsSplitTarget:
    @func
    def run(
        source: Tensor[
            (1, _SEQ, 16, 128), "f32", ShardLayout(Layout((1, _SEQ, 16, 128)), (S(2),), _GPU16)
        ],
        start: Tensor[(), "i64"],
    ):
        result = tf.slice(source, (0, start, 0, 0), sizes=(1, 128, 16, 128), strides=(1, 1, 1, 1))
        return result


@module(entry="run", target=cpu.Target())
class QkvShards:
    @func
    def run(
        source: Tensor[
            (64, 8, 6, 16), "f32", ShardLayout(Layout((64, 8, 6, 16)), (S(1),), _GPU8), "smem"
        ],
    ):
        q = source[:, :, :4, :]
        k = source[:, :, 4:5, :]
        v = source[:, :, 5:6, :]
        q_used = q + q
        kv_used = k + v
        return q_used, kv_used


@module(entry="run", target=cpu.Target())
class NestedShardWindows:
    @func
    def run(source: Tensor[(16, 32), "f32", _SPLIT_ROWS]):
        first = source[:, 4:20]
        result = first[:, 2:10]
        return result


@module(entry="run", target=cpu.Target())
class RowsAndColumns:
    @func
    def run(source: Tensor[(1024, 2048), "f32"], start: Tensor[(), "i64"]):
        rows = source[:256, :]
        cols = source[:, :512]
        dynamic = tf.slice(source, (start, 0), sizes=(256, 2048), strides=(1, 1))
        return rows, cols, dynamic


@module(entry="run", target=cpu.Target())
class NarrowSplitAxis:
    @func
    def run(source: Tensor[(4, 3), "f32", ShardLayout(Layout((2, 2, 3)), (S(0),), _GPU2)]):
        return source[:3, :]
