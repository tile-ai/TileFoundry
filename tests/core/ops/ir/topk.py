# RUN: evaluate %s:UnsortedPairs %s:PairCountsReference
# RUN: evaluate %s:Ranked100Reference %s:DynamicKFromCtxLenPropagatesAsSymbolicOutputAxis
# RUN: evaluate %s:Ranked4096Reference %s:DynamicKFromCtxLenPropagatesAsSymbolicOutputAxis
# RUN: evaluate %s:Selected100Reference %s:SelectLogical
# RUN: evaluate %s:Selected4096Reference %s:SelectLogical
# RUN: tilefoundry analyze %s:SelectLogical --dim POS=100 | filecheck %s --check-prefix=SELECT
# RUN: evaluate %s:Selected100Reference %s:SelectRowMajor
# RUN: evaluate %s:Selected4096Reference %s:SelectRowMajor
# RUN: tilefoundry analyze %s:SelectRowMajor --dim POS=100 | filecheck %s --check-prefix=SELECT
# RUN: evaluate %s:Selected100Reference %s:SelectColumnMajor
# RUN: evaluate %s:Selected4096Reference %s:SelectColumnMajor
# RUN: tilefoundry analyze %s:SelectColumnMajor --dim POS=100 | filecheck %s --check-prefix=SELECT

# SELECT: selected = tf.index_select({{.*}})  # Tensor[(25, 8), "f32"]{{$}}
# SELECT: output = tf.reshape({{.*}})  # Tensor[(1, 25, 8), "f32"]{{$}}

# RUN: roundtrip %s:TopkLargestSorted | filecheck %s --check-prefix=OPTIONS
# OPTIONS: tf.topk(x, k=6, largest=False)

# RUN: tilefoundry analyze %s:TestTopkKeepsUnselectedSplit0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestTopkLayoutDescribesSelection0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestTopkBroadcastHandlesDynamicDim0 --dim S=9 | filecheck %s --check-prefix=LAYOUT2

# LAYOUT0: result =
# LAYOUT0: # Tuple[Tensor[(4, 6), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 6), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}], Tensor[(4, 6), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 6), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tuple[Tensor[(4, 6), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(4, 6), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tuple[Tensor[(6, 9), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(6, 9), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT2-NEXT: return result

# RUN: tilefoundry analyze %s:DynamicKFromCtxLenPropagatesAsSymbolicOutputAxis --dim POS=44 | filecheck %s --check-prefix=TYPE0

# TYPE0: result =
# TYPE0: # Tuple[Tensor[(4, 11), "f32"], Tensor[(4, 11), "i64"]]{{$}}
# TYPE0-NEXT: return result

# RUN: not as_script %s:InvalidKTypeRejected 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:OversizedKRejected 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:PartialInputRejected 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:SplitOnSelectedAxisRejected 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: not as_script %s:SymbolicKHiBoundExceedsStaticAxisRejected 2>&1 | filecheck %s --check-prefix=ERROR5


# ERROR1: {{^}}VerifyError: {{.*}}{{DimVar, or dim expression}}
# ERROR2: {{^}}VerifyError: {{.*}}{{exceeds axis}}
# ERROR3: {{^}}VerifyError: {{.*}}{{x carries Partial}}
# ERROR4: {{^}}VerifyError: {{.*}}{{must not be Split-sharded}}
# ERROR5: {{^}}VerifyError: {{.*}}{{upper bound}}


"""Draw concrete arguments from the first module and bind POS in the second at evaluation.

Each row selects its own residue class, which the static references slice directly.
The 0.01 perturbation preserves a score gap of at least 0.92 for inputs in [-4, 4].
For unsorted results, 171 inverts multiplication by 3 modulo 256. Each of the
six expected pairs must occur once per row, in any order.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import dim
from tilefoundry.target import cpu

_POS = DimVar('POS', 1, 8192)
_K = dim.minimum(512, _POS // 4)
SymbolicKHiBoundExceedsStaticAxisRejected_topk_dyn_big_k = DimVar('topk_dyn_big_k', 1, 1999)


@module(entry='run', target=cpu.Target())
class DynamicKFromCtxLenPropagatesAsSymbolicOutputAxis:

    @func
    def run(x0: Tensor[(4, _POS), 'f32', ((4, _POS), (_POS, 1))]):
        pos = tf.arange(Tensor[(_POS,), "i64"])
        row = tf.reshape(tf.arange(Tensor[(4,), "i64"]), new_shape=(4, 1))
        bonus = tf.cast(pos % 4 == row, dtype="i64") * 8192
        score = tf.cast(bonus - pos, dtype="f32") + 0.01 * x0
        result = tf.topk(score, k=_K)
        return result


@module(entry='run', target=cpu.Target())
class InvalidKTypeRejected:

    @func
    def run(x0: Tensor[(4, 256), 'f32']):
        result = tf.topk(x0, k='oops')
        return result


@module(entry='run', target=cpu.Target())
class OversizedKRejected:

    @func
    def run(x0: Tensor[(4, 256), 'f32']):
        result = tf.topk(x0, k=300)
        return result


@module(entry='run', target=cpu.Target())
class PartialInputRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4, 256) @ {gpu.g @ P('max')}]):
        result = tf.topk(x0, k=2)
        return result


@module(entry='run', target=cpu.Target())
class SplitOnSelectedAxisRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4, 4 @ gpu.g, 64)]):
        result = tf.topk(x0, k=2)
        return result


@module(entry='run', target=cpu.Target())
class SymbolicKHiBoundExceedsStaticAxisRejected:

    @func
    def run(x0: Tensor[(4, 100), 'f32']):
        result = tf.topk(x0, k=SymbolicKHiBoundExceedsStaticAxisRejected_topk_dyn_big_k)
        return result


S = DimVar('S', 1, 63)


@module(entry='run', target=cpu.Target())
class TestTopkKeepsUnselectedSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4 @ gpu.g, 256)]):
        result = tf.topk(x0, k=6)
        return result


@module(entry='run', target=cpu.Target())
class TestTopkLayoutDescribesSelection0:

    @func
    def run(x0: Tensor[(4, 256), 'f32']):
        result = tf.topk(x0, k=6)
        return result


@module(entry='run', target=cpu.Target())
class TestTopkBroadcastHandlesDynamicDim0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(256, S), 'f32', ((256, S), (S, 1)) @ gpu]):
        result = tf.topk(x0, k=6, axis=0)
        return result


@module(entry="f", target=cpu.Target())
class TopkLargestSorted:
    @func
    def f(x: Tensor[(4, 256), "f32"]):
        v = tf.topk(x, k=6, axis=-1, largest=False, sorted=True)
        return v


@module(entry="run", target=cpu.Target())
class UnsortedPairs:
    @func
    def run():
        row = tf.reshape(tf.arange(Tensor[(4,), "i64"]), new_shape=(4, 1))
        col = tf.arange(Tensor[(256,), "i64"])
        scores = tf.cast((col * 3 + row) % 256, dtype="f32")
        values, indices = tf.topk(scores, k=6, sorted=False)
        target = tf.arange(Tensor[(6,), "i64"], start=250)
        location = ((target - row) * 171) % 256
        want = tf.reshape(tf.cast(target, dtype="f32"), new_shape=(1, 6, 1))
        paired = tf.reshape(location, new_shape=(4, 6, 1))
        same_value = tf.reshape(values, new_shape=(4, 1, 6)) == want
        same_index = tf.reshape(indices, new_shape=(4, 1, 6)) == paired
        matches = tf.cast(same_value, dtype="i64") * tf.cast(same_index, dtype="i64")
        return tf.reduce(matches, axes=(2,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=cpu.Target())
class PairCountsReference:
    @func
    def run():
        return tf.full_like(tf.zeros(Tensor[(4, 6), "i64"]), value=1)


@module(entry="run", target=cpu.Target())
class Ranked100Reference:
    @func
    def run(x: Tensor[(4, 100), "f32"]):
        base = tf.arange(Tensor[(25,), "i64"], step=4)
        indices = tf.stack((base, base + 1, base + 2, base + 3), axis=0)
        picked = tf.concat([x[i : i + 1, i:100:4] for i in range(4)], axis=0)
        values = tf.cast(8192 - indices, dtype="f32") + 0.01 * picked
        return values, indices


@module(entry="run", target=cpu.Target())
class Selected100Reference:
    @func
    def run(x: Tensor[(1, 100), "f32"], table: Tensor[(100, 8), "f32"]):
        return tf.reshape(table[1:50:2, :], new_shape=(1, 25, 8))


@module(entry="run", target=cpu.Target())
class Ranked4096Reference:
    @func
    def run(x: Tensor[(4, 4096), "f32"]):
        base = tf.arange(Tensor[(512,), "i64"], step=4)
        indices = tf.stack((base, base + 1, base + 2, base + 3), axis=0)
        picked = tf.concat([x[i : i + 1, i:2048:4] for i in range(4)], axis=0)
        values = tf.cast(8192 - indices, dtype="f32") + 0.01 * picked
        return values, indices


@module(entry="run", target=cpu.Target())
class Selected4096Reference:
    @func
    def run(x: Tensor[(1, 4096), "f32"], table: Tensor[(4096, 8), "f32"]):
        return tf.reshape(table[1:1024:2, :], new_shape=(1, 512, 8))


@module(entry="run", target=cpu.Target())
class SelectLogical:
    @func
    def run(x: Tensor[(1, _POS), "f32"], table: Tensor[(_POS, 8), "f32"]):
        pos = tf.arange(Tensor[(_POS,), "i64"])
        score = tf.cast((pos % 2) * 8192 - pos, dtype="f32") + 0.01 * x
        pair = tf.topk(score, k=_K)
        flat = tf.reshape(pair[1], new_shape=(_K,))
        selected = tf.index_select(table, flat, dim=0)
        output = tf.reshape(selected, new_shape=(1, _K, 8))
        return output


@module(entry="run", target=cpu.Target())
class SelectRowMajor:
    @func
    def run(x: Tensor[(1, _POS), "f32"], table: Tensor[(_POS, 8), "f32", ((_POS, 8), (8, 1))]):
        pos = tf.arange(Tensor[(_POS,), "i64"])
        score = tf.cast((pos % 2) * 8192 - pos, dtype="f32") + 0.01 * x
        pair = tf.topk(score, k=_K)
        flat = tf.reshape(pair[1], new_shape=(_K,))
        selected = tf.index_select(table, flat, dim=0)
        output = tf.reshape(selected, new_shape=(1, _K, 8))
        return output


@module(entry="run", target=cpu.Target())
class SelectColumnMajor:
    @func
    def run(x: Tensor[(1, _POS), "f32"], table: Tensor[(_POS, 8), "f32", ((_POS, 8), (1, _POS))]):
        pos = tf.arange(Tensor[(_POS,), "i64"])
        score = tf.cast((pos % 2) * 8192 - pos, dtype="f32") + 0.01 * x
        pair = tf.topk(score, k=_K)
        flat = tf.reshape(pair[1], new_shape=(_K,))
        selected = tf.index_select(table, flat, dim=0)
        output = tf.reshape(selected, new_shape=(1, _K, 8))
        return output
