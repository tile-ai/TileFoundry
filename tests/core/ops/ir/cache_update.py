# RUN: roundtrip %s:PartialCacheWrite
# RUN: evaluate %s:PartialCacheWrite %s:PartialCacheReference --rtol 1e-5 --atol 1e-5
# RUN: not evaluate %s:NegativeCachePosition %s:CacheReference 2>&1 | filecheck %s --check-prefix=BOUNDS0
# RUN: not evaluate %s:TooManyCacheRows %s:CacheReference 2>&1 | filecheck %s --check-prefix=BOUNDS1
# RUN: not evaluate %s:CacheCapacityExceeded %s:CacheReference 2>&1 | filecheck %s --check-prefix=BOUNDS2

# BOUNDS0: {{^}}EvalError: {{.*}}must be >= 0
# BOUNDS1: {{^}}EvalError: {{.*}}1 <= s
# BOUNDS2: {{^}}EvalError: {{.*}}exceeds cache capacity

# RUN: not as_script %s:CompleteCachePartialNewRejected 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:PartialCachePlainNewRejected 2>&1 | filecheck %s --check-prefix=ERROR3


# ERROR2: {{^}}VerifyError: {{.*}}{{new carries Partial}}
# ERROR3: {{^}}VerifyError: {{.*}}{{cache carries a Partial}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class CompleteCachePartialNewRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 16, 4, 8), 'bf16'], x1: Tensor[(1,), 'i32'], x2: Tensor[(1,), 'i32'], x3: Tensor[(1, 4, 4, 8), 'bf16', (1, 4, 4, 8) @ {gpu.g @ P('sum')}]):
        result = tf.cache_update(x0, x1, x2, x3)
        return result


@module(entry='run', target=cpu.Target())
class PartialCachePlainNewRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 16, 4, 8), 'bf16', (1, 16, 4, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(1,), 'i32'], x2: Tensor[(1,), 'i32'], x3: Tensor[(1, 4, 4, 8), 'bf16']):
        result = tf.cache_update(x0, x1, x2, x3)
        return result


@module(entry="run", target=cpu.Target())
class NegativeCachePosition:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        position = tf.cast(tf.stack((-1,), axis=0), dtype="i32")
        count = tf.cast(tf.stack((1,), axis=0), dtype="i32")
        return tf.cache_update(cache, position, count, new)


@module(entry="run", target=cpu.Target())
class TooManyCacheRows:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        position = tf.cast(tf.stack((5,), axis=0), dtype="i32")
        count = tf.cast(tf.stack((5,), axis=0), dtype="i32")
        return tf.cache_update(cache, position, count, new)


@module(entry="run", target=cpu.Target())
class CacheCapacityExceeded:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        position = tf.cast(tf.stack((14,), axis=0), dtype="i32")
        count = tf.cast(tf.stack((4,), axis=0), dtype="i32")
        return tf.cache_update(cache, position, count, new)


@module(entry="run", target=cpu.Target())
class CacheReference:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        return cache


@module(entry="run", target=cpu.Target())
class PartialCacheWrite:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        scalar = tf.zeros(Tensor[(1,), "i32"])
        position = tf.full_like(scalar, value=7)
        count = tf.full_like(scalar, value=2)
        return tf.cache_update(cache, position, count, new)


@module(entry="run", target=cpu.Target())
class PartialCacheReference:
    @func
    def run(cache: Tensor[(1, 16, 4, 8), "f32"], new: Tensor[(1, 4, 4, 8), "f32"]):
        return tf.concat((cache[:, :7, :, :], new[:, :2, :, :], cache[:, 9:, :, :]), axis=1)
