"""Dense reference for a sparse gather with both low and high out-of-range indices."""

from tilefoundry.dsl import Tensor, func, module, tf
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_NEG_INF = float("-inf")


@module(entry="run", target=_TARGET)
class Inputs:
    @func
    def run(q: Tensor[(1, 2, 128, 64), "bf16"], kv: Tensor[(1, 256, 1, 64), "bf16"]):
        base = tf.arange(Tensor[(64,), "i64"], step=3)
        low = tf.full_like(base[:1], value=-1)
        high = tf.full_like(base[:1], value=256)
        idx = tf.concat((base[:1], low, base[2:17], high, base[18:]), axis=0)
        query = tf.cast((tf.cast(q, "f32") - 3.5) * 0.25, "bf16")
        keys = tf.cast((tf.cast(kv, "f32") - 3.5) * 0.25, "bf16")
        return query, keys, idx


@module(entry="run", target=_TARGET)
class Reference:
    inputs = Inputs

    @func
    def run(q: Tensor[(1, 2, 128, 64), "bf16"], kv: Tensor[(1, 256, 1, 64), "bf16"]):
        query, keys, idx = inputs(q, kv)
        query = tf.reshape(query[0:1, 1:2, 32:96, :], (64, 64))
        rows = tf.index_select(tf.reshape(keys, (256, 64)), idx, fill_value=0)
        scores = tf.matmul(query, tf.transpose(rows, perm=(1, 0)), out_dtype="f32")
        live = tf.reshape(tf.binary(idx >= 0, idx < 256, kind="and"), (1, 64))
        weights = tf.cast(tf.softmax(tf.where(live, scores, _NEG_INF), axis=1), "bf16")
        return tf.cast(tf.matmul(weights, rows, out_dtype="f32"), "bf16")
