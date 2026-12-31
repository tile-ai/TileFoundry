# RUN: roundtrip %s:WarpMma
# RUN: evaluate %s:WarpMma %s:WarpReference
# RUN: evaluate %s:SharedWgmma %s:GroupReference
# RUN: evaluate %s:RegisterWgmma %s:GroupReference

"""The scheduled atom adds its f32 product without first rounding to the operand dtype."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")


def dense(rows, cols):
    @module(entry="run", target=_TARGET)
    class Dense:
        @func
        def run(a: Tensor[(rows, cols), "f32"], b: Tensor[(cols, 8), "f32"], acc: Tensor[(rows, 8), "f32"]):
            tiny = tf.full_like(a[:, :1], value=0.00390625)
            exact_a = tf.concat((tiny, a[:, 1:]), axis=1)
            return acc + tf.matmul(exact_a, b, out_dtype="f32")

    return Dense


WarpReference = dense(16, 16)
GroupReference = dense(64, 32)


@module(entry="run", target=_TARGET, topologies=(Topology("cta", 1), Topology("thread", 32)))
class WarpMma:
    @func
    def run(a: Tensor[(16, 16), "f32"], b: Tensor[(16, 8), "f32"], acc: Tensor[(16, 8), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as w:
                tiny = tf.full_like(a[:, :1], value=0.00390625)
                input_a = tf.cast(tf.concat((tiny, a[:, 1:]), axis=1), "bf16")
                input_b = tf.cast(b, "bf16")
                lhs = tf.reshard(input_a, ((2, 8 @ w.lane, 2, 4 @ w.warp, 2), (128, 16, 8, 2, 1)), "rmem")
                rhs = tf.reshard(input_b, ((2, 4 @ w.warp, 2, 8 @ w.lane), (64, 16, 8, 1)), "rmem")
                held = tf.reshard(acc, ((2, 8 @ w.lane, 4 @ w.warp, 2), (64, 8, 2, 1)), "rmem")
                return tf.schedule((held, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm80.Mma()))



_GROUP_TOPS = (Topology("cta", 1), Topology("thread", 128))
_RHS = Layout(((2, 16), (8,)), ((128, 1), (16,)))


@module(entry="run", target=_TARGET, topologies=_GROUP_TOPS)
class SharedWgmma:
    @func
    def run(a: Tensor[(64, 32), "f32"], b: Tensor[(32, 8), "f32"], acc: Tensor[(64, 8), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as w:
                tiny = tf.full_like(a[:, :1], value=0.00390625)
                input_a = tf.cast(tf.concat((tiny, a[:, 1:]), axis=1), "fp8e4m3")
                lhs = tf.reshard(input_a, Layout(((8, 8), (2, 16)), ((256, 16), (128, 1))), "smem")
                rhs = tf.reshard(tf.cast(b, "fp8e4m3"), _RHS, "smem")
                held = tf.reshard(acc, ((4 @ w.warp, 2, 8 @ w.lane8, 1, 4 @ w.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem")
                return tf.schedule((held, lhs, rhs), op=T.tiled_mma(
                    atom=T.cuda.sm90.Wgmma(n=8, dtype="fp8e4m3", form=T.cuda.sm90.Form.SS)
                ))


@module(entry="run", target=_TARGET, topologies=_GROUP_TOPS)
class RegisterWgmma:
    @func
    def run(a: Tensor[(64, 32), "f32"], b: Tensor[(32, 8), "f32"], acc: Tensor[(64, 8), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as w:
                tiny = tf.full_like(a[:, :1], value=0.00390625)
                input_a = tf.cast(tf.concat((tiny, a[:, 1:]), axis=1), "fp8e4m3")
                lhs = tf.reshard(input_a, ((4 @ w.warp, 2, 8 @ w.lane8, 2, 4 @ w.lane4, 4), (16, 8, 1, 1024, 256, 64)), "rmem")
                rhs = tf.reshard(tf.cast(b, "fp8e4m3"), _RHS, "smem")
                held = tf.reshard(acc, ((4 @ w.warp, 2, 8 @ w.lane8, 1, 4 @ w.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem")
                return tf.schedule((held, lhs, rhs), op=T.tiled_mma(
                    atom=T.cuda.sm90.Wgmma(n=8, dtype="fp8e4m3", form=T.cuda.sm90.Form.RS)
                ))
