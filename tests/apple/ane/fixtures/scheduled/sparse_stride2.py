"""Scheduled HIR for the supported sparse convolution routes."""

from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir import types
from tilefoundry_apple import ane


def pitch(shape, alignment, *, physical=False):
    step = -(-shape[-1] // alignment) * alignment
    if physical:
        return types.Layout(shape, (shape[1] * step, step, step, 1))
    return types.Layout(shape, (0, step, 0, 1))


def wide_sparse_chain():
    xi, mi, yi = (1, 128, 1, 643), (1, 1280, 1, 641), (1, 160, 1, 320)
    xg, xl = pitch(xi, 32), pitch(xi, 8)
    ml, yg, yl = pitch(mi, 8), pitch(yi, 32), pitch(yi, 8)
    gelu = T.ane.Nonlinear.GELU

    @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
    class Program:
        @func
        def main(x: Tensor[xi, "f16", xg, "gmem"], w1: ConstTensor[(1280, 128, 1, 3), "f16p6"],
                 b1: ConstTensor[(1280,), "f16"], w2: ConstTensor[(1280, 1280, 1, 3), "f16p6"],
                 b2: ConstTensor[(160,), "f16"]):
            with Mesh(("engine",), layout=(1,), names=("engine",)):
                staged = tf.schedule((x, tf.empty(Tensor[xi, "f16", xl, "smem"])), op=T.ane.load())
                mid = tf.schedule((staged, w1, tf.empty(Tensor[mi, "f16", ml, "smem"]), b1),
                                  op=T.ane.conv(nonlinear=gelu))
                weight_window = tf.slice(w2, (0, 0, 0, 0), sizes=(160, 1280, 1, 3), strides=(1, 1, 1, 1))
                result = tf.schedule((mid, weight_window, tf.empty(Tensor[yi, "f16", yl, "smem"]), b2),
                                     op=T.ane.conv(stride=(2, 2), nonlinear=gelu))
                out = tf.schedule((result, tf.empty(Tensor[yi, "f16", yg, "gmem"])), op=T.ane.store())
                return out

    return Program


def short_sparse_chain():
    xi = (1, 32, 1, 66)
    yi = (1, 32, 1, 33)
    xg, xl = types.Layout(xi, (3072, 96, 96, 1)), types.Layout(xi, (2304, 72, 72, 1))
    yg, yl = types.Layout(yi, (2048, 64, 64, 1)), types.Layout(yi, (1280, 40, 40, 1))
    gelu = T.ane.Nonlinear.GELU

    @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
    class Program:
        @func
        def main(x: Tensor[xi, "f16", xg, "gmem"], w: ConstTensor[(32, 32, 1, 3), "f16p6"],
                 b: ConstTensor[(32,), "f16"]):
            with Mesh(("engine",), layout=(1,), names=("engine",)):
                staged = tf.schedule((x, tf.empty(Tensor[xi, "f16", xl, "smem"])), op=T.ane.load())
                mid = tf.schedule((staged, w, tf.empty(Tensor[xi, "f16", xl, "smem"]), b),
                                  op=T.ane.conv(padding=(0, 1), nonlinear=gelu))
                result = tf.schedule((mid, w, tf.empty(Tensor[yi, "f16", yl, "smem"]), b),
                                     op=T.ane.conv(stride=(1, 2), padding=(0, 1), nonlinear=gelu))
                out = tf.schedule((result, tf.empty(Tensor[yi, "f16", yg, "gmem"])), op=T.ane.store())
                return out

    return Program


def short_sparse(dtype, padding, bias, gelu):
    xi, yi = (1, 32, 1, 66), (1, 32, 1, 32 + padding)
    xg, xl = pitch(xi, 32), pitch(xi, 8)
    yg, yl = pitch(yi, 32), pitch(yi, 8)
    shape = (32, 32, 1, 3)
    kind = T.ane.Nonlinear.GELU if gelu else T.ane.Nonlinear.NONE
    operation = T.ane.conv(stride=(1, 2), padding=(0, padding), nonlinear=kind)
    if bias:
        @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
        class Program:
            @func
            def main(x: Tensor[xi, "f16", xg, "gmem"], w: ConstTensor[shape, dtype], b: ConstTensor[(32,), "f16"]):
                with Mesh(("engine",), layout=(1,), names=("engine",)):
                    x_l2 = tf.schedule((x, tf.empty(Tensor[xi, "f16", xl, "smem"])), op=T.ane.load())
                    y_l2 = tf.schedule((x_l2, w, tf.empty(Tensor[yi, "f16", yl, "smem"]), b), op=operation)
                    out = tf.schedule((y_l2, tf.empty(Tensor[yi, "f16", yg, "gmem"])), op=T.ane.store())
                    return out
    else:
        @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
        class Program:
            @func
            def main(x: Tensor[xi, "f16", xg, "gmem"], w: ConstTensor[shape, dtype]):
                with Mesh(("engine",), layout=(1,), names=("engine",)):
                    x_l2 = tf.schedule((x, tf.empty(Tensor[xi, "f16", xl, "smem"])), op=T.ane.load())
                    y_l2 = tf.schedule((x_l2, w, tf.empty(Tensor[yi, "f16", yl, "smem"])), op=operation)
                    out = tf.schedule((y_l2, tf.empty(Tensor[yi, "f16", yg, "gmem"])), op=T.ane.store())
                    return out
    return Program


Fp16Stride = short_sparse("f16", 0, False, False)
Fp16Padded = short_sparse("f16", 1, False, False)
PalettePadded = short_sparse("f16p6", 1, False, False)
PaletteBias = short_sparse("f16p6", 1, True, False)
PaletteGelu = short_sparse("f16p6", 1, True, True)
ShortChain = short_sparse_chain()
WideChain = wide_sparse_chain()
