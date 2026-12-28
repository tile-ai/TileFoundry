"""Scheduled HIR for the supported sparse convolution routes."""

from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir import types
from tilefoundry_apple import ane


def pitch(shape, alignment, *, physical=False):
    step = -(-shape[-1] // alignment) * alignment
    if physical:
        return types.Layout(shape, (shape[1] * step, step, step, 1))
    return types.Layout(shape, (0, step, 0, 1))


def short_sparse(dtype, padding, bias, gelu):
    xi, yi = (1, 32, 1, 66), (1, 32, 1, 32 + padding)
    xg = pitch(xi, 32)
    yg = pitch(yi, 32)
    shape = (32, 32, 1, 3)
    kind = T.ane.Nonlinear.GELU if gelu else T.ane.Nonlinear.NONE
    operation = T.ane.conv(stride=(1, 2), padding=(0, padding), nonlinear=kind, source_dma=True)
    if bias:
        @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
        class Program:
            @func
            def main(x: Tensor[xi, "f16", xg, "gmem"], w: ConstTensor[shape, dtype], b: ConstTensor[(32,), "f16"]):
                with Mesh(("engine",), layout=(1,), names=("engine",)):
                    out = tf.schedule((x, w, tf.empty(Tensor[yi, "f16", yg, "gmem"]), b), op=operation)
                    return out
    else:
        @module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
        class Program:
            @func
            def main(x: Tensor[xi, "f16", xg, "gmem"], w: ConstTensor[shape, dtype]):
                with Mesh(("engine",), layout=(1,), names=("engine",)):
                    out = tf.schedule((x, w, tf.empty(Tensor[yi, "f16", yg, "gmem"])), op=operation)
                    return out
    return Program


Fp16Stride = short_sparse("f16", 0, False, False)
Fp16Padded = short_sparse("f16", 1, False, False)
PalettePadded = short_sparse("f16p6", 1, False, False)
PaletteBias = short_sparse("f16p6", 1, True, False)
PaletteGelu = short_sparse("f16p6", 1, True, True)


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class SplitPaletteGelu:
    @func
    def main(
        x: Tensor[(1, 32, 1, 66), "f16", ((1, 32, 1, 66), (3072, 96, 96, 1)), "gmem"],
        w: ConstTensor[(64, 32, 1, 3), "f16p6"],
        b: ConstTensor[(64,), "f16"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            out = tf.empty(Tensor[(1, 64, 1, 32), "f16", ((1, 64, 1, 32), (2048, 32, 32, 1)), "gmem"])
            op = T.ane.conv(stride=(1, 2), nonlinear=T.ane.Nonlinear.GELU, source_dma=True)
            right = tf.schedule(
                (x, w[32:64, :, :, :],
                 tf.empty(Tensor[(1, 32, 1, 32), "f16", ((1, 32, 1, 32), (1024, 32, 32, 1)), "gmem"]),
                 b[32:64]), op=op,
            )
            out = tf.insert_slice(out, right, (0, 32, 0, 0))
            left = tf.schedule(
                (x, w[0:32, :, :, :],
                 tf.empty(Tensor[(1, 32, 1, 32), "f16", ((1, 32, 1, 32), (1024, 32, 32, 1)), "gmem"]),
                 b[0:32]), op=op,
            )
            return tf.insert_slice(out, left, (0, 0, 0, 0))
