"""Scheduled channel LayerNorm and three projections for a whole-row ANE profile."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli
from tilefoundry_apple.ane.codegen import whole_row
from tilefoundry_apple.ane.passes import lowering


def whole_row_attention():
    source = """from tilefoundry.dsl import *
from tilefoundry.ir.types import Layout
from tilefoundry_apple import ane

Row = Tensor[(1, 1280, 12, 128), "f16"]
Affine = Tensor[(1, 1280, 1, 128), "f16"]
Local = Tensor[(1, 1280, 1, 128), "f16", None, "smem"]
Tokens = Tensor[(1, 128, 1, 1280), "f16", None, "smem"]
Stats = Tensor[(1, 1, 1, 128), "f16", None, "smem"]
Window = Tensor[(1, 1280, 1, 128), "f16", Layout((1, 1280, 1, 128), (1966080, 1536, 128, 1)), "gmem"]
Weight = (1280, 1280, 1, 1)
Bias = (1280,)
EPSILON = float.fromhex("0x1.5p-17")

@module(entry="whole_row", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def whole_row(x: Row, scale: Affine, ln_bias: Affine,
                  w_q: ConstTensor[Weight, "f16p6"], b_q: ConstTensor[Bias, "f16"],
                  w_k: ConstTensor[Weight, "f16p6"], b_k: ConstTensor[Bias, "f16"],
                  w_v: ConstTensor[Weight, "f16p6"], b_v: ConstTensor[Bias, "f16"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            gain = tf.schedule((scale, tf.empty(Local)), op=T.ane.load())
            shift = tf.schedule((ln_bias, tf.empty(Local)), op=T.ane.load())
            q = tf.empty(Row)
            k = tf.empty(Row)
            v = tf.empty(Row)
"""
    for row in range(12):
        source += f"""            start = (0, 0, {row}, 0)
            tile = tf.slice(x, start, sizes=(1, 1280, 1, 128), strides=(1, 1, 1, 1))
            local = tf.schedule((tile, tf.empty(Local)), op=T.ane.load())
            tokens = tf.schedule((local, tf.empty(Tokens)), op=T.ane.bypass(perm=(2, 1, 0)))
            mean = tf.schedule((tokens, tf.empty(Stats)),
                               op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM,
                                               scale=1 / 1280, to_width=True))
            centered = tf.schedule((local, mean, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.SUB))
            tokens = tf.schedule((centered, tf.empty(Tokens)), op=T.ane.bypass(perm=(2, 1, 0)))
            inv = tf.schedule((tokens, tf.empty(Stats)),
                              op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, square=True,
                                              post=T.ane.Post.RSQRT, epsilon=EPSILON, scale=1 / 1280, to_width=True))
            normalized = tf.schedule((centered, inv, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.MUL))
            scaled = tf.schedule((normalized, gain, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.MUL))
            shifted = tf.schedule((scaled, shift, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.ADD))
"""
        for role in ("q", "k", "v"):
            source += f"""            projected = tf.schedule((shifted, w_{role}, tf.empty(Local), b_{role}), op=T.ane.conv())
            stored = tf.schedule((projected, tf.empty(Window)), op=T.ane.store())
            {role} = tf.insert_slice({role}, stored, start)
"""
    source += "            return q, k, v\n"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "whole_row.py"
        path.write_text(source)
        program = cli.load_authored_ir(str(path))
    entry = program.entry_function()
    entry.attach_metadata(whole_row.WholeRowAttention())
    entry.attach_metadata(lowering.OutputNames(("q", "k", "v")))
    return program


Program = whole_row_attention()
