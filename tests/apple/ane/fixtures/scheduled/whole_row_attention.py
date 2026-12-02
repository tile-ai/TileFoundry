"""Schedule the verified whole-row LayerNorm and projection passes."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli
from tilefoundry_apple.ane.passes.lowering import OutputNames


def whole_row_attention():
    source = """from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir.expr import BinaryKind, ReduceKind
from tilefoundry.ir.types import Layout
from tilefoundry_apple import ane
from tests.apple.ane.fixtures.scheduled.sparse_stride2 import pitch

Row = Tensor[(1, 1280, 1, 1536), "f16"]
Affine = Tensor[(1, 1280, 1, 1), "f16"]
Transposed = Tensor[(1, 1536, 1, 1280), "f16"]
Local = Tensor[(1, 1536, 1, 1280), "f16", pitch((1, 1536, 1, 1280), 8), "smem"]
Stats = Tensor[(1, 1536, 1, 1), "f16", Layout((1, 1536, 1, 1), (0, 8, 0, 0)), "smem"]
Group = Tensor[(1, 192, 1, 1), "f16", Layout((1, 192, 1, 1), (0, 8, 0, 0)), "smem"]
Vector = Tensor[(1, 1280, 1, 1), "f16", Layout((1, 1280, 1, 1), (0, 8, 0, 0)), "smem"]
First = Tensor[(1, 256, 1, 1536), "f16"]
Rest = Tensor[(1, 1024, 1, 1536), "f16"]
Weight = (1280, 1280, 1, 1)
Bias = (1280,)
EPSILON = float.fromhex("0x1.5p-17")

@module(entry="whole_row", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def whole_row(x: Row, scale: Affine, ln_bias: Affine,
                  w_q: ConstTensor[Weight, "f16p6"], b_q: ConstTensor[Bias, "f16"],
                  w_k: ConstTensor[Weight, "f16p6"],
                  w_v: ConstTensor[Weight, "f16p6"], b_v: ConstTensor[Bias, "f16"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            xt = tf.schedule((x, tf.empty(Transposed)), op=T.ane.bypass(perm=(2, 1, 0), row_stage=0))
            means = tf.empty(Stats)
            variance = tf.empty(Stats)
"""
    for square in (False, True):
        result = "variance" if square else "means"
        for group, start in enumerate(reversed(range(0, 1536, 192))):
            stop = start + 192
            extra = ", square=True, post=T.ane.Post.RSQRT, epsilon=EPSILON" if square else ""
            mean = f", means[:, {start}:{stop}, :, :]" if square else ""
            source += f"""            group = tf.schedule((xt[:, {start}:{stop}, :, :], tf.empty(Group){mean}),
                op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, scale=1 / 1280,
                                row_group={group}{extra}))
            {result} = tf.insert_slice({result}, group, (0, {start}, 0, 0))
"""
    source += """            normalized = tf.schedule((xt, variance, tf.empty(Local), means),
                op=T.ane.binary(kind=BinaryKind.MUL, row_stage=0))
            row = tf.schedule((normalized, tf.empty(Row)), op=T.ane.bypass(perm=(2, 1, 0), row_stage=1))
            gain = tf.schedule((scale, tf.empty(Vector)), op=T.ane.load(row_stage=1))
            scaled = tf.schedule((row, gain, tf.empty(Row)), op=T.ane.binary(kind=BinaryKind.MUL, row_stage=1))
            bias = tf.schedule((ln_bias, tf.empty(Vector)), op=T.ane.load(row_stage=2))
            shifted = tf.schedule((scaled, bias, tf.empty(Row)), op=T.ane.binary(kind=BinaryKind.ADD, row_stage=2))
"""
    for stage, role in enumerate(("v", "q", "k")):
        source += f"            {role} = tf.empty(Row)\n"
        for phase, (start, stop, type_name) in enumerate(((1024, 1280, "First"), (0, 1024, "Rest"))):
            bias = f", b_{role}[{start}:{stop}]" if role != "k" else ""
            desc = stage * 2 + phase
            source += f"""            window = tf.schedule((shifted, w_{role}[{start}:{stop}, :, :, :], tf.empty({type_name}){bias}),
                                op=T.ane.conv(source_dma=True, row_stage={desc}))
            {role} = tf.insert_slice({role}, window, (0, {start}, 0, 0))
"""
    source += "            return v, q, k\n"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "whole_row.py"
        path.write_text(source)
        program = cli.load_authored_ir(str(path))
    program.entry_function().attach_metadata(OutputNames(("v", "q", "k")))
    return program


Program = whole_row_attention()
