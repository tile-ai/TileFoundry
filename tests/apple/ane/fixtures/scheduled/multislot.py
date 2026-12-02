"""Schedule loads, convolutions and stores across several I/O segments."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli


def multislot(names, outputs, *, convolution=True, missing_store=False):
    params = ", ".join(f"{name}: Global" for name in names)
    if convolution:
        params += ', w: ConstTensor[(32, 32, 1, 1), "f16"]'
    lines = [f"""from tilefoundry.dsl import *
from tilefoundry_apple import ane

Global = Tensor[(1, 32, 1, 128), "f16", None, "gmem"]
Local = Tensor[(1, 32, 1, 128), "f16", None, "smem"]

@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def forward({params}):
        with Mesh(("engine",), layout=(1,), names=("engine",)):"""]
    indent = " " * 12
    for i, name in enumerate(names):
        lines.append(f"{indent}x{i} = tf.schedule(({name}, tf.empty(Local)), op=T.ane.load())")
    if outputs == 1:
        for i in range(1, len(names)):
            lines.append(f"{indent}x0 = tf.schedule((x0, x{i}, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.ADD))")
    for i in range(outputs):
        operands = f"x{i}, w, tf.empty(Local)" if convolution else f"x{i}, tf.empty(Local)"
        op = "conv(nonlinear=T.ane.Nonlinear.GELU)" if convolution else "unary()"
        lines.append(f"{indent}y{i} = tf.schedule(({operands}), op=T.ane.{op})")
        if missing_store and i == outputs - 1:
            lines.append(f"{indent}out{i} = tf.empty(Global)")
        else:
            lines.append(f"{indent}out{i} = tf.schedule((y{i}, tf.empty(Global)), op=T.ane.store())")
    lines.append(f"{indent}return " + ", ".join(f"out{i}" for i in range(outputs)))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "multislot.py"
        path.write_text("\n".join(lines) + "\n")
        return cli.load_authored_ir(str(path))


OneInOneOut = multislot(("in0",), 1)
TwoInOneOut = multislot(("in0", "in1"), 1)
ThreeInThreeOut = multislot(("in0", "in1", "in2"), 3)
FourInOneOut = multislot(("in0", "in1", "in2", "in3"), 1)
MissingStore = multislot(("in0", "in1", "in2"), 3, missing_store=True)
SevenBytes = multislot(("abcdefg",), 1, convolution=False)
EightBytes = multislot(("abcdefgh",), 1, convolution=False)
NineBytes = multislot(("abcdefghi",), 1, convolution=False)
