"""Split 6- and 8-bit feed-forward coefficients across verified output windows."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli

WINDOWS = {6: (1024, 256), 8: (768, 192)}


def _activation(channels, space):
    shape = (1, channels, 1, 128)
    return f'Tensor[{shape}, "f16", ({shape}, ({channels * 128}, 128, 128, 1)), "{space}"]'


def ffn_source(bits):
    activation = _activation(1280, "gmem")
    entry = f"palette_ffn_{bits}"
    lines = [f'''from tilefoundry.dsl import *
from tilefoundry_apple import ane

@module(entry="{entry}", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def {entry}(
        x: {activation},
        w1: ConstTensor[(5120, 1280, 1, 1), "f16p{bits}", ((5120, 1280, 1, 1), (1280, 1, 1, 1)), "gmem"],
        b1: ConstTensor[(5120,), "f16", ((5120,), (1,)), "gmem"],
        w2: ConstTensor[(1280, 5120, 1, 1), "f16p{bits}", ((1280, 5120, 1, 1), (5120, 1, 1, 1)), "gmem"],
        b2: ConstTensor[(1280,), "f16", ((1280,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty({_activation(1280, "smem")})), op=T.ane.load())''']
    for layer, (outputs, window, source, dest) in enumerate(
        zip((5120, 1280), WINDOWS[bits], ("xs", "hidden"), ("hidden", "projected"), strict=True), start=1
    ):
        lines.append(f'            {dest} = tf.empty({_activation(outputs, "smem")})')
        nonlinear = "nonlinear=T.ane.Nonlinear.GELU" if layer == 1 else ""
        for start in range(0, outputs, window):
            stop = min(start + window, outputs)
            lines.append(
                f"            result = tf.schedule(({source}, w{layer}[{start}:{stop}, :, :, :], "
                f'tf.empty({_activation(stop - start, "smem")}), b{layer}[{start}:{stop}]), '
                f"op=T.ane.conv({nonlinear}))"
            )
            lines.append(f"            {dest} = tf.insert_slice({dest}, result, (0, {start}, 0, 0))")
    lines.extend((
        f'            z = tf.schedule((projected, xs, tf.empty({_activation(1280, "smem")})), '
        "op=T.ane.binary(kind=BinaryKind.ADD))",
        f"            return tf.schedule((z, tf.empty({activation})), op=T.ane.store())",
    ))
    return "\n".join(lines) + "\n"


def ffn(bits):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ffn.py"
        path.write_text(ffn_source(bits))
        return cli.load_authored_ir(str(path))


Palette6 = ffn(6)
Palette8 = ffn(8)
