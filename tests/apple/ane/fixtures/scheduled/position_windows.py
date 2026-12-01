"""Static scheduled HIR for the two verified W320 position chains."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli


def position_windows(count, *, edge=None):
    windows = []
    for start in reversed(range(0, count * 160, 160)):
        end = start + 160
        windows.append(f"""
            conv = tf.schedule((mid, w2[{start}:{end}, :, :, :], tf.empty(LocalOut), b2[{start}:{end}]), op=second)
            added = tf.schedule((conv, pos[:, {start}:{end}, :, :], tf.empty(LocalOut)), op=add)
            stored = tf.schedule((added, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, stored, (0, {start}, 0, 0))
""")
    first_padding = {
        None: "", "first": ", padding=(0, 1), padding_right=0", "tail": ", padding_right=1",
    }[edge]
    second_padding = ", padding=(0, 1)" if edge == "first" else ""
    input_width, middle_width, width = {None: (643, 641, 320), "first": (641, 640, 320), "tail": (442, 441, 220)}[edge]
    source = f"""from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir.expr import BinaryKind
from tilefoundry_apple import ane
from tests.apple.ane.fixtures.scheduled.sparse_stride2 import pitch

shape = (1, {count * 160}, 1, {width})
group = (1, 160, 1, {width})
Output = Tensor[shape, "f16", pitch(shape, 32, physical=True), "gmem"]
LocalOut = Tensor[group, "f16", pitch(group, 8), "smem"]
WindowOut = Tensor[group, "f16", pitch(group, 32), "gmem"]
xi, mi = (1, 128, 1, {input_width}), (1, 1280, 1, {middle_width})
Input = Tensor[xi, "f16", pitch(xi, 32, physical=True), "gmem"]
LocalIn = Tensor[xi, "f16", pitch(xi, 8), "smem"]
Middle = Tensor[mi, "f16", pitch(mi, 8), "smem"]
gelu = T.ane.Nonlinear.GELU
second = T.ane.conv(stride=(2, 2), nonlinear=gelu{second_padding})
add = T.ane.binary(kind=BinaryKind.ADD)

@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def main(x: Input, w1: ConstTensor[(1280, 128, 1, 3), "f16p6"],
             b1: ConstTensor[(1280,), "f16"], w2: ConstTensor[(1280, 1280, 1, 3), "f16p6"],
             b2: ConstTensor[(1280,), "f16"], pos: ConstTensor[shape, "f16"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            staged = tf.schedule((x, tf.empty(LocalIn)), op=T.ane.load())
            mid = tf.schedule((staged, w1, tf.empty(Middle), b1), op=T.ane.conv(nonlinear=gelu{first_padding}))
            out = tf.empty(Output)
{"".join(windows)}
            return out
"""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "position.py"
        path.write_text(source)
        return cli.load_authored_ir(str(path))


Two = position_windows(2)
Eight = position_windows(8)
First = position_windows(8, edge="first")
Tail = position_windows(8, edge="tail")
