"""Static scheduled HIR for the two verified W320 position chains."""

from pathlib import Path
from tempfile import TemporaryDirectory

from tilefoundry import cli


def position_windows(count, *, edge=None):
    windows = []
    second_padding = ", padding=(0, 1)" if edge == "first" else ""
    key = edge or ("interior_two_groups" if count == 2 else "interior")
    for i, start in enumerate(reversed(range(0, count * 160, 160))):
        end = start + 160
        windows.append(f"""
            conv = tf.schedule((mid, w2[{start}:{end}, :, :, :], tf.empty(LocalOut), b2[{start}:{end}]), op=T.ane.conv(stride=(2, 2), nonlinear=gelu{second_padding}, window=({key!r}, 0, {i})))
            added = tf.schedule((conv, pos[:, {start}:{end}, :, :], tf.empty(LocalOut)), op=T.ane.binary(kind=BinaryKind.ADD, interleave=8, window=({key!r}, 0, {i})))
            stored = tf.schedule((added, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, stored, (0, {start}, 0, 0))
""")
    first_padding = {
        None: "", "first": ", padding=(0, 1), padding_right=0", "tail": ", padding_right=1",
    }[edge]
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
Middle = Tensor[mi, "f16", pitch(mi, 8), "smem"]
gelu = T.ane.Nonlinear.GELU

@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def main(x: Input, w1: ConstTensor[(1280, 128, 1, 3), "f16p6"],
             b1: ConstTensor[(1280,), "f16"], w2: ConstTensor[(1280, 1280, 1, 3), "f16p6"],
             b2: ConstTensor[(1280,), "f16"], pos: ConstTensor[shape, "f16"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            mid = tf.schedule((x, w1, tf.empty(Middle), b1), op=T.ane.conv(nonlinear=gelu, source_dma=True, window=({key!r}, 0, -1){first_padding}))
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


def packed_windows(widths, *, zero_tail=0):
    """Schedule the packed windows in reverse spatial and channel order."""
    input_shape = (1, 128 * len(widths), 1, 643)
    output_shape = (1, 1280, 1, sum(widths) + zero_tail)
    constants = []
    declarations = []
    schedule = ["out = tf.empty(Output)"]
    key = "packed_pair" if len(widths) == 2 else "packed_five_padding" if zero_tail else "packed_five"
    widths = tuple(widths)
    for i in reversed(range(len(widths))):
        width = widths[i]
        left = int(len(widths) == 5 and i == 0)
        right = int(len(widths) == 5 and i == len(widths) - 1)
        mid_width = width * 2 + 1 - left
        in_width = mid_width + 2 - left - right
        middle = (1, 1280, 1, mid_width)
        group = (1, 160, 1, width)
        placement = (key, i)
        padding = f", padding=(0, {left}), padding_right={right}" if left or right else ""
        second_padding = ", padding=(0, 1)" if left else ""
        constants.append(f"p{i}: ConstTensor[(1, 1280, 1, {width}), 'f16']")
        declarations.extend((
            f"L{i} = Tensor[{middle}, 'f16', pitch({middle}, 8), 'smem']",
            f"G{i} = Tensor[{group}, 'f16', pitch({group}, 8), 'smem']",
            f"W{i} = Tensor[{group}, 'f16', Layout({group}, (160 * OutputPitch, OutputPitch, OutputPitch, 1)), 'gmem']",
        ))
        schedule.extend((
            f"source = x[:, {i * 128}:{(i + 1) * 128}, :, :{in_width}]",
            f"mid = tf.schedule((source, w1, tf.empty(L{i}), b1), "
            f"op=T.ane.conv(source_dma=True, nonlinear=gelu, window={(*placement, -1)}{padding}))",
        ))
        padded = right and zero_tail
        if padded:
            tail = (1, 1280, 1, width)
            transpose = (1, width + zero_tail, 1, 1280)
            transposed = (1, width, 1, 1280)
            zero_transposed = (1, zero_tail, 1, 1280)
            expanded = (1, 1280, 1, width + zero_tail)
            constants.append(f"z: ConstTensor[(1, 1280, 1, {zero_tail}), 'f16']")
            for name, shape in (("Tail", tail), ("Transpose", transpose), ("RealRows", transposed),
                                ("ZeroRows", zero_transposed), ("Padded", expanded)):
                declarations.append(f"{name} = Tensor[{shape}, 'f16', pitch({shape}, 8), 'smem']")
            declarations.append(
                f"TailOutput = Tensor[{expanded}, 'f16', Layout({expanded}, "
                f"(1280 * OutputPitch, OutputPitch, OutputPitch, 1)), 'gmem']"
            )
            schedule.append("tail = tf.empty(Tail)")
        for group_id, start in enumerate(reversed(range(0, 1280, 160))):
            end = start + 160
            phase = (*placement, group_id)
            schedule.extend((
                f"conv = tf.schedule((mid, w2[{start}:{end}, :, :, :], tf.empty(G{i}), b2[{start}:{end}]), "
                f"op=T.ane.conv(stride=(2, 2), nonlinear=gelu, window={phase}{second_padding}))",
                f"added = tf.schedule((conv, p{i}[:, {start}:{end}, :, :], tf.empty(G{i})), "
                f"op=T.ane.binary(kind=BinaryKind.ADD, interleave=8, window={phase}))",
            ))
            if padded:
                schedule.append(f"tail = tf.insert_slice(tail, added, (0, {start}, 0, 0))")
            else:
                schedule.extend((
                    f"stored = tf.schedule((added, tf.empty(W{i})), op=T.ane.store())",
                    f"out = tf.insert_slice(out, stored, (0, {start}, 0, {sum(widths[:i])}))",
                ))
        if padded:
            schedule.extend((
                "transposed = tf.empty(Transpose)",
                "real = tf.schedule((tail, tf.empty(RealRows)), op=T.ane.bypass(perm=(2, 1, 0), padding_stage=0))",
                "transposed = tf.insert_slice(transposed, real, (0, 0, 0, 0))",
                "zero = tf.schedule((z, tf.empty(ZeroRows)), op=T.ane.bypass(perm=(2, 1, 0), padding_stage=1))",
                f"transposed = tf.insert_slice(transposed, zero, (0, {width}, 0, 0))",
                "padded = tf.schedule((transposed, tf.empty(Padded)), op=T.ane.bypass(perm=(2, 1, 0), padding_stage=2))",
                "stored = tf.schedule((padded, tf.empty(TailOutput)), op=T.ane.store())",
                f"out = tf.insert_slice(out, stored, (0, 0, 0, {sum(widths[:i])}))",
            ))
    source = f"""from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir.expr import BinaryKind
from tilefoundry.ir.types import Layout
from tilefoundry_apple import ane
from tests.apple.ane.fixtures.scheduled.sparse_stride2 import pitch

OutputShape = {output_shape}
OutputPitch = (OutputShape[-1] + 31) // 32 * 32
Input = Tensor[{input_shape}, "f16", pitch({input_shape}, 32, physical=True), "gmem"]
Output = Tensor[OutputShape, "f16", pitch(OutputShape, 32, physical=True), "gmem"]
{chr(10).join(declarations)}
gelu = T.ane.Nonlinear.GELU

@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def main(x: Input, w1: ConstTensor[(1280, 128, 1, 3), "f16p6"],
             b1: ConstTensor[(1280,), "f16"], w2: ConstTensor[(1280, 1280, 1, 3), "f16p6"],
             b2: ConstTensor[(1280,), "f16"], {", ".join(constants)}):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            {chr(10).join("            " + line if i else line for i, line in enumerate(schedule))}
            return out
"""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "packed.py"
        path.write_text(source)
        return cli.load_authored_ir(str(path))


Packed2 = packed_windows((320, 320))
Packed5 = packed_windows((320, 320, 320, 320, 220))
Packed5Padded = packed_windows((320, 320, 320, 320, 220), zero_tail=36)
