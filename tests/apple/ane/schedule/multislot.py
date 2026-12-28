# RUN: tilefoundry schedule finalize %s:OneInOneOut %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: tilefoundry schedule finalize %s:TwoInOneOut %t.case1.py
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py
# RUN: image_sha256 %t.case1.py | filecheck %s --check-prefix=CASE1_IMAGE
# RUN: tilefoundry schedule finalize %s:ThreeInThreeOut %t.case2.py
# RUN: as_script %t.case2.py > %t.case2.printed.py
# RUN: diff %t.case2.py %t.case2.printed.py
# RUN: image_sha256 %t.case2.py | filecheck %s --check-prefix=CASE2_IMAGE
# RUN: tilefoundry schedule finalize %s:FourInOneOut %t.case3.py
# RUN: as_script %t.case3.py > %t.case3.printed.py
# RUN: diff %t.case3.py %t.case3.printed.py
# RUN: image_sha256 %t.case3.py | filecheck %s --check-prefix=CASE3_IMAGE
# RUN: tilefoundry schedule finalize %s:SevenBytes %t.case4.py
# RUN: as_script %t.case4.py > %t.case4.printed.py
# RUN: diff %t.case4.py %t.case4.printed.py
# RUN: image_sha256 %t.case4.py | filecheck %s --check-prefix=CASE4_IMAGE
# RUN: tilefoundry schedule finalize %s:MissingStore %t.case5.py
# RUN: as_script %t.case5.py > %t.case5.printed.py
# RUN: diff %t.case5.py %t.case5.printed.py
# RUN: not emit %t.case5.py 2>&1 | filecheck %s --check-prefix=CASE5_REFUSED
# RUN: tilefoundry schedule finalize %s:EightBytes %t.case6.py
# RUN: as_script %t.case6.py > %t.case6.printed.py
# RUN: diff %t.case6.py %t.case6.printed.py
# RUN: not emit %t.case6.py 2>&1 | filecheck %s --check-prefix=CASE6_REFUSED
# RUN: tilefoundry schedule finalize %s:NineBytes %t.case7.py
# RUN: as_script %t.case7.py > %t.case7.printed.py
# RUN: diff %t.case7.py %t.case7.printed.py
# RUN: not emit %t.case7.py 2>&1 | filecheck %s --check-prefix=CASE7_REFUSED

# CASE0_IMAGE: b50a5a069029821235c5a1cc659e5ceb5d1b529a818d4bf378b6e334832a4496
# CASE1_IMAGE: c67c36b2042fb053c2a3c1a8a26cfbe4b91e8fe3da83e7bf97109f02e668f28b
# CASE2_IMAGE: 8f3efbdef18c5056f82bca32e8ba6f460d895dff342e1452e07d8c94f6fcf69c
# CASE3_IMAGE: 7246416fbf9995390179639b21f0827fc68e262395b7e54689c055b15696d5fa
# CASE4_IMAGE: c50878683d2ef6f666529fb29b1052dd07bd181326516c0899b7e3fcd90d6985
# CASE5_REFUSED: each output must be written by T.ane.store
# CASE6_REFUSED: needs a NUL terminator in the 8-byte buffer reference
# CASE7_REFUSED: needs a NUL terminator in the 8-byte buffer reference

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
