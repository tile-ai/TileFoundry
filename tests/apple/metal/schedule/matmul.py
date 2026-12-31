# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR
# RUN: evaluate %s:Program %s:Reference

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.ldmatrix({{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}a
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.ldmatrix({{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}b
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.matmul({{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T0]],{{\s*}}[[T1]]
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.stmatrix({{\s*}}out,{{\s*}}[[T2]]
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

"""Two SIMD groups compute a @ b on fragments loaded from and stored to device memory."""
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import metal


@module(entry="matmul", target=metal.Target("apple.m2_pro.gpu"),
        topologies=(Topology("threadgroup", 1), Topology("thread", 64)))
class Program:
    @func
    def matmul(
        a: Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"],
        b: Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"],
    ):
        with Mesh(("thread",), layout=Layout(((2, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),))) as simd:
            fragment = ShardLayout(
                Layout((2, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))), (S(0), S(4), S(2), S(3), S(1)), simd
            )
            fa = tf.schedule((tf.empty(Tensor[(2, 8, 8), "f32", fragment, "rmem"]), a), op=T.metal.ldmatrix())
            fb = tf.schedule((tf.empty(Tensor[(2, 8, 8), "f32", fragment, "rmem"]), b), op=T.metal.ldmatrix())
            product = tf.schedule(
                (tf.empty(Tensor[(2, 8, 8), "f32", fragment, "rmem"]), fa, fb), op=T.metal.matmul(dtype=DType.f32)
            )
            return tf.schedule(
                (tf.empty(Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"]), product),
                op=T.metal.stmatrix(),
            )


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(2, 8, 8), "f32"], b: Tensor[(2, 8, 8), "f32"]):
        return tf.matmul(a, b)
