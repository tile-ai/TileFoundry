# RUN: roundtrip %s:Axpy
# RUN: evaluate %s:Axpy %s:AxpyReference
# RUN: evaluate %s:Interleaved %s:InterleavedReference
# RUN: evaluate %s:Narrow %s:NarrowReference
# RUN: evaluate %s:Widen %s:WidenReference

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import amx
from tilefoundry_apple.amx.ir import tir

ROW = Layout((1, 16), (16, 1))
REG = Layout((1, 16), (0, 1))


@module(entry="axpy", target=amx.Target(), topologies=(Topology("thread", 12),))
class Axpy:
    @func
    def axpy(
        mem_x: Tensor[(1, 16), "f32", ROW, "gmem"],
        mem_y: Tensor[(1, 16), "f32", ROW, "gmem"],
        mem_z: Tensor[(1, 16), "f32", ROW, "gmem"],
    ):
        with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
            x = tf.zeros(Tensor[(1, 16), "f32", REG, "rmem"])
            y = tf.zeros(Tensor[(1, 16), "f32", REG, "rmem"])
            z = tf.zeros(Tensor[(1, 16), "f32", REG, "rmem"])
            out = tf.zeros(Tensor[(1, 16), "f32", ROW, "gmem"])
            xr = tf.schedule((mem_x, x), op=T.amx.ldx_v2(dtype=DType.f32))
            yr = tf.schedule((mem_y, y), op=T.amx.ldy_v2(dtype=DType.f32))
            zr = tf.schedule((mem_z, z), op=T.amx.ldz(dtype=DType.f32))
            acc = tf.schedule((zr, yr, xr), op=T.amx.fma32(mode=tir.ProductMode.VECTOR))
            return tf.schedule((acc, out), op=T.amx.stz(dtype=DType.f32))


@module(entry="roundtrip", target=amx.Target(), topologies=(Topology("thread", 12),))
class Interleaved:
    @func
    def roundtrip(
        memory: Tensor[(1, 16), "f32", ROW, "gmem"],
    ):
        with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
            z = tf.zeros(Tensor[(1, 16), "f32", Layout((1, (8, 2)), (0, (1, 16))), "rmem"])
            out = tf.zeros(Tensor[(1, 16), "f32", ROW, "gmem"])
            loaded = tf.schedule((memory, z), op=T.amx.ldzi(dtype=DType.f32))
            return loaded, tf.schedule((loaded, out), op=T.amx.stzi(dtype=DType.f32))


@module(entry="narrow", target=amx.Target(), topologies=(Topology("thread", 12),))
class Narrow:
    @func
    def narrow(
        z: Tensor[(1, 32), "f32", Layout((1, (16, 2)), (0, (1, 16))), "rmem"],
    ):
        with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
            x = tf.zeros(Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"])
            scaled = tf.reshard(z * 0.37, Layout((1, (16, 2)), (0, (1, 16))), "rmem")
            return tf.schedule((scaled, x), op=T.amx.extrx_v2(mode=tir.ExtractMode.FLOAT, src_dtype=DType.f32, dst_dtype=DType.f16))


@module(entry="widen", target=amx.Target(), topologies=(Topology("thread", 12),))
class Widen:
    @func
    def widen(
        acc: Tensor[(32, 32), "f32", Layout((32, (16, 2)), (32, (1, 16))), "rmem"],
        lhs: Tensor[(32, 1), "f16", ((32, 1), (1, 0)), "rmem"],
        rhs: Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"],
    ):
        with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
            accumulator = tf.reshard(acc + 0.0, Layout((32, (16, 2)), (32, (1, 16))), "rmem")
            left = tf.reshard(lhs + tf.cast(0.0, "f16"), Layout((32, 1), (1, 0)), "rmem")
            return tf.schedule((accumulator, left, rhs), op=T.amx.fma16(mode=tir.ProductMode.MATRIX, acc_dtype=DType.f32))


@module(entry="run", target=cpu.Target())
class AxpyReference:
    @func
    def run(
        a: Tensor[(1, 16), "f32"], b: Tensor[(1, 16), "f32"], c: Tensor[(1, 16), "f32"],
    ):
        return c + a * b


@module(entry="run", target=cpu.Target())
class InterleavedReference:
    @func
    def run(memory: Tensor[(1, 16), "f32"]):
        return memory, memory


@module(entry="run", target=cpu.Target())
class NarrowReference:
    @func
    def run(z: Tensor[(1, 32), "f32"]):
        return tf.cast(z * 0.37, "f16")


@module(entry="run", target=cpu.Target())
class WidenReference:
    @func
    def run(acc: Tensor[(32, 32), "f32"], lhs: Tensor[(32, 1), "f16"], rhs: Tensor[(1, 32), "f16"]):
        return acc + tf.matmul(tf.cast(lhs, "f32"), tf.cast(rhs, "f32"))
