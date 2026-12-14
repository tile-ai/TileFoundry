"""Evaluate whole AMX programs against results computed with torch."""

import torch

from tilefoundry.dsl import *
from tilefoundry.interfaces import evaluator
from tilefoundry_apple import amx
from tilefoundry_apple.amx.ir import tir

ROW = Layout((1, 16), (16, 1))
REG = Layout((1, 16), (0, 1))


def test_load_multiply_accumulate_store():
    @module(entry="axpy", target=amx.Target(), topologies=(Topology("thread", 12),))
    class Program:
        @func
        def axpy(
            mem_x: Tensor[(1, 16), "f32", ROW, "gmem"],
            mem_y: Tensor[(1, 16), "f32", ROW, "gmem"],
            mem_z: Tensor[(1, 16), "f32", ROW, "gmem"],
            x: Tensor[(1, 16), "f32", REG, "rmem"],
            y: Tensor[(1, 16), "f32", REG, "rmem"],
            z: Tensor[(1, 16), "f32", REG, "rmem"],
            out: Tensor[(1, 16), "f32", ROW, "gmem"],
        ):
            with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
                xr = tf.schedule((mem_x, x), op=T.amx.ldx_v2(dtype=DType.f32))
                yr = tf.schedule((mem_y, y), op=T.amx.ldy_v2(dtype=DType.f32))
                zr = tf.schedule((mem_z, z), op=T.amx.ldz(dtype=DType.f32))
                acc = tf.schedule((zr, yr, xr), op=T.amx.fma32(mode=tir.ProductMode.VECTOR))
                return tf.schedule((acc, out), op=T.amx.stz(dtype=DType.f32))

    a = torch.arange(16, dtype=torch.float32).reshape(1, 16)
    b = torch.full((1, 16), 2.0)
    c = torch.full((1, 16), 100.0)
    scratch = [torch.zeros(1, 16) for _ in range(4)]
    assert torch.equal(evaluator.evaluate(Program, a, b, c, *scratch), c + a * b)


def test_interleaved_load_and_store_round_trip():
    @module(entry="roundtrip", target=amx.Target(), topologies=(Topology("thread", 12),))
    class Program:
        @func
        def roundtrip(
            memory: Tensor[(1, 16), "f32", ROW, "gmem"],
            z: Tensor[(1, 16), "f32", Layout((1, (8, 2)), (0, (1, 16))), "rmem"],
            out: Tensor[(1, 16), "f32", ROW, "gmem"],
        ):
            with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
                loaded = tf.schedule((memory, z), op=T.amx.ldzi(dtype=DType.f32))
                return loaded, tf.schedule((loaded, out), op=T.amx.stzi(dtype=DType.f32))

    ramp = torch.arange(16, dtype=torch.float32).reshape(1, 16)
    loaded, stored = evaluator.evaluate(Program, ramp.clone(), torch.full((1, 16), -1.0), torch.full((1, 16), -2.0))
    assert torch.equal(loaded, ramp) and torch.equal(stored, ramp)


def test_extract_narrows_f32_to_f16():
    @module(entry="narrow", target=amx.Target(), topologies=(Topology("thread", 12),))
    class Program:
        @func
        def narrow(
            z: Tensor[(1, 32), "f32", Layout((1, (16, 2)), (0, (1, 16))), "rmem"],
            x: Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"],
        ):
            with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
                return tf.schedule((z, x), op=T.amx.extrx_v2(mode=tir.ExtractMode.FLOAT, src_dtype=DType.f32, dst_dtype=DType.f16))

    values = (torch.arange(32, dtype=torch.float32).reshape(1, 32) - 16) * 0.37
    assert torch.equal(evaluator.evaluate(Program, values.clone(), torch.zeros(1, 32, dtype=torch.float16)), values.to(torch.float16))


def test_matrix_product_accumulates_f16_into_f32():
    @module(entry="widen", target=amx.Target(), topologies=(Topology("thread", 12),))
    class Program:
        @func
        def widen(
            acc: Tensor[(32, 32), "f32", Layout((32, (16, 2)), (32, (1, 16))), "rmem"],
            lhs: Tensor[(32, 1), "f16", ((32, 1), (1, 0)), "rmem"],
            rhs: Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"],
        ):
            with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
                return tf.schedule((acc, lhs, rhs), op=T.amx.fma16(mode=tir.ProductMode.MATRIX, acc_dtype=DType.f32))

    acc = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    lhs = (torch.arange(32, dtype=torch.float32).reshape(32, 1) - 7).to(torch.float16)
    rhs = (torch.arange(32, dtype=torch.float32).reshape(1, 32) + 3).to(torch.float16)
    assert torch.equal(evaluator.evaluate(Program, acc.clone(), lhs, rhs), acc + lhs.float() @ rhs.float())
