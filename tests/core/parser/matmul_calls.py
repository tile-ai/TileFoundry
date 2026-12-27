"""Matmuls written with default layouts, with ``@``, and with ``tf.matmul``."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="default_layout", target=cpu.Target())
class DefaultLayout:
    @func
    def default_layout(a: Tensor[(2, 3), "f32"], b: Tensor[(3, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.matmul(a, b)


@module(entry="infix", target=cpu.Target())
class InfixMatmul:
    @func
    def infix(a: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]) -> Tensor[(2, 3), "bf16"]:
        return a @ b


@module(entry="spelled", target=cpu.Target())
class SpelledMatmul:
    @func
    def spelled(a: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]) -> Tensor[(2, 3), "bf16"]:
        return tf.matmul(a, b)

# RUN: roundtrip %s:DefaultLayout | filecheck %s --check-prefix=CHECK0
# CHECK0: tf.matmul(a, b)
# RUN: roundtrip %s:InfixMatmul | filecheck %s --check-prefix=CHECK1
# CHECK1: tf.matmul(a, b)
# RUN: roundtrip %s:SpelledMatmul | filecheck %s --check-prefix=CHECK2
# CHECK2: tf.matmul(a, b)
