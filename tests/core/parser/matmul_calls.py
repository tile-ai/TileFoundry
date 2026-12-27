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
# CHECK0: @module(entry="default_layout", target=cpu.Target())
# CHECK0: class DefaultLayout:
# CHECK0: @func
# CHECK0: def default_layout(
# CHECK0: a: Tensor[(2, 3), "f32"],
# CHECK0: b: Tensor[(3, 4), "f32"]
# CHECK0: ) -> Tensor[(2, 4), "f32"]:
# CHECK0: v0 = tf.matmul(a, b)
# CHECK0: return v0
# RUN: roundtrip %s:InfixMatmul | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="infix", target=cpu.Target())
# CHECK1: class InfixMatmul:
# CHECK1: @func
# CHECK1: def infix(
# CHECK1: a: Tensor[(2, 4), "bf16"],
# CHECK1: b: Tensor[(4, 3), "bf16"]
# CHECK1: ) -> Tensor[(2, 3), "bf16"]:
# CHECK1: v0 = tf.matmul(a, b)
# CHECK1: return v0
# RUN: roundtrip %s:SpelledMatmul | filecheck %s --check-prefix=CHECK2
# CHECK2: @module(entry="spelled", target=cpu.Target())
# CHECK2: class SpelledMatmul:
# CHECK2: @func
# CHECK2: def spelled(
# CHECK2: a: Tensor[(2, 4), "bf16"],
# CHECK2: b: Tensor[(4, 3), "bf16"]
# CHECK2: ) -> Tensor[(2, 3), "bf16"]:
# CHECK2: v0 = tf.matmul(a, b)
# CHECK2: return v0
