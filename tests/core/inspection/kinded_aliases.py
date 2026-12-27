# RUN: roundtrip %s:Multiply | filecheck %s --check-prefix=MUL
# RUN: roundtrip %s:Minimum | filecheck %s --check-prefix=MIN
# MUL: tf.mul(source, source)
# MIN: tf.min(source, source)

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Multiply:
    @func
    def run(source: Tensor[(), "f32"]):
        return tf.mul(source, source)


@module(entry="run", target=cpu.Target())
class Minimum:
    @func
    def run(source: Tensor[(), "f32"]):
        return tf.min(source, source)
