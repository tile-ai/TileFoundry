# RUN: roundtrip %s:Named | filecheck %s --check-prefix=NAMED
# RUN: roundtrip %s:Generated | filecheck %s --check-prefix=GENERATED
# RUN: roundtrip %s:Reserved | filecheck %s --check-prefix=RESERVED

# NAMED: result = tf.add(source, source)
# GENERATED: [[VALUE:v[0-9]+]] = tf.add(source, source)
# RESERVED: [[INNER:v[0-9]+_2]] = tf.add(source, source)
# RESERVED-NEXT: v0 = tf.add([[INNER]], source)

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Named:
    @func
    def run(source: Tensor[(), "f32"]):
        result = tf.add(source, source)
        return result


@module(entry="run", target=cpu.Target())
class Generated:
    @func
    def run(source: Tensor[(), "f32"]):
        return tf.add(source, source)


@module(entry="run", target=cpu.Target())
class Reserved:
    @func
    def run(source: Tensor[(), "f32"]):
        v0 = tf.add(tf.add(source, source), source)
        return v0
