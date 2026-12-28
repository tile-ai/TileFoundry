# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ValueError: Module 'Dupe': duplicate topology name(s) ['cta']

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132), Topology("cta", 8)))
class Dupe:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)
