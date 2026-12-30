# RUN: roundtrip %s:Model
# RUN: tilefoundry analyze %s:Model --compute-cost --json > %t.json
# RUN: json_facts %t.json --key /target | filecheck %s --match-full-lines

# CHECK: nvidia.b200_sxm

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="model", target=cuda.Target("nvidia.b200_sxm"), topologies=(Topology("cta", 1),))
class Model:
    @func
    def model(source: Tensor[(8,), "f32"]):
        return tf.add(source, source)
