# RUN: roundtrip %s:TwoDimVarReshape
# RUN: evaluate %s:TwoDimVarReshape %s:Reference --dim T=8 --dim C=16

# RUN: tilefoundry analyze %s:TwoDimVarReshape.squeeze %t.analysis1.json --compute-cost --memory --roofline --performance --json --dim T=128 --dim C=128
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 65536

from tilefoundry import func, module
from tilefoundry.dsl import DimVar, Tensor, Topology, tf
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

T = DimVar("T", 1, 4096)
C = DimVar("C", 1, 4096)

@module(entry="squeeze", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class TwoDimVarReshape:
    @func
    def squeeze(x: Tensor[(1, T, 1, C), "f32"]) -> Tensor[(T, C), "f32"]:
        return tf.reshape(x, (T, C))



@module(entry="reshape", target=cpu.Target())
class Reference:
    @func
    def reshape(x: Tensor[(1, T, 1, C), "f32"]):
        return x[0, :, 0, :]
