# RUN: roundtrip %s:WideGrid
# RUN: tilefoundry analyze %s:WideGrid --memory
# RUN: tilefoundry analyze %s:External --memory
# RUN: tilefoundry analyze %s:Symbolic --memory --dim ctas=310000
# RUN: not tilefoundry analyze %s:ZeroCtas --memory 2>&1 | filecheck %s --check-prefix=ZERO
# RUN: not tilefoundry analyze %s:TooManyThreads --memory 2>&1 | filecheck %s --check-prefix=THREADS
# ZERO: must be positive
# THREADS: tilefoundry: error: program topology 'thread' with extent 1025 is invalid: cuda.Target: topology 'thread' extent 1025 must satisfy 1 <= extent <= 1024{{$}}

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

GPU = cuda.Target("nvidia.h200_sxm")


class ExternalCudaTarget(cuda.Target):
    name = "tests.core.target.external_cuda"


@module(entry="run", target=GPU, topologies=(Topology("cta", 310_000), Topology("thread", 1024)))
class WideGrid:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x


@module(entry="run", target=ExternalCudaTarget("nvidia.h200_sxm"), topologies=(Topology("thread", 1024),))
class External:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x


@module(entry="run", target=GPU, topologies=(Topology("cta", DimVar("ctas", 1, 310_000)),))
class Symbolic:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x


@module(entry="run", target=GPU, topologies=(Topology("cta", 0),))
class ZeroCtas:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x


@module(entry="run", target=GPU, topologies=(Topology("thread", 1025),))
class TooManyThreads:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x
