"""A K-major matmul reducing over ``n`` rows read at run time, and its twin over eight."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_UNITS = (Topology("cta", 1), Topology("thread", 1))


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=_UNITS)
class RuntimeRows:
    @func
    def f(x: Tensor[(64, 64), "f16", "gmem"], y: Tensor[(64, 64), "f16", "gmem"], n: Tensor[(), "i64"]):
        return tf.matmul(x[0:n, :], y[0:n, :], a_layout="KM")


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=_UNITS)
class LiteralRows:
    @func
    def f(x: Tensor[(64, 64), "f16", "gmem"], y: Tensor[(64, 64), "f16", "gmem"], n: Tensor[(), "i64"]):
        return tf.matmul(x[0:8, :], y[0:8, :], a_layout="KM")
