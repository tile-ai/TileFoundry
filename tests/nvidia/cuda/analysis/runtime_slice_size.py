# RUN: roundtrip %s:_RuntimeMatMul
# RUN: not tilefoundry analyze %s:_RuntimeMatMul --compute-cost 2>&1 | filecheck %s --check-prefix=RUNTIME
# RUN: not tilefoundry analyze %s:_RuntimeConv --compute-cost 2>&1 | filecheck %s --check-prefix=RUNTIME
# RUN: not tilefoundry analyze %s:_RuntimeRMSNorm --compute-cost 2>&1 | filecheck %s --check-prefix=RUNTIME
# RUN: not tilefoundry analyze %s:_RuntimeSoftMax --compute-cost 2>&1 | filecheck %s --check-prefix=RUNTIME
# RUN: not tilefoundry analyze %s:_RuntimeLayerNorm --compute-cost 2>&1 | filecheck %s --check-prefix=RUNTIME

# RUNTIME: numel: tensor extent {{.*}} is not concrete
# RUNTIME-NOT: syntax error

"""A matmul, a conv2d and three normalisations, each reducing a window of runtime size ``n``."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = "nvidia.h200_sxm"
_UNITS = (Topology("cta", 1), Topology("thread", 1))


@module(entry="f", target=cuda.Target(_H200), topologies=_UNITS)
class _RuntimeMatMul:
    @func
    def f(x: Tensor[(64, 64), "f16"], y: Tensor[(64, 64), "f16"], n: Tensor[(), "i64"]):
        return tf.matmul(x[:, 0:n], y[0:n, :])


@module(entry="f", target=cuda.Target(_H200), topologies=_UNITS)
class _RuntimeConv:
    @func
    def f(
        x: Tensor[(1, 8, 6, 6), "f32"],
        w: Tensor[(4, 8, 3, 3), "f32"],
        b: Tensor[(4,), "f32"],
        n: Tensor[(), "i64"],
    ):
        return tf.conv2d(
            x[:, 0:n, :, :], w[:, 0:n, :, :], b, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1
        )


@module(entry="f", target=cuda.Target(_H200), topologies=_UNITS)
class _RuntimeRMSNorm:
    @func
    def f(x: Tensor[(64, 64), "f32"], g: Tensor[(64,), "f32"], n: Tensor[(), "i64"]):
        return tf.rms_norm(x[:, 0:n], g[0:n])


@module(entry="f", target=cuda.Target(_H200), topologies=_UNITS)
class _RuntimeSoftMax:
    @func
    def f(x: Tensor[(64, 64), "f32"], n: Tensor[(), "i64"]):
        return tf.softmax(x[:, 0:n], axis=-1)


@module(entry="f", target=cuda.Target(_H200), topologies=_UNITS)
class _RuntimeLayerNorm:
    @func
    def f(x: Tensor[(64, 64), "f32"], w: Tensor[(64,), "f32"], b: Tensor[(64,), "f32"], n: Tensor[(), "i64"]):
        return tf.layer_norm(x[:, 0:n], w[0:n], b[0:n], axis=-1, eps=1e-5)
