# RUN: tilefoundry analyze %s:TestTransposeWritesCompactResult0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestTransposeWritesCompactResult1 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestFactorizedSplitReordersSubaxes0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestTransposeDerivesFreshStrides0 | filecheck %s --check-prefix=LAYOUT3

# LAYOUT0: result =
# LAYOUT0: # {{Tensor\[\(8, 16\), "[^"\n]+"\]}}{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # {{Tensor\[\(8, 16\), "[^"\n]+"\]}}{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(2048, 4096), "{{[^"\n]+}}", ShardLayout( layout=Layout((2048, 128, 32), (4096, 32, 1)), attrs=(B(), S(1), B(), B()), mesh={{.*}})]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[(8, 16), "{{[^"\n]+}}", ShardLayout( layout=Layout((8, 16), (16, 1)), attrs=(S(1), B(), B(), B()), mesh={{.*}})]{{$}}
# LAYOUT3-NEXT: return result

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class TestTransposeWritesCompactResult0:

    @func
    def run(x0: Tensor[(16, 8), 'bf16']):
        result = tf.transpose(x0, perm=(1, 0))
        return result


@module(entry='run', target=cpu.Target())
class TestTransposeWritesCompactResult1:

    @func
    def run(x0: Tensor[(16, 8), 'bf16']):
        result = tf.transpose(x0, perm=(1, 0))
        return result


@module(entry='run', target=cpu.Target())
class TestFactorizedSplitReordersSubaxes0:
    gpu = Mesh((Topology('gpu', 32768),), layout=Layout((1, 128, 8, 32), (32768, 256, 32, 1)), names=('cluster', 'cta', 'warp', 'lane'))

    @func
    def run(x0: Tensor[(4096, 2048), 'bf16', (128 @ gpu.cta, 32, 2048)]):
        result = tf.transpose(x0, perm=(1, 0))
        return result


@module(entry='run', target=cpu.Target())
class TestTransposeDerivesFreshStrides0:
    gpu = Mesh((Topology('gpu', 32768),), layout=Layout((1, 128, 8, 32), (32768, 256, 32, 1)), names=('cluster', 'cta', 'warp', 'lane'))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', ShardLayout(layout=Layout((16, 8), (8, 1)), attrs=(S(0), B(), B(), B()), mesh=gpu)]):
        result = tf.transpose(x0, perm=(1, 0))
        return result
