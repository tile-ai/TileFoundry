# RUN: roundtrip %s:Gmem --prepare lower > %t.gmem.py
# RUN: roundtrip %t.gmem.py
# RUN: filecheck %s --input-file %t.gmem.py --check-prefix=SINGLE --match-full-lines
# RUN: roundtrip %s:Smem --prepare lower > %t.smem.py
# RUN: roundtrip %t.smem.py
# RUN: filecheck %s --input-file %t.smem.py --check-prefix=SINGLE --match-full-lines
# RUN: roundtrip %s:GmemChain --prepare lower > %t.gmem-chain.py
# RUN: roundtrip %t.gmem-chain.py
# RUN: filecheck %s --input-file %t.gmem-chain.py --check-prefix=CHAIN --match-full-lines
# RUN: roundtrip %s:SmemChain --prepare lower > %t.smem-chain.py
# RUN: roundtrip %t.smem-chain.py
# RUN: filecheck %s --input-file %t.smem-chain.py --check-prefix=CHAIN --match-full-lines

# SINGLE-NOT: {{.*}}T.copy({{.*}}
# SINGLE: {{ *}}def run({{.*}}):
# SINGLE-NEXT: {{ *}}pass
# SINGLE: {{ *}}def root(x: {{.*}}, out: {{.*}}):
# SINGLE-NEXT: {{ *}}child(x, out)
# SINGLE-NOT: {{.*}}child({{.*}}
# SINGLE-NOT: {{.*}}T.copy({{.*}}

# CHAIN-NOT: {{.*}}T.copy({{.*}}
# CHAIN: {{ *}}def run({{.*}}):
# CHAIN-NEXT: {{ *}}pass
# CHAIN: {{ *}}def root(x: {{.*}}, out: {{.*}}):
# CHAIN-NEXT: {{ *}}child(x, x)
# CHAIN-NEXT: {{ *}}child(x, out)
# CHAIN-NOT: {{.*}}child({{.*}}
# CHAIN-NOT: {{.*}}T.copy({{.*}}

"""Read-only retained calls pass their original storage through one or two child slots."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


def _program(storage, chain):
    @module(entry="run")
    class View:
        @func
        def run(x: Tensor[(32,), "f32", (32,), storage]):
            return x

    if chain:
        @module(entry="root", target=cuda.Target("nvidia.h200_sxm"),
                topologies=(Topology("cta", 1), Topology("thread", 32)))
        class ViewCaller:
            child = View

            @func
            def root(x: Tensor[(32,), "f32", (32,), storage]):
                return child(child(x))
    else:
        @module(entry="root", target=cuda.Target("nvidia.h200_sxm"),
                topologies=(Topology("cta", 1), Topology("thread", 32)))
        class ViewCaller:
            child = View

            @func
            def root(x: Tensor[(32,), "f32", (32,), storage]):
                return child(x)
    return ViewCaller


Gmem = _program("gmem", False)
Smem = _program("smem", False)
GmemChain = _program("gmem", True)
SmemChain = _program("smem", True)
