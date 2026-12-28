# RUN: roundtrip %s:ChildMatmulRoot | filecheck %s --check-prefix=CUDA
# RUN: roundtrip %s:ChildMatmulCpuRoot | filecheck %s --check-prefix=CPU

# CPU: @module(entry="direct", topologies=(Topology("cta", 1),))
# CPU-NEXT: class ChildMatmulDirect:
# CPU: ) -> Tensor[(64, 32), "f32", "umat"]:
# CPU: class ChildMatmulCpuRoot:
# CPU: def gemm_on_chip(
# CPU: ) -> Tensor[(64, 32), "f32", "smem"]:
# CPU-NEXT: v0 = direct(a, b)

# CUDA: @module(entry="direct", topologies=(Topology("cta", 1),))
# CUDA-NEXT: class ChildMatmulDirect:
# CUDA: ) -> Tensor[(64, 32), "f32", "umat"]:
# CUDA: class ChildMatmulRoot:
# CUDA: def gemm_on_chip(
# CUDA: ) -> Tensor[(64, 32), "f32", "rmem"]:
# CUDA-NEXT: v0 = direct(a, b)

"""A CPU root that holds the same target-less children as the CUDA root.

Both roots come from one execution of this file, so a test can compare what
each root does to the very child objects they share.
"""

from __future__ import annotations

from tests.nvidia.cuda.Inputs.logical.child_matmul_inherited_target import (
    K_LEN,
    ChildMatmul,
    ChildMatmulDirect,
    ChildMatmulStaged,
    K,
    M,
    N,
)
from tests.nvidia.cuda.Inputs.logical.child_matmul_inherited_target import (
    ChildMatmulRoot as ChildMatmulRoot,
)
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="gemm", target=cpu.Target(), topologies=(Topology("cta", 1),))
class ChildMatmulCpuRoot:
    child = ChildMatmul
    direct = ChildMatmulDirect
    staged = ChildMatmulStaged

    @func
    def gemm(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]):
        return child(a, b)

    @func
    def gemm_on_chip(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]):
        return direct(a, b)

    @func
    def gemm_staged(a: Tensor[(M, K_LEN), "bf16"], b: Tensor[(K_LEN, N), "bf16"]):
        return staged(a, b)
