# RUN: analyze %s:ChildMatmul.run --cli-source %s:ChildMatmul.run | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:ChildMatmulDirect.direct --cli-source %s:ChildMatmulDirect.direct | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:ChildMatmulRoot.gemm --cli-source %s:ChildMatmulRoot.gemm | filecheck %s --check-prefix=CASE2
# RUN: analyze %s:ChildMatmulRoot.gemm_on_chip --cli-source %s:ChildMatmulRoot.gemm_on_chip | filecheck %s --check-prefix=CASE3
# RUN: analyze %s:ChildMatmulRoot.gemm_staged --dim k_len=64 --cli-source %s:ChildMatmulRoot.gemm_staged | filecheck %s --check-prefix=CASE4
# RUN: analyze %s:ChildMatmulStaged.staged --dim k_len=64 --cli-source %s:ChildMatmulStaged.staged | filecheck %s --check-prefix=CASE5

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 20480,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 16384,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 3072,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 12288,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 16384,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "smem",
# CASE1-NEXT: "peak_bytes": 3072,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "functions": [
# CASE2: {
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 20480,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 16384,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "smem",
# CASE2-NEXT: "peak_bytes": 3072,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: },
# CASE2: ],

# CASE3: "allocation_over_bound": [],
# CASE3: "functions": [
# CASE3: {
# CASE3: "function_records": {
# CASE3: "memory": {
# CASE3: "peaks": [
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "gmem",
# CASE3-NEXT: "peak_bytes": 12288,
# CASE3: },
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "rmem",
# CASE3-NEXT: "peak_bytes": 16384,
# CASE3: },
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "smem",
# CASE3-NEXT: "peak_bytes": 3072,
# CASE3: }
# CASE3-NOT: "memory_level":
# CASE3: ],
# CASE3: },
# CASE3: },
# CASE3: },
# CASE3: ],

# CASE4: "allocation_over_bound": [],
# CASE4: "functions": [
# CASE4: {
# CASE4: "function_records": {
# CASE4: "memory": {
# CASE4: "peaks": [
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "gmem",
# CASE4-NEXT: "peak_bytes": 20480,
# CASE4: },
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "rmem",
# CASE4-NEXT: "peak_bytes": 16384,
# CASE4: },
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "smem",
# CASE4-NEXT: "peak_bytes": 3072,
# CASE4: }
# CASE4-NOT: "memory_level":
# CASE4: ],
# CASE4: },
# CASE4: },
# CASE4: },
# CASE4: ],

# CASE5: "allocation_over_bound": [],
# CASE5: "functions": [
# CASE5: {
# CASE5: "function_records": {
# CASE5: "memory": {
# CASE5: "peaks": [
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "gmem",
# CASE5-NEXT: "peak_bytes": 20480,
# CASE5: },
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "rmem",
# CASE5-NEXT: "peak_bytes": 16384,
# CASE5: },
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "smem",
# CASE5-NEXT: "peak_bytes": 3072,
# CASE5: }
# CASE5-NOT: "memory_level":
# CASE5: ],
# CASE5: },
# CASE5: },
# CASE5: }
# CASE5: ],

"""Child Modules sharing the CUDA target of their root.

Each child carries an on-chip matmul result around its K loop. The carried
value is where a CUDA MMA writes its result: an f32 register tile. ``ChildMatmulDirect`` hands
that tile straight back, so the root's own call is typed by the same rule;
``ChildMatmulStaged`` keeps the loop in a specialization variant.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 64
N = 32
K = 64
BK = 16
K_LEN = DimVar("k_len", BK, K)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class ChildMatmul:
    @func
    def run(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]) -> Tensor[(M, N), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("g",)) as _cta:
            lhs = tf.reshard(a[:, 0:BK], (M, BK), "smem")
            rhs = tf.reshard(b[0:BK, :], (BK, N), "smem")
            acc = tf.matmul(lhs, rhs, out_dtype="f32")
            for k in tf.tile(BK, K, BK):
                lhs = tf.reshard(a[:, k], (M, BK), "smem")
                rhs = tf.reshard(b[k, :], (BK, N), "smem")
                acc = acc + tf.matmul(lhs, rhs, out_dtype="f32")
            return tf.reshard(acc, (M, N), "gmem")


@module(entry="direct", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class ChildMatmulDirect:
    @func
    def direct(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("g",)) as _cta:
            lhs = tf.reshard(a[:, 0:BK], (M, BK), "smem")
            rhs = tf.reshard(b[0:BK, :], (BK, N), "smem")
            acc = tf.matmul(lhs, rhs, out_dtype="f32")
            for k in tf.tile(BK, K, BK):
                lhs = tf.reshard(a[:, k], (M, BK), "smem")
                rhs = tf.reshard(b[k, :], (BK, N), "smem")
                acc = acc + tf.matmul(lhs, rhs, out_dtype="f32")
            return acc


@module(entry="staged", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class ChildMatmulStaged:
    @func
    def staged(
        a: Tensor[(M, K_LEN), "bf16"], b: Tensor[(K_LEN, N), "bf16"]
    ) -> Tensor[(M, N), "f32"]:
        pass

    @staged.specialize(pattern.Range("k_len", BK, K))
    def staged_any_length(
        a: Tensor[(M, K_LEN), "bf16"], b: Tensor[(K_LEN, N), "bf16"]
    ) -> Tensor[(M, N), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("g",)) as _cta:
            lhs = tf.reshard(a[:, 0:BK], (M, BK), "smem")
            rhs = tf.reshard(b[0:BK, :], (BK, N), "smem")
            acc = tf.matmul(lhs, rhs, out_dtype="f32")
            for k in tf.tile(BK, K_LEN, BK):
                lhs = tf.reshard(a[:, k], (M, BK), "smem")
                rhs = tf.reshard(b[k, :], (BK, N), "smem")
                acc = acc + tf.matmul(lhs, rhs, out_dtype="f32")
            return tf.reshard(acc, (M, N), "gmem")


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class ChildMatmulRoot:
    child = ChildMatmul
    direct = ChildMatmulDirect
    staged = ChildMatmulStaged

    @func
    def gemm(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]) -> Tensor[(M, N), "f32"]:
        return child(a, b)

    @func
    def gemm_on_chip(a: Tensor[(M, K), "bf16"], b: Tensor[(K, N), "bf16"]):
        return direct(a, b)

    @func
    def gemm_staged(
        a: Tensor[(M, K_LEN), "bf16"], b: Tensor[(K_LEN, N), "bf16"]
    ) -> Tensor[(M, N), "f32"]:
        return staged(a, b)
