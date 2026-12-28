"""F32 matmul reference for E4M3 GEMM programs."""

from tilefoundry.dsl import Tensor, func, module, tf
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceSM89_E4M3_GEMM:
    @func
    def run(a: Tensor[(16, 128), "fp8e4m3"], b: Tensor[(128, 8), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class SignedInputs:
    @func
    def run(a: Tensor[(16, 128), "fp8e4m3"], b: Tensor[(128, 8), "fp8e4m3", ((128, 8), (1, 128))]):
        lhs = tf.cast(tf.cast(a, "f32") - 4.0, "fp8e4m3")
        rhs = tf.cast(tf.cast(b, "f32") - 4.0, "fp8e4m3")
        return lhs, tf.reshard(rhs, ((128, 8), (1, 128)))


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class SignedReference:
    inputs = SignedInputs
    matmul = ReferenceSM89_E4M3_GEMM

    @func
    def run(a: Tensor[(16, 128), "fp8e4m3"], b: Tensor[(128, 8), "fp8e4m3", ((128, 8), (1, 128))]):
        lhs, rhs = inputs(a, b)
        return matmul(lhs, rhs)
