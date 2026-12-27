from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Bad:
    @func
    def main(x: Tensor[(8,), "f32"]):
        wrong = tf.add(x, tf.cast(x, "i32"))
        return wrong

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: Binary ADD: dtype mismatch (f32 vs i32); operands are never promoted, and a Python literal is f32 or i64 like any other. Write the dtype you want: tf.cast(<operand>, dtype='f32'). See `tilefoundry spec dsl binary`
# CHECK: at {{.*}}/verify_dtype_mismatch.py:[[# @LINE - 5]]:17 variable 'wrong'
