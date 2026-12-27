from tilefoundry import module
from tilefoundry.dsl import Tensor, func, tf
from tilefoundry.target import cpu


@module(entry="main", target=cpu.Target())
class Bad:
    @func
    def main(x: Tensor[(8,), "f32"]):
        for i in tf.tile(8):
            tf.relu(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: loop_header: tf.tile(extent) is not supported; use range(extent) at {{.*}}/parser_tile_single.py:[[# @LINE - 4]]:9
