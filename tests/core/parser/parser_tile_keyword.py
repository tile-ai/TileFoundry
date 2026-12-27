from tilefoundry import module
from tilefoundry.dsl import Tensor, func, tf
from tilefoundry.target import cpu


@module(entry="main", target=cpu.Target())
class Bad:
    @func
    def main(x: Tensor[(8,), "f32"]):
        for i in tf.tile(8, step=2):
            tf.relu(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: loop_header: tf.tile()/range() does not accept keyword args (positional-only at the IR level) at {{.*}}/parser_tile_keyword.py:[[# @LINE - 4]]:9
