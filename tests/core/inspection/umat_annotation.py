# RUN: roundtrip %s | filecheck %s
# CHECK: Tensor[(), "i64", "umat"]

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Umat:
    @func
    def run(source: Tensor[(), "i64", "umat"]):
        return source
