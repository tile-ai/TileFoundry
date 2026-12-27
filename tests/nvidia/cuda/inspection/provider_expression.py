# RUN: as_script %s | filecheck %s
# CHECK: from nobody import unknown
# CHECK: @module(entry="run", target=unknown !!!)

from tests.nvidia.cuda.inspection.Inputs.providers import UninterpretableTarget
from tilefoundry.dsl import *


@module(entry="run", target=UninterpretableTarget())
class Expression:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x
