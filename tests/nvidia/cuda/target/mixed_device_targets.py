# RUN: roundtrip %s:MixedDeviceTargets
# RUN: not build %s:MixedDeviceTargets 2>&1 | filecheck %s
# CHECK: {{^}}ValueError: codegen: expected one device Target, found 2{{$}}

from tilefoundry import codegen, target
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


class FirstDeviceTarget(cuda.Target):
    name = "tests.core.target.first_device"


class SecondDeviceTarget(cuda.Target):
    name = "tests.core.target.second_device"


@target.bind(FirstDeviceTarget, codegen.LinkableFunction)
@target.bind(SecondDeviceTarget, codegen.LinkableFunction)
class UnexpectedCodegen(codegen.LinkableFunction):
    @classmethod
    def create(cls, *args):
        raise AssertionError("unequal device targets reached code generation")


FIRST = FirstDeviceTarget("nvidia.h200_sxm")
SECOND = SecondDeviceTarget("nvidia.h200_sxm")


@module(entry="host", target=FIRST)
class MixedDeviceTargets:
    @prim_func(target=FIRST)
    def first():
        pass

    @prim_func(target=SECOND)
    def second():
        pass

    @prim_func(target=cpu.Target())
    def host():
        pass
