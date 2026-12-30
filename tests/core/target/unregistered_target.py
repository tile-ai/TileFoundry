# RUN: roundtrip %s:Executable
# RUN: tilefoundry analyze %s:Executable | filecheck %s

# CHECK: [[RESULT:v[0-9]+]] = tf.add(x, x)  # Tensor[(8,), "f32"]{{$}}
# CHECK-NEXT: return [[RESULT]]

"""A Module declared on an instance of a Target class that was never registered."""

from __future__ import annotations

from tilefoundry import target as tilefoundry_target
from tilefoundry.dsl import *


class UnregisteredTarget(tilefoundry_target.Target):
    name = "tests.core.target.unregistered"


target = UnregisteredTarget()


@module(target=target)
class Decorated:
    def forward(self):
        return None


@module(entry="double", target=target)
class Executable:
    @func
    def double(x: Tensor[(8,), "f32"]):
        return x + x
