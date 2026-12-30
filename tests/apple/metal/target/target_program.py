# RUN: tilefoundry target show apple.m2_pro.gpu | filecheck %s --check-prefix=SHOW
# RUN: roundtrip %s:Default | filecheck %s --check-prefix=PRINTED
# RUN: roundtrip %s:Default
# RUN: not as_script %s:Unknown 2>&1 | filecheck %s --check-prefix=UNKNOWN

# SHOW: architecture: apple.gpu8
# SHOW: device: apple.m2_pro.gpu
# PRINTED: target=metal.Target("apple.m2_pro.gpu")
# UNKNOWN: apple.m9.gpu

from tilefoundry.dsl import *
from tilefoundry_apple import metal


@module(entry="run", target=metal.Target())
class Default:
    @func
    def run(x: Tensor[(32,), "f32"]):
        return x + x


@module(entry="run", target=metal.Target("apple.m9.gpu"))
class Unknown:
    @func
    def run(x: Tensor[(32,), "f32"]):
        return x + x
