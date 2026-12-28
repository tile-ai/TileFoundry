# RUN: not tilefoundry --registry %t.toml target add %s 2>&1 | filecheck %s
# CHECK: declare a class-level non-empty name instead of inheriting one

from tilefoundry import target
from tilefoundry_nvidia import cuda


@target.register
class InheritedTarget(cuda.Target):
    pass
