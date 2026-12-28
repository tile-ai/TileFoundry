# RUN: not tilefoundry --registry %t.toml target add %s 2>&1 | filecheck %s
# CHECK: Target subclass

from tilefoundry import target

target.register("tests.core.target.argument")
