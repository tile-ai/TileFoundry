# RUN: not tilefoundry --registry %t.toml target add %s 2>&1 | filecheck %s
# CHECK: name must be a non-empty string

from tilefoundry import target


@target.register
class EmptyTarget(target.Target):
    name = ""
