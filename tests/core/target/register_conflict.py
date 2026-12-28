# RUN: not tilefoundry --registry %t.toml target add %s 2>&1 | filecheck %s
# CHECK: already owned by {{.*}}OwnedTarget; cannot register {{.*}}ClaimantTarget

from tilefoundry import target


@target.register
class OwnedTarget(target.Target):
    name = "tests.core.target.conflict"


@target.register
class ClaimantTarget(target.Target):
    name = "tests.core.target.conflict"
