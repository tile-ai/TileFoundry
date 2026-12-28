# RUN: tilefoundry --registry %t.toml target add %s | filecheck %s --check-prefix=ADD
# RUN: tilefoundry --registry %t.toml target list | filecheck %s --check-prefix=LIST
# RUN: tilefoundry --registry %t.toml target remove decorated_provider | filecheck %s --check-prefix=REMOVE
# RUN: tilefoundry --registry %t.toml target list | filecheck %s --check-prefix=GONE
# RUN: tilefoundry --registry %t.toml target add %s | filecheck %s --check-prefix=ADD
# ADD: VendorOne()
# LIST: identity: tests.cli.vendor_one   added
# LIST-NOT: _VendorBase
# REMOVE: identities: ['tests.cli.vendor_one']
# GONE-NOT: vendor_one

from dataclasses import dataclass

from tilefoundry import target


@dataclass(frozen=True)
class _VendorBase(target.Target):
    topology_levels = ('core',)


@target.register
@dataclass(frozen=True)
class VendorOne(_VendorBase):
    name = 'tests.cli.vendor_one'
