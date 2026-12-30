# RUN: roundtrip %s:Missing
# RUN: not tilefoundry analyze %s:Missing --roofline 2>&1 | filecheck %s --check-prefix=MISSING
# MISSING: tilefoundry: error: _Injected (test.injected): no analyzer for 'roofline'

# RUN: not tilefoundry analyze %s:ProviderError --compute-cost 2>&1 | filecheck %s --check-prefix=PROVIDER
# PROVIDER: tilefoundry: error: provider analysis failure

# RUN: not tilefoundry analyze %s:Cycle --compute-cost 2>&1 | filecheck %s --check-prefix=CYCLE
# RUN: not tilefoundry analyze %s:Lost --compute-cost 2>&1 | filecheck %s --check-prefix=LOST
# RUN: not tilefoundry analyze %s:Undeclared --compute-cost 2>&1 | filecheck %s --check-prefix=UNDECLARED
# RUN: not tilefoundry analyze %s:NoFacts --compute-cost 2>&1 | filecheck %s --check-prefix=FACTS
# CYCLE: compute-cost -> memory -> compute-cost
# LOST: 'compute-cost' depends on 'lost'
# UNDECLARED: changed Metadata it does not declare
# FACTS: no Facts projection

from dataclasses import dataclass
from typing import ClassVar

from tilefoundry import analysis, target
from tilefoundry.dsl import *


@dataclass(frozen=True)
class _Injected(target.Target):
    name: ClassVar[str] = "test.injected"
    services: tuple = ()
    disabled: tuple[str, ...] = ()

    def get_analyzer(self, selector):
        if selector in self.disabled:
            raise target.UnsupportedCapabilityError(f"{type(self).__name__} ({self.name}): no analyzer for {selector!r}")
        for service in self.services:
            if service.selector == selector:
                return service
        return super().get_analyzer(selector)


def _skip(_function, _context):
    return None


def _write(function, _context):
    function.body.attach_metadata(analysis.MemoryMetadata())


def _facts(_function, context):
    context.target.get_facts(type("MissingFacts", (), {}))


def _program(tgt):
    @module(entry="f", target=tgt)
    class Program:
        @func
        def f(x: Tensor[(4,), "f32"]):
            return x + x

    return Program


Cycle = _program(_Injected((target.Analyzer("compute-cost", _skip, requires=("memory",)), target.Analyzer("memory", _skip, requires=("compute-cost",)))))
Lost = _program(_Injected((target.Analyzer("compute-cost", _skip, requires=("lost",)),)))
Undeclared = _program(_Injected((target.Analyzer("compute-cost", _write, produces=(analysis.ComputeCostMetadata,)),)))
NoFacts = _program(_Injected((target.Analyzer("compute-cost", _facts),)))


@dataclass(frozen=True)
class _BrokenTarget(target.Target):
    name: ClassVar[str] = "test.broken-analysis"

    def get_analyzer(self, selector):
        raise ValueError("provider analysis failure")


ProviderError = _program(_BrokenTarget())

Missing = _program(_Injected(disabled=("roofline",)))
