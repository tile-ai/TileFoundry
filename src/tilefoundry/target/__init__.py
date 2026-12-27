"""Compilation Targets: the base value, the registry, the Facts, and the hardware documents."""

from __future__ import annotations

from . import cpu, hardware
from .analyzer import AnalysisCallable, AnalysisChecker, Analyzer
from .facts import (
    AddressAlignmentFacts,
    AlignmentQuery,
    ExplicitMemoryLevelFacts,
    FactsError,
    ImplicitMemoryLevelFacts,
    MemoryExecutionFacts,
    MemoryHierarchyFacts,
    MemoryLevelRelation,
    MemoryRelationKind,
    PerformanceServiceFacts,
    ThroughputFacts,
    TopologyFacts,
    TopologyLimits,
    facts_result,
)
from .registry import Catalog, LoadError, catalog, load, register, registered, unregister
from .selection import architecture_of, available_device_ids, check_compatible, select
from .spec import HardwareSpec
from .storage import SHARED_OWNER, StorageOwners
from .target import (
    Architecture,
    Device,
    Target,
    UnsupportedCapabilityError,
    bind,
    bindings,
    instance,
    summary,
)
