"""Exact ANE topology limits through the target's Python Facts API."""

from tilefoundry import target
from tilefoundry_apple import ane


def test_engine_topology_limits() -> None:
    value = ane.Target()
    assert value.get_facts(target.TopologyLimits, "engine") == target.TopologyLimits("engine", 1, 1)
