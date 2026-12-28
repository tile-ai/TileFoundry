"""Rank-local graph and scheduling policy checks for the Qwen3 training fixture."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.nvidia.cuda.analysis.Inputs.qwen3_training import facts, policies
from tests.nvidia.cuda.analysis.Inputs.qwen3_training.configs import CONFIGS
from tilefoundry import cli

FIXTURE = Path(__file__).with_name("Inputs") / "cp_attention.py"


def normalize(found: facts.Facts):
    """Names, records, edges, and lifetimes with the local kernel label normalized."""
    nodes = [
        dataclasses.replace(
            node,
            name=node.name.replace("CPAttention", "FlashAttention"),
            op=node.op.replace("CPAttention", "FlashAttention"),
        )
        for node in found.nodes
    ]
    values = [
        dataclasses.replace(value, name=value.name.replace("CPAttention", "FlashAttention"))
        for value in found.values
    ]
    return nodes, values, facts.program_peaks(nodes, values)


def check_cp_values(found: facts.Facts) -> None:
    """Each local attention consumes gathered K and V and forwards saved lse to backward."""
    for rank in range(4):
        compute = [node for node in found.nodes if node.rank == rank and node.op == "CPAttention"]
        assert len(compute) == 2
        assert {node.phase for node in compute} == {"f", "b"}
        fwd = next(node for node in compute if node.phase == "f")
        bwd = next(node for node in compute if node.phase == "b")
        fwd_outputs = [item for item in found.values if item.rank == rank and item.producer == fwd.id]
        assert sorted(item.bytes for item in fwd_outputs) == [128, 2048]
        lse_val = next(item for item in fwd_outputs if item.bytes == 128)
        assert bwd.id in lse_val.consumers
        for node in compute:
            producers = {
                found.nodes[dep].name.rsplit("/", 1)[0].rsplit("/", 1)[-1]
                for dep in node.deps
            }
            assert {"k_all", "v_all"} <= producers
            for name in ("k_all", "v_all"):
                gather = next(
                    candidate
                    for dep in node.deps
                    if f"/{name}/" in (candidate := found.nodes[dep]).name
                )
                assert gather.kind == "all_gather"
                first = rank - rank % 2
                assert gather.group == (first, first + 1)
                assert gather.bytes == 1024
                value = next(
                    item
                    for item in found.values
                    if item.rank == rank and item.producer == gather.id
                )
                assert node.id in value.consumers
    assert not any(node.op == "CPAttention" and node.rank >= 4 for node in found.nodes)


@pytest.mark.parametrize(("selector", "expanded", "recompute"), (
    ("CompositeNone", "ExpandedNone", "none"),
    ("CompositeLayer", "ExpandedLayer", "layer"),
))
def test_cp_attention_conserves_expanded_facts(selector, expanded, recompute):
    config = CONFIGS["cp"]
    expected = facts.facts(cli.load_authored_ir(f"{FIXTURE}:{expanded}"), config, recompute)
    actual = facts.facts(cli.load_authored_ir(f"{FIXTURE}:{selector}"), config, recompute)
    assert normalize(actual) == normalize(expected)
    check_cp_values(actual)
    for policy, choose in policies.POLICIES.items():
        policies.check(actual, choose(actual), policy)
