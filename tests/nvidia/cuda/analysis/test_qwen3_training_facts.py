"""Communication conservation at the Qwen3 example's CPAttention boundary."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from examples.qwen3_training import facts, model, policies, step
from examples.qwen3_training.configs import CONFIGS, FULL
from tests.core._corpus import reload
from tilefoundry import cli, inspection
from tilefoundry.dsl import differentiate

FIXTURE = Path(__file__).parents[1] / "fixtures/hir/cp_attention.py"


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
    """Each local attention consumes both independently gathered K and V tensors."""
    for rank in range(4):
        compute = [node for node in found.nodes if node.rank == rank and node.op == "CPAttention"]
        assert len(compute) == 2
        assert {node.phase for node in compute} == {"f", "b"}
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


def test_cp_attention_preserves_expanded_graph():
    config = CONFIGS["cp"]
    for recompute in ("none", "layer"):
        for name in ("expanded", "composite"):
            training = cli.load_namespace(str(FIXTURE))[0]["training"]
            module = training(name, recompute)
            if name == "expanded":
                expected = facts.facts(module, config, recompute)
            else:
                actual = facts.facts(module, config, recompute)
        assert normalize(actual) == normalize(expected)
        check_cp_values(actual)
        for policy in policies.POLICIES:
            policies.check(actual, policies.POLICIES[policy](actual), policy)


def test_cp_attention_selector_survives_roundtrip():
    """The recompute selector resolves the live child after HIR printing and parsing."""
    size = dataclasses.replace(
        FULL,
        layers=2,
        hidden=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        experts=8,
        top_k=2,
        expert_hidden=32,
        vocab=128,
        tokens=16,
    )
    stage = reload(
        inspection.as_script(model.build_stage(CONFIGS["cp"], size, 0)),
        "Stage0",
    )
    layer = stage.children["layers"][0]
    assert list(layer.children) == ["attn_in", "cp_attention", "attn_out", "moe"]
    assert layer.cp_attention.children["attention"].name == "FlashAttention0"
    differentiate(
        stage,
        wrt=("table",) + step.LAYER_WEIGHTS,
        recompute=step.selectors("none", 0),
    )
