"""Communication conservation at the Qwen3 example's CPAttention boundary."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from examples.qwen3_training import facts, policies, step
from examples.qwen3_training.configs import CONFIGS
from tests.common import gradients
from tilefoundry import cli
from tilefoundry.dsl import differentiate
from tilefoundry.passes.transforms import differentiate as diff_pass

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


def test_stage_rule() -> None:
    """FlashAttention's Module rule replaces the FlashAttention0 recompute selector on Stage0."""
    module = cli.load_authored_ir(f"{FIXTURE}:Stage0")
    assert step.selectors("none", 0) == ()
    with pytest.raises(ValueError, match="'FlashAttention0' has an autodiff rule"):
        differentiate(module, wrt=("table",) + step.LAYER_WEIGHTS, recompute=("FlashAttention0",))
    forward, _ = differentiate(
        module, wrt=("table",) + step.LAYER_WEIGHTS, recompute=step.selectors("none", 0)
    )
    cpa_fwd = forward.children["layers"][0].children["cp_attention"]
    assert cpa_fwd.children["attention"].name == "FlashAttention0"
    saved_names = {row.name for row in diff_pass.saved_values(forward)}
    assert not any("topk[0]" in name for name in saved_names)
    differentiate(
        module, wrt=("table",) + step.LAYER_WEIGHTS, recompute=step.selectors("layer", 0)
    )



def test_stacked_gradients() -> None:
    """Two-layer loop-stacked CPAttention matches autograd under none and whole-stage recompute."""
    module = cli.load_authored_ir(f"{FIXTURE}:StackedCompositeStage")
    for recompute, saves_gathered_kv in (((), True), (("StackedCompositeStage",), False)):
        forward, backward = differentiate(module, wrt=("q", "k", "v"), recompute=recompute)
        shapes = [row.type.shape for row in diff_pass.saved_values(forward)]
        assert (2, 2, 4, 16) in shapes
        assert (2, 2, 16, 64) not in shapes
        assert ((2, 2, 16, 2, 16) in shapes) is saves_gathered_kv
        gradients(module, forward, backward, wrt=("q", "k", "v"), rtol=1e-4, atol=1e-5)



@pytest.mark.parametrize("config", CONFIGS.values(), ids=lambda config: config.name)
def test_training_step_builds_with_stage_local_callees(config) -> None:
    namespace, _ = cli.load_namespace(f"{FIXTURE}:SIZE")
    step.build_step(config, namespace["SIZE"])
