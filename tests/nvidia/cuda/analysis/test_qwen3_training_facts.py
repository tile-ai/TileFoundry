"""Communication conservation at the Qwen3 example's CPAttention boundary."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from examples.qwen3_training import facts, policies, step
from examples.qwen3_training.configs import CONFIGS
from tests.core._corpus import Case, case, check_case, reload, special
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


class CPAttentionCase(Case):
    """A program of the CPAttention fixture and what the Qwen3 example must keep of it."""


class Conserved(CPAttentionCase):
    """A step whose CPAttention is one kernel exports what the expanded step exports."""

    expanded: str = ""
    """The step of the same recompute choice with the gathers outside the kernel."""
    recompute: str = "none"

    def guard(self, module, problems):
        config = CONFIGS["cp"]
        expected = facts.facts(cli.load_authored_ir(f"{self.path}:{self.expanded}"), config, self.recompute)
        actual = facts.facts(module, config, self.recompute)
        assert normalize(actual) == normalize(expected)
        check_cp_values(actual)
        for policy in policies.POLICIES:
            policies.check(actual, policies.POLICIES[policy](actual), policy)


@case
class CompositeNone(Conserved):
    path: Path = FIXTURE
    name: str | None = "CompositeNone"
    expanded: str = "ExpandedNone"


@case
class CompositeLayer(Conserved):
    path: Path = FIXTURE
    name: str | None = "CompositeLayer"
    expanded: str = "ExpandedLayer"
    recompute: str = "layer"


@case
class SelectorRoundTrip(CPAttentionCase):
    """The recompute selector resolves the live child after HIR printing and parsing."""

    path: Path = FIXTURE
    name: str | None = "Stage0"

    def guard(self, module, problems):
        stage = reload(inspection.as_script(module), "Stage0")
        layer = stage.children["layers"][0]
        assert list(layer.children) == ["attn_in", "cp_attention", "attn_out", "moe"]
        assert layer.cp_attention.children["attention"].name == "FlashAttention0"
        differentiate(
            stage,
            wrt=("table",) + step.LAYER_WEIGHTS,
            recompute=step.selectors("none", 0),
        )


CASES = special(CPAttentionCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_cp_attention_case(case: CPAttentionCase) -> None:
    check_case(case)
