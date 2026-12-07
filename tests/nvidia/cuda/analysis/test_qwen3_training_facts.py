"""Communication conservation at the Qwen3 example's CPAttention boundary."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from examples.qwen3_training import facts, model, policies, step
from examples.qwen3_training.configs import CONFIGS
from tests.core._corpus import Case, case, check_case, reload, special
from tests.core.autodiff.test_differentiate import check_gradients
from tilefoundry import cli, inspection
from tilefoundry.dsl import differentiate
from tilefoundry.passes.transforms import differentiate as diff_pass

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
    """Module-level FlashAttention rule and HIR print/parse round-trip on Stage0."""

    path: Path = FIXTURE
    name: str | None = "Stage0"

    def guard(self, module, problems):
        assert step.selectors("none", 0) == ()
        with pytest.raises(ValueError, match="'FlashAttention0' has an autodiff rule"):
            differentiate(
                module,
                wrt=("table",) + step.LAYER_WEIGHTS,
                recompute=("FlashAttention0",),
            )
        forward, _ = differentiate(
            module,
            wrt=("table",) + step.LAYER_WEIGHTS,
            recompute=step.selectors("none", 0),
        )
        saved_names = {row.name for row in diff_pass.saved_values(forward)}
        assert not any("topk[0]" in name for name in saved_names)
        stage = reload(inspection.as_script(module), "Stage0")
        layer = stage.children["layers"][0]
        assert list(layer.children) == ["attn_in", "cp_attention", "attn_out", "moe"]
        assert layer.cp_attention.children["attention"].name == "FlashAttention0"
        model.register_flash_attention(layer.cp_attention.children["attention"])
        differentiate(
            stage,
            wrt=("table",) + step.LAYER_WEIGHTS,
            recompute=step.selectors("layer", 0),
        )


@case
class StackedGradients(CPAttentionCase):
    """Two-layer loop-stacked CPAttention matches autograd under none and whole-stage recompute."""

    path: Path = FIXTURE
    name: str | None = "StackedCompositeStage"

    def guard(self, module, problems):
        for recompute, saves_gathered_kv in (((), True), (("StackedCompositeStage",), False)):
            forward, backward = differentiate(module, wrt=("q", "k", "v"), recompute=recompute)
            shapes = [row.type.shape for row in diff_pass.saved_values(forward)]
            assert (2, 2, 4, 16) in shapes
            assert (2, 2, 16, 64) not in shapes
            assert ((2, 2, 16, 2, 16) in shapes) is saves_gathered_kv
            check_gradients(module, forward, backward, wrt=("q", "k", "v"), rtol=1e-4, atol=1e-5)


CASES = special(CPAttentionCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_cp_attention_case(case: CPAttentionCase) -> None:
    check_case(case)
