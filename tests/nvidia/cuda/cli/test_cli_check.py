"""Check command input and checkpoint file interfaces."""

from __future__ import annotations

from pathlib import Path

import numpy
import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.nvidia.cuda.models.corpus import MODELS_ROOT
from tilefoundry import cli, runtime
from tilefoundry.interfaces import evaluator

ROUTING = f"{MODELS_ROOT / 'qwen3_5_35b_a3b' / 'model.py'}:Qwen3_5Router.routing"


def test_input_weight_axes_independent(tmp_path):
    for inputs in ("random", f"files:{tmp_path / 'a.pt'},{tmp_path / 'b.pt'}"):
        for weights in ("random", f"ckpt:{tmp_path}"):
            args = cli.build_parser().parse_args([
                "check", "model.py:run", "--out", "output", "--fn", "nan_inf",
                "--inputs", inputs, "--weights", weights,
            ])
            assert args.inputs == inputs
            assert args.weights == weights


@pytest.fixture(scope="module")
def routing(tmp_path_factory) -> dict[str, Path]:
    """One evaluator run of the MoE block's `router` child, as what a check reads.

    The inputs, a checkpoint holding the one weight that child declares, its two
    outputs.
    """
    where = tmp_path_factory.mktemp("routing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    namespace, _ = cli.load_namespace(ROUTING)
    leaf = cli.select_ir(namespace, "Qwen3_5Router")
    declared = leaf.lookup("routing")

    generator = torch.Generator(device=device).manual_seed(11)
    drawn = [
        torch.randn(tuple(param.type.shape), generator=generator, device=device).to(
            evaluator.to_torch_dtype(param.type.dtype)
        )
        for param in declared.params
    ]
    tokens, w_router = drawn
    weights, indices = evaluator.evaluate(
        leaf.load(runtime.DictResource({"w_router": w_router})).routing,
        tokens,
    )

    torch.save(tokens.cpu(), where / "tokens.pt")
    torch.save(weights.cpu(), where / "weights.pt")
    numpy.save(where / "indices.npy", indices.cpu().numpy())

    save_file({"w_router": w_router.cpu()}, str(where / "model.safetensors"))
    return {
        "dir": where,
        "tokens": where / "tokens.pt",
        "weights": where / "weights.pt",
        "indices": where / "indices.npy",
    }


def _routing_argv(routing: dict[str, Path], *comparison: str) -> list[str]:
    return [
        "check",
        ROUTING,
        "--inputs",
        f"files:{routing['tokens']}",
        "--weights",
        f"ckpt:{routing['dir']}",
        "--expected",
        str(routing["weights"]),
        "--expected",
        str(routing["indices"]),
        *comparison,
    ]


def test_outputs_judged_per_dtype(routing, capsys) -> None:
    """One call, two kinds of output, each with its own comparison and verdict."""
    assert (
        cli.main(
            _routing_argv(
                routing,
                "--out",
                "output[0]",
                "--fn",
                "allclose",
                "--atol",
                "1e-3",
                "--rtol",
                "4e-3",
                "--out",
                "output[1]",
                "--fn",
                "equal",
            )
        )
        == 0
    )
    reported = capsys.readouterr().out

    assert "output[0]   bf16[1,8]" in reported and "output[1]   i64[1,8]" in reported
    assert "allclose(atol=0.001 rtol=0.004)" in reported
    assert "equal" in reported and "elements 8" in reported
    assert reported.rstrip().endswith("PASS") or "\nPASS" in reported


def test_nested_child_reads_own_checkpoint(routing, tmp_path) -> None:
    """Reaching `router.routing` reads `router.w_router`.

    Reaching `router.routing` reads `router.w_router`: the checkpoint holds
    that one tensor and none of the eight the block around it declares.
    """
    source = Path(__file__).parents[1] / "cli/Inputs/nested_checkpoint.py"
    save_file(
        {"router.w_router": load_file(str(routing["dir"] / "model.safetensors"))["w_router"]},
        str(tmp_path / "model.safetensors"),
    )
    argv = _routing_argv(
        routing,
        "--out",
        "output[0]",
        "--fn",
        "nan_inf",
        "--out",
        "output[1]",
        "--fn",
        "equal",
    )
    argv[1] = f"{source}:Root.routing"
    argv[argv.index("--weights") + 1] = f"ckpt:{tmp_path}"
    assert cli.main(argv) == 0
