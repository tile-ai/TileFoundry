"""Decode the published Qwen3-1.7B checkpoint with the source the wheel ships.

    <venv>/bin/python tests/nvidia/cuda/installed/qwen3_1_7b_l3.py --venv <venv> --work <dir>

Sixteen greedy continuation steps compare token IDs with a fixed Hugging Face
reference. IR comes from the installed ``models --source`` directory and runs
under that installation's interpreter.
To regenerate the reference, prefill all but the final token of ``PROMPT`` in
Hugging Face, then feed it the last prompt token and take 16 successive argmaxes.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

import tilefoundry
from tilefoundry import runtime
from tilefoundry.interfaces import evaluator

CKPT_ENV = "TILEFOUNDRY_QWEN3_1_7B_CKPT"
MODEL = "qwen3_1_7b"

PROMPT = "Explain why the sky appears blue in one sentence."
DEV = "cuda"

EXPECTED_SOURCE = (
    "Qwen/Qwen3-1.7B CI checkpoint (shard SHA-256 prefixes 169ad53ec313 and 912becff8d60), "
    "bfloat16, transformers 5.14.1"
)
EXPECTED = (
    576, 12884, 7952, 6303, 1576, 315, 279, 71816,
    315, 39020, 553, 279, 16566, 11, 892, 11137,
)


_PUBLISHED = (
    "hidden_size",
    "head_dim",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "num_hidden_layers",
)


def _installed(venv: Path) -> None:
    """Refuse to run unless the `tilefoundry` imported here came out of *venv*."""
    where = Path(tilefoundry.__file__).resolve()
    if not where.is_relative_to(venv.resolve()):
        raise SystemExit(f"tilefoundry resolved to {where}, outside {venv}")
    print(f"tilefoundry: {where}")


def _published(mount: Path) -> dict:
    """The checkpoint's own `config.json`, refused unless it is this model.

    Any readable directory would otherwise satisfy the mount, and a mismatched one
    would report agreement about a model nobody asked for.
    """
    stated = mount / "config.json"
    if not stated.is_file():
        raise SystemExit(f"no config.json in {mount}")
    read = json.loads(stated.read_text(encoding="utf-8"))
    if read.get("model_type") != "qwen3":
        raise SystemExit(f"{mount} publishes model_type {read.get('model_type')!r}")
    missing = sorted(key for key in _PUBLISHED if key not in read)
    if missing:
        raise SystemExit(f"{stated} states no {', '.join(missing)}")
    if not sorted(mount.glob("model*.safetensors*")):
        raise SystemExit(f"no safetensors shard or index in {mount}")
    return read


def _source_directory(venv: Path, *command: str, outside: Path) -> Path:
    """The first directory a source-listing command from *venv* names."""
    done = subprocess.run(
        [str(venv / "bin" / "tilefoundry"), *command],
        cwd=str(outside),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise SystemExit(
            f"`tilefoundry {' '.join(command)}` exited {done.returncode}\n{done.stderr.strip()}"
        )
    lines = done.stdout.splitlines()
    if not lines:
        raise SystemExit(f"`tilefoundry {' '.join(command)}` printed no directory")
    shipped = Path(lines[0])
    if not shipped.is_dir():
        raise SystemExit(f"`tilefoundry {' '.join(command)}` named no directory: {shipped}")
    return shipped


def _emitted(venv: Path, work: Path, outside: Path) -> tuple[Path, Path]:
    """Copy the shipped model and its decode driver."""
    shipped = _source_directory(venv, "models", MODEL, "--source", outside=outside)
    copied = work / shipped.name
    shutil.copytree(shipped, copied)
    model_source = copied / "model.py"
    alias_source = copied / "hf_alias.py"
    if not model_source.is_file() or not alias_source.is_file():
        raise SystemExit(f"copied model directory has no model.py: {copied}")
    print(f"copied {MODEL} source directory to {copied}")
    orchestrator = _source_directory(
        venv, "tutorial", "orchestrator", "causal_lm", outside=outside
    )
    shutil.copytree(
        orchestrator, copied, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    generation_source = copied / "generation.py"
    if not generation_source.is_file():
        raise SystemExit(f"copied model directory has no generation.py: {copied}")
    return model_source, generation_source


def _loaded(source: Path, mount: Path):
    """The emitted decoder with its published weights bound directly."""
    namespace = runpy.run_path(str(source))
    root = namespace["Qwen3_1_7B"]
    alias = runpy.run_path(str(source.with_name("hf_alias.py")))["hf_alias"](namespace["config"])
    return root.load(runtime.SafetensorsResource(str(mount), device=DEV, alias=alias))


def _recorded_greedy(generation: dict[str, object], tokens: list[int]):
    """Return greedy sampling that skips decode's unmeasured warm sample."""
    warmed = False

    def sample(logits) -> int:
        nonlocal warmed

        token = generation["greedy"](logits)
        if warmed:
            tokens.append(token)
        warmed = True
        return token

    return sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venv", required=True, type=Path, help="the installation under test")
    parser.add_argument(
        "--work", required=True, type=Path, help="scratch directory for copied source"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=os.environ.get(CKPT_ENV),
        help=f"the published checkpoint mount (default: ${CKPT_ENV})",
    )
    parser.add_argument(
        "--outside",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="a directory that is not a checkout, to read the source from",
    )
    args = parser.parse_args(argv)

    if args.checkpoint is None:
        raise SystemExit(f"no --checkpoint and no {CKPT_ENV}")
    if not args.checkpoint.is_dir():
        raise SystemExit(f"--checkpoint {args.checkpoint} is not a directory")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: checkpoint decoding requires CUDA")

    _installed(args.venv)
    _published(args.checkpoint)
    args.work.mkdir(parents=True, exist_ok=True)
    args.outside.mkdir(parents=True, exist_ok=True)

    source, generation_source = _emitted(args.venv, args.work, args.outside)

    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint))
    loaded = _loaded(source, args.checkpoint)
    generation = runpy.run_path(str(generation_source))

    prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    if prompt_ids.shape[1] < 2:
        raise SystemExit("a continuation needs a token of context")

    got: list[int] = []
    with evaluator.Scope(resource="resident"):
        done = generation["decode"](
            loaded,
            tokenizer,
            PROMPT,
            max_new=len(EXPECTED),
            sampler=_recorded_greedy(generation, got),
            device=DEV,
        )

    if tuple(got) != EXPECTED:
        step = next(
            (i for i, (a, b) in enumerate(zip(got, EXPECTED)) if a != b),
            min(len(got), len(EXPECTED)),
        )
        raise SystemExit(
            f"diverged at step {step}: {tokenizer.decode(got)!r} against {tokenizer.decode(EXPECTED)!r}\n"
            f"Expected tokens came from {EXPECTED_SOURCE}. "
            "Regenerate the reference when the checkpoint or dtype changes."
        )
    print(
        f"{done.tokens} greedy steps agree at "
        f"{done.tokens / done.seconds:.1f} tok/s: {tokenizer.decode(got)!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
