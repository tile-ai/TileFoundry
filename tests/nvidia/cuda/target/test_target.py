"""Target override conflicts through the public build and jit APIs."""

from dataclasses import replace
from pathlib import Path

import pytest

from tilefoundry import CompilerOptions, build, cli, jit
from tilefoundry.ir import core
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import target as cuda_target

PLACED = Path(__file__).parents[1] / "analysis"


def test_target_conflict_summaries_stable() -> None:
    function = cli.load_authored_ir(f"{PLACED / 'rmsnorm.py'}:RmsnormModule").entry_function()
    declared_target = cuda.Target("nvidia.h200_sxm")
    explicit_target = cuda.Target(
        "nvidia.h200_sxm",
        architecture=replace(
            cuda.Target.hardware.resolve(cuda_target.SM90_ID).value, name="sm_90_alt"
        ),
    )
    module_value = core.Module(
        name="conflicting_targets",
        functions=(function,),
        entry=function.name,
        target=declared_target,
    )

    for invoke, operation in (
        (lambda: build(module_value, target=explicit_target), "build"),
        (
            lambda: jit(
                module_value,
                target=declared_target,
                options=CompilerOptions(target=explicit_target),
            ),
            "jit",
        ),
    ):
        with pytest.raises(ValueError, match=f"tilefoundry.{operation}") as error:
            invoke()
        assert "cuda.Target" in str(error.value)
        assert "architecture=" not in str(error.value)
        assert "device=" not in str(error.value)
        assert len(str(error.value)) < 220
