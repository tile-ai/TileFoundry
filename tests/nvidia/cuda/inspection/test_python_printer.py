"""Hardware constructor expressions retain installed and extended target facts."""

from dataclasses import dataclass, fields, replace

from tilefoundry import utils
from tilefoundry_nvidia.cuda import target as cuda_target


@dataclass(frozen=True)
class ExtendedCudaArchitecture(cuda_target.Architecture):
    thirteenth_field: int


def _rebuild(rendered: utils.PythonExpr):
    source = "\n".join([*rendered.imports, f"result = {rendered.text}"])
    namespace: dict = {}
    exec(compile(source, "<emitted>", "exec"), namespace)
    return namespace["result"]


def test_installed_target_prints_constructor():
    installed = cuda_target.Target("nvidia.h200_sxm")
    rendered = installed.to_python()

    assert rendered == utils.PythonExpr(
        imports=("from tilefoundry_nvidia import cuda",),
        text='cuda.Target("nvidia.h200_sxm")',
    )
    assert _rebuild(rendered) == installed


def test_hardware_values_keep_added_fields():
    installed = cuda_target.Target("nvidia.h200_sxm")
    architecture = ExtendedCudaArchitecture(
        **{
            field.name: getattr(installed.architecture, field.name)
            for field in fields(installed.architecture)
        },
        thirteenth_field=13,
    )
    tgt = cuda_target.Target(
        architecture=architecture,
        device=replace(installed.device, name="h200_custom", sm_count=64),
    )
    rendered = tgt.to_python()

    assert "thirteenth_field=13" in rendered.text
    assert rendered.imports == (
        "from tests.nvidia.cuda.inspection.test_python_printer import ExtendedCudaArchitecture",
        "from tilefoundry.ir.expr import DType",
        "from tilefoundry_nvidia.cuda import Device, Target",
    )
    rebuilt = _rebuild(rendered)
    assert rebuilt == tgt
    assert rebuilt.architecture.thirteenth_field == 13
