# RUN: tilefoundry target list | filecheck %s --check-prefix=LIST
# RUN: roundtrip %s:Custom | filecheck %s --check-prefix=CUSTOM

# LIST: cuda.Target("nvidia.h200_sxm"){{ +}}identity: nvidia.h200_sxm
# LIST: from tilefoundry_nvidia import cuda
# CUSTOM: from tests.nvidia.cuda.inspection.Inputs.extended_architecture import ExtendedCudaArchitecture
# CUSTOM: target=Target(architecture=ExtendedCudaArchitecture(
# CUSTOM-SAME: thirteenth_field=13), device=Device(name='h200_custom', sm_count=64,

"""Constructor rendering for an installed target and an external architecture."""

from dataclasses import fields, replace

from tests.nvidia.cuda.inspection.Inputs.extended_architecture import ExtendedCudaArchitecture
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
_ARCH = ExtendedCudaArchitecture(
    **{field.name: getattr(_H200.architecture, field.name) for field in fields(_H200.architecture)},
    thirteenth_field=13,
)
_TARGET = cuda.Target(
    architecture=_ARCH,
    device=replace(_H200.device, name="h200_custom", sm_count=64),
)


@module(entry="run", target=_TARGET)
class Custom:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x
