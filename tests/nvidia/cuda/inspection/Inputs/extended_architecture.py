"""An external architecture provider with an additional hardware fact."""

from dataclasses import dataclass

from tilefoundry_nvidia.cuda import target as cuda_target


@dataclass(frozen=True)
class ExtendedCudaArchitecture(cuda_target.Architecture):
    thirteenth_field: int
