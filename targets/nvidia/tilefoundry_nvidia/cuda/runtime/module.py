"""Load compiled CUDA entries."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from tilefoundry import codegen, runtime, target, utils
from tilefoundry.ir import types
from tilefoundry_nvidia.cuda import target as cuda_target

tvm_ffi = utils.LazyModule("tvm_ffi")


@target.bind(cuda_target.Target, runtime.CompiledModule)
class CudaCompiledModule(runtime.CompiledModule):
    """A compiled entry whose kernels read the unit id of their card from constant memory."""

    def __init__(self, type: codegen.CallableSignature, fn: Callable, library_path: Path) -> None:
        super().__init__(type, fn, library_path)
        self.writers = {unit_id: tvm_ffi.get_global_func(unit_id.name) for unit_id in type.unit_ids}

    def load(
        self, resource: runtime.Resource, *, placement: "types.Placement | None" = None
    ) -> None:
        """Write the unit ids of *placement* to the current card, for every later call."""
        super().load(resource, placement=placement)
        if placement is not None:
            for unit_id, write in self.writers.items():
                write(int(placement.ids[unit_id.topology]))


__all__ = ["CudaCompiledModule"]
