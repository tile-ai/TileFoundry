"""Targets whose printed constructor comes from an external provider."""

from tilefoundry import target, utils
from tilefoundry_nvidia.cuda import target as cuda_target


class ProviderTarget(cuda_target.Target):
    name = "tests.printer.cuda"


class UninterpretableTarget(target.Target):
    name = "tests.printer.uninterpretable"

    def to_python(self) -> utils.PythonExpr:
        return utils.PythonExpr(("from nobody import unknown",), "unknown !!!")
