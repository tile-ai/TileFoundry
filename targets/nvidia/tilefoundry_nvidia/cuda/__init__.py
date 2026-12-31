"""CUDA target and compiler registrations for TileFoundry."""

from . import analysis, codegen, ir, passes, runtime, schedule, target
from .target import Architecture, Device, Target
