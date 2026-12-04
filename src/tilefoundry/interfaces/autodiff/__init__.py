"""Reverse-mode differentiation: rules registered per Op or Module."""

from .context import Context, build, gradient_layout, scalar
from .registry import module_rule, register, registry
